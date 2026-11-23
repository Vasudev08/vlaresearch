"""Planning server: the bridge between the ROS 2 world and the VLA world.

It runs in vla/.venv (torch, VAMOS) and listens on http://127.0.0.1:8765.
The ROS 2 node `vla_navigator` (system Python) sends it the current camera
image, depth image, robot pose and goal; it answers with waypoints. The two
programs only share JSON over a local socket, so their Python packages never mix.

    POST /plan    {rgb, rgb_shape, depth, depth_shape, pose, goal, instruction
                   [, height_map, known]}
                  rgb = base64 of raw RGB bytes, depth = base64 of float32 metres,
                  height_map / known = 21x21 lists (affordance grid, optional)
               -> {status, turn, waypoints, source, goal_dist, candidates, debug_png}
    GET  /health  -> {"ok": true}

Run it with vla/serve.sh (loads the model once, then serves requests).

How paths are judged (--affordance):
    none                               depth-image clearance check (the original checker)
    rules                              the same rules as a cost map on the height map
    affordance/models/affordance.onnx  the learned affordance model
"""
import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

import navigation_planner as nav
import vamos_paths
from scorer import Scorer   # affordance/ is put on sys.path by navigation_planner

VLA_DIR = Path(__file__).resolve().parent


def make_handler(vamos_fn, save_dir, scorer=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # silence the default per-request log line
            pass

        def reply(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, {'ok': True}) if self.path == '/health' else self.reply(404, {})

        def do_POST(self):
            if self.path != '/plan':
                return self.reply(404, {})
            try:
                req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                h, w = req['rgb_shape']
                rgb = Image.fromarray(np.frombuffer(base64.b64decode(req['rgb']), np.uint8)
                                      .reshape(h, w, 3))
                depth = np.frombuffer(base64.b64decode(req['depth']), np.float32) \
                    .reshape(req['depth_shape'])
                t0 = time.time()
                hm = req.get('height_map')
                res = nav.plan(rgb, depth, req['pose'], req['goal'], vamos_fn,
                               req.get('instruction', ''),
                               height_map=np.array(hm, np.float32) if hm is not None else None,
                               known=np.array(req['known'], np.float32) if hm is not None else None,
                               scorer=scorer, explore=bool(req.get('explore', False)))
                debug = res.pop('debug')
                buf = io.BytesIO()
                debug.save(buf, format='PNG')
                res['debug_png'] = base64.b64encode(buf.getvalue()).decode()
                res['plan_time'] = round(time.time() - t0, 2)
                if save_dir:
                    debug.save(save_dir / f'{time.strftime("%H%M%S")}.png')
                cands = res['candidates']
                print(f"plan: {res['status']:8s} via {res['source'] or '-':6s} "
                      f"{sum(c['safe'] for c in cands)}/{len(cands)} safe, "
                      f"goal {res['goal_dist']:.1f} m, {res['plan_time']:.1f} s", flush=True)
                self.reply(200, res)
            except Exception as e:  # report errors to the client instead of crashing
                print('plan failed:', repr(e), flush=True)
                self.reply(500, {'error': repr(e)})
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--quant', default='8bit', choices=['8bit', '4bit', 'none'])
    ap.add_argument('--samples', type=int, default=10, help='VAMOS candidate paths per plan')
    ap.add_argument('--temperature', type=float, default=0.3,
                    help='higher = more varied candidates for the checker to choose from')
    ap.add_argument('--no-vamos', action='store_true',
                    help='skip the model: checker + arcs only (for testing without a GPU)')
    ap.add_argument('--save', action='store_true', help='also save every debug image to vla/outputs/live/')
    ap.add_argument('--affordance', default='none',
                    help="how to judge paths: none (depth checker), rules, or a path to an .onnx model")
    ap.add_argument('--threshold', type=float, default=None,
                    help='cost at or above which a path is unsafe (default: rules 1.0, model from metrics.json)')
    args = ap.parse_args()

    vamos_fn = None
    if not args.no_vamos:
        print('Loading VAMOS...', flush=True)
        model, processor = vamos_paths.load_model(str(VLA_DIR / 'models' / 'vamos'), args.quant)

        def vamos_fn(image, goal_px, instruction):
            return vamos_paths.predict_paths(model, processor, image, goal_px, instruction,
                                             args.samples, args.temperature)[1]

    save_dir = None
    if args.save:
        save_dir = VLA_DIR / 'outputs' / 'live'
        save_dir.mkdir(parents=True, exist_ok=True)
    scorer = None
    if args.affordance != 'none':
        scorer = Scorer(args.affordance, args.threshold)
        print(f'Judging paths with the {scorer.name} cost map (threshold {scorer.threshold:.3f})',
              flush=True)
    server = HTTPServer(('127.0.0.1', args.port), make_handler(vamos_fn, save_dir, scorer))
    print(f'Planning server ready on http://127.0.0.1:{args.port} '
          f'({"no VAMOS" if args.no_vamos else "VAMOS " + args.quant})', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
