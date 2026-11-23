#!/usr/bin/env python3
"""Add your voice-over to a demo video and spotlight the view you are talking about.

Run in the VLA environment (Whisper + ffmpeg live there):
    vla/.venv/bin/python scripts/narrate_demo.py VIDEO AUDIO [--style spotlight|zoom] [--offset S]

Steps (kept next to the video in <video>_<audio>_narration/, so you can re-run cheaply):
  1. transcribe   Whisper (speech-to-text, runs on the GPU) -> transcript.json
  2. timeline     words like "depth", "lidar", "VLA plan", "chase camera" -> timeline.txt:
                      12.4  18.0  plan      # the possible trajectories
                  EDIT this file if a highlight is on the wrong view or at the wrong time,
                  then run again: an existing timeline.txt is used as it is
                  (delete it, or pass --auto, to rebuild it from the transcript)
  3. render       spotlight (bright border, other views dimmed) or zoom (the view grows to
                  fill the frame), then your audio is mixed in -> <video>_<audio>.mp4 (H.264)
                  --trim 6: end the video 6 s after your last word, with a short fade-out

Optional extras (all keep their editable files in the same folder):
  --paper bags/paper/vamos.json   a timeline row with the view "paper" fades in a card with
                  the paper's title, authors, reference and figure (see that JSON file)
  --cut-silence   shorten pauses in your speech (video and audio cut at the same moments).
                  A pause counts only if the AUDIO is quiet (loudness, not the transcript's
                  word times, which stretch into pauses) for >= 0.7 s; it is shortened to
                  0.35 s, never removed, so soft word starts/ends survive. Every cut is
                  listed in cuts.txt with the words around it, to check.
  --subtitles     burn in subtitles. They come from subtitles.srt (times of your ORIGINAL
                  recording): written from the transcript the first time, then EDIT it to fix
                  words and run again. The final timing is saved as <output>.srt too (upload
                  it as captions).

Views (regions of the render_demo.py layout, 1920x1080), --layout nav (the default for
older videos):
  header (instruction banner), chase, map, camera, plan (VLA plan), costmap (the top-down
  traversability map inside the VLA plan panel), depth, lidar, all (outline all six), none
--layout event (render_demo.py on a bag with raw events: chosen automatically for a video
whose name contains "compensated"): the bottom row is plan | events | compensated:
  events       event camera, raw (no compensation)
  compensated  event camera with ego-motion compensation (green = moving on its own)
"""
import argparse
import json
import textwrap
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

REGIONS = {                      # x, y, w, h in the 1920x1080 layout of render_demo.py
    'header': (0, 0, 1920, 120),
    'chase': (0, 120, 640, 480), 'map': (640, 120, 640, 480), 'camera': (1280, 120, 640, 480),
    'plan': (0, 600, 890, 480), 'costmap': (640, 600, 250, 480),
    'depth': (890, 600, 640, 480), 'lidar': (1530, 600, 390, 480),
}
PANELS = ['chase', 'map', 'camera', 'plan', 'depth', 'lidar']
NAMES = {'header': 'Instruction', 'chase': 'Chase camera', 'map': 'Map', 'camera': 'Robot camera',
         'plan': 'VLA plan', 'costmap': 'Traversability map', 'depth': 'Depth camera',
         'lidar': '3D lidar', 'all': 'Six views'}
# phrase (regex over lower-case words) -> view; checked longest first. Include common
# speech-to-text slips ("three-day slider" = 3D lidar).
KEYWORDS = [
    (r'(traversability|cost|2d|two d) map', 'costmap'),
    (r'(robot|front) camera|camera view', 'camera'),
    (r'chase camera|chase', 'chase'),
    (r'depth( camera)?', 'depth'),
    (r'(3d |three d )?lidar|slider|three ?day slider', 'lidar'),
    (r'(vla|la) plan|trajector\w*|candidates?|possible paths|lines', 'plan'),
    (r'instructions?|prompt|top of the screen', 'header'),
    (r'(six|6) (different )?(screens|views)', 'all'),
    (r'map|overview|route|course', 'map'),
]
# The event-camera layout (render_demo.py with raw events): bottom row = 3 panels of 640.
# The VLA plan image is scaled into 640x480 there, so its cost map part moves too.
EVENT_REGIONS = {
    'header': (0, 0, 1920, 120),
    'chase': (0, 120, 640, 480), 'map': (640, 120, 640, 480), 'camera': (1280, 120, 640, 480),
    'plan': (0, 600, 640, 480), 'costmap': (460, 667, 180, 345),
    'events': (640, 600, 640, 480), 'compensated': (1280, 600, 640, 480),
}
EVENT_PANELS = ['chase', 'map', 'camera', 'plan', 'events', 'compensated']
EVENT_NAMES = {'header': 'Instruction', 'chase': 'Chase camera', 'map': 'Map', 'camera': 'Robot camera',
               'plan': 'VLA plan', 'costmap': 'Cost map', 'events': 'Event camera (raw)',
               'compensated': 'Ego-motion compensated', 'all': 'Six views'}
EVENT_KEYWORDS = [
    (r'(ego|eco|echo|egg) ?motion compensat\w*|compensat\w*|compensated (view|panel|events)', 'compensated'),
    (r'green|moving on (its|their) own|my (first )?(fix|method|algorithm)', 'compensated'),
    (r'event cameras?|events?|event stream|raw events|pixels? firing|everything fires', 'events'),
    (r'(traversability|cost|2d|two d) map', 'costmap'),
    (r'(robot|front) camera|camera view|rgb', 'camera'),
    (r'chase camera|chase|the robot drives', 'chase'),
    (r'(vla|la|vamos|vla) plan|vamos|trajector\w*|candidates?|possible paths|proposes paths', 'plan'),
    (r'instructions?|prompt|follow the dirt trail|top of the screen', 'header'),
    (r'(six|6) (different )?(screens|views)', 'all'),
    (r'map|overview|route|course', 'map'),
]
FADE = 0.35        # s to fade a highlight in and out
MAX_HOLD = 8.0     # a highlight lasts until the next one, at most this long (s)


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def transcribe(audio, out):
    import torch
    import whisper
    raw = subprocess.run([ffmpeg(), '-v', 'quiet', '-i', str(audio), '-f', 's16le', '-ac', '1',
                          '-ar', '16000', '-'], capture_output=True, check=True).stdout
    wav = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    model = whisper.load_model('small', device='cuda' if torch.cuda.is_available() else 'cpu')
    res = model.transcribe(wav, language='en', word_timestamps=True)
    out.write_text(json.dumps(res, indent=1))
    return res


def auto_timeline(res):
    words = [(w['start'], w['end'], re.sub(r'[^a-z0-9 ]', '', w['word'].lower()).strip())
             for s in res['segments'] for w in s.get('words', [])]
    hits = []                    # (time, view, text)
    i = 0
    while i < len(words):
        found = None
        for n in (4, 3, 2, 1):   # longest phrase first: "chase camera" before "camera"
            phrase = ' '.join(w[2] for w in words[i:i + n])
            view = next((v for pattern, v in KEYWORDS if re.fullmatch(pattern, phrase)), None)
            if view:
                found = (n, view)
                break
        if found:
            n, view = found
            if not hits or hits[-1][1] != view:
                hits.append((max(0.0, words[i][0] - 0.2), view, ' '.join(w[2] for w in words[i:i + 6])))
            i += n
        else:
            i += 1
    end_of_speech = words[-1][1] if words else 0.0
    rows = []
    for k, (t, view, text) in enumerate(hits):
        nxt = hits[k + 1][0] if k + 1 < len(hits) else end_of_speech + 1.5
        rows.append((t, min(nxt, t + MAX_HOLD), view, text))
    return rows


def write_timeline(rows, path):
    lines = ['# start  end    view       (from the transcript; edit freely, then run again)',
             '# views: ' + ' '.join(list(REGIONS) + ['all', 'none'])]
    lines += [f'{a:6.1f} {b:6.1f}  {v:9s}  # {txt}' for a, b, v, txt in rows]
    path.write_text('\n'.join(lines) + '\n')


def read_timeline(path):
    rows = []
    for line in path.read_text().splitlines():
        line = line.split('#')[0].strip()
        if line:
            a, b, v = line.split()[:3]
            rows.append((float(a), float(b), v))
    return rows


def weight(t, a, b):
    """0..1 strength of a highlight active from a to b at time t (with fades)."""
    if t < a or t > b:
        return 0.0
    return float(min(1.0, (t - a) / FADE, (b - t) / FADE))


def spotlight(frame, view, w):
    if view in ('none', None) or w <= 0:
        return frame
    out = frame.copy()
    if view != 'all':
        x, y, ww, hh = REGIONS[view]
        dim = (frame * (1 - 0.6 * w)).astype(np.uint8)
        dim[y:y + hh, x:x + ww] = frame[y:y + hh, x:x + ww]
        if view != 'header':                         # keep the banner readable
            dim[:120] = frame[:120]
        out = dim
    boxes = [REGIONS[p] for p in PANELS] if view == 'all' else [REGIONS[view]]
    col = (0, int(170 + 60 * w), 255)
    for x, y, ww, hh in boxes:
        cv2.rectangle(out, (x + 3, y + 3), (x + ww - 4, y + hh - 4), col, max(1, int(7 * w)))
    if view not in ('all', 'header'):              # (a tag on the banner would hide its text)
        x, y, ww, hh = REGIONS[view]
        tag = NAMES.get(view, view)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        if y >= 600:             # bottom row: tag in the top-right corner, clear of subtitles
            tx, ty = x + ww - tw - 26, y + th + 30
        else:
            tx, ty = x + 10, y + hh - 16
        cv2.rectangle(out, (tx, ty - th - 12), (tx + tw + 16, ty + 6), (0, 0, 0), -1)
        cv2.putText(out, tag, (tx + 8, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
    return out


def zoom(frame, view, w):
    if view in ('none', 'all', 'header', None) or w <= 0:
        return spotlight(frame, view, w)
    x, y, ww, hh = REGIONS[view]
    s = min(1920 / ww, 960 / hh)
    big = cv2.resize(frame[y:y + hh, x:x + ww], (int(ww * s), int(hh * s)), interpolation=cv2.INTER_CUBIC)
    target = np.zeros((960, 1920, 3), np.uint8)
    ox, oy = (1920 - big.shape[1]) // 2, (960 - big.shape[0]) // 2
    target[oy:oy + big.shape[0], ox:ox + big.shape[1]] = big
    e = w * w * (3 - 2 * w)                          # smooth ease in/out
    out = frame.copy()
    out[120:] = cv2.addWeighted(frame[120:], 1 - e, target, e, 0)
    return out


# --------------------------------------------------------------------- silence cutting
def audio_pcm(audio, rate=48000):
    """The recording as int16 stereo samples (N x 2)."""
    raw = subprocess.run([ffmpeg(), '-v', 'quiet', '-i', str(audio), '-f', 's16le', '-ac', '2',
                          '-ar', str(rate), '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).reshape(-1, 2)


def find_silences(pcm, rate=48000, min_len=0.7, above_floor_db=8.0):
    """Pauses: stretches where the loudness stays within above_floor_db of the room noise."""
    mono = pcm.astype(np.float32).mean(1) / 32768
    fr = int(rate * 0.02)                                   # 20 ms frames
    n = len(mono) // fr
    db = 20 * np.log10(np.sqrt((mono[:n * fr].reshape(n, fr) ** 2).mean(1)) + 1e-9)
    quiet = db < np.percentile(db, 10) + above_floor_db
    out, i = [], 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if (j - i) * 0.02 >= min_len:
                out.append((i * 0.02, j * 0.02))
            i = j
        else:
            i += 1
    return out


def keep_segments(silences, end, fps, keep=0.35):
    """Parts of the original timeline to keep: everything but the middle of each pause.
    Boundaries snap to video frames, so audio and video are cut at the same instants."""
    q = lambda t: round(t * fps) / fps
    cuts = [(q(a + keep / 2), q(b - keep / 2)) for a, b in silences if b - a > keep + 0.2]
    cuts = [(a, min(b, end)) for a, b in cuts if a < end and b > a]
    segs, t = [], 0.0
    for a, b in cuts:
        if a > t:
            segs.append((t, a))
        t = b
    if t < end:
        segs.append((t, q(end)))
    return segs, cuts


def remap(t, segs):
    """Original time -> time in the cut video (a time inside a cut maps to the cut point)."""
    out = 0.0
    for a, b in segs:
        if t < a:
            return out
        if t <= b:
            return out + t - a
        out += b - a
    return out


# --------------------------------------------------------------------------- subtitles
FIXES = {           # what Whisper hears -> what was said (edit subtitles.srt for the rest)
    'vle': 'VLA', 'gizbo': 'Gazebo', 'gizmo': 'Gazebo', 'ros2': 'ROS 2', 'rouse': 'ROS',
    'infencing': 'inferencing', 'eco': 'ego', 'vasudevan': 'Vasudev',
}


def subtitle_chunks(res, max_chars=60, max_gap=0.5):
    """Transcript words -> short subtitle lines (start, end, text), original times."""
    words = []
    for seg in res['segments']:
        for w in seg.get('words', []):
            text = w['word'].strip()
            key = re.sub(r'[^a-z0-9]', '', text.lower())
            if key in FIXES:
                text = re.sub(re.escape(key), FIXES[key], text, flags=re.I)
            if words and re.sub(r'[^a-z0-9]', '', words[-1][2].lower()) == key and key:
                continue                                    # "we we" -> "we"
            words.append((w['start'], w['end'], text))
    chunks, cur = [], []
    for k, w in enumerate(words):
        cur.append(w)
        text = ' '.join(x[2] for x in cur)
        nxt = words[k + 1] if k + 1 < len(words) else None
        if (nxt is None or len(text) + len(nxt[2]) + 1 > max_chars or nxt[0] - w[1] > max_gap
                or (w[2][-1:] in '.?!' and len(cur) >= 3)):
            chunks.append([cur[0][0], cur[-1][1] + 0.15, text])
            cur = []
    for k in range(len(chunks) - 1):                        # no overlap, >= 1 s on screen
        chunks[k][1] = min(max(chunks[k][1], chunks[k][0] + 1.0), chunks[k + 1][0])
    return [tuple(c) for c in chunks]


def srt_time(t):
    ms = int(round(t * 1000))
    return f'{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}'


def write_srt(chunks, path):
    path.write_text(''.join(f'{i}\n{srt_time(a)} --> {srt_time(b)}\n{t}\n\n'
                            for i, (a, b, t) in enumerate(chunks, 1)))


def read_srt(path):
    out = []
    for block in path.read_text().strip().split('\n\n'):
        lines = block.strip().splitlines()
        if len(lines) >= 3 and '-->' in lines[1]:
            a, b = [sum(float(x) * m for x, m in zip(p.replace(',', '.').split(':'), (3600, 60, 1)))
                    for p in lines[1].split('-->')]
            out.append((a, b, ' '.join(lines[2:])))
    return out


FONT_DIR = Path('/usr/share/fonts/truetype/lato')


def font(size, bold=False):
    from PIL import ImageFont
    return ImageFont.truetype(str(FONT_DIR / ('Lato-Bold.ttf' if bold else 'Lato-Regular.ttf')), size)


def subtitle_image(text, width=1920, size=40):
    """RGBA strip with the subtitle: white text on a rounded, half-transparent box."""
    from PIL import Image, ImageDraw
    f = font(size, bold=True)
    lines = textwrap.wrap(text, 74)              # chunks are <= 60 chars: one line, no orphans
    lh = size + 12
    tw = max(f.getlength(l) for l in lines)
    h = lh * len(lines) + 28
    img = Image.new('RGBA', (width, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x0 = (width - tw) / 2 - 24
    d.rounded_rectangle((x0, 0, x0 + tw + 48, h), radius=14, fill=(0, 0, 0, 175))
    for i, l in enumerate(lines):
        d.text(((width - f.getlength(l)) / 2, 12 + i * lh), l, font=f, fill=(255, 255, 255, 255))
    return np.array(img)


def blend(frame, rgba, x, y, alpha=1.0):
    h, w = rgba.shape[:2]
    roi = frame[y:y + h, x:x + w].astype(np.float32)
    a = rgba[..., 3:4].astype(np.float32) / 255 * alpha
    roi = roi * (1 - a) + rgba[..., [2, 1, 0]].astype(np.float32) * a       # RGBA -> BGR
    frame[y:y + h, x:x + w] = roi.astype(np.uint8)


# -------------------------------------------------------------------------- paper card
def paper_card(info_path):
    """RGBA card (title, authors, reference, figure) from the paper's JSON file."""
    from PIL import Image, ImageDraw
    info = json.loads(Path(info_path).read_text())
    W, pad = 1640, 48
    fig = Image.open(Path(info_path).parent / info['figure']).convert('RGB')
    fw = W - 2 * pad
    fig = fig.resize((fw, int(fig.height * fw / fig.width)), Image.LANCZOS)
    f_label, f_title, f_auth, f_ref = font(30, True), font(50, True), font(27), font(30, True)
    title = textwrap.wrap(info['title'], 62)
    auth = textwrap.wrap(info['authors'], 118)
    h = pad + 44 + 62 * len(title) + 12 + 36 * len(auth) + 14 + 44 + 24 + fig.height + 44 + pad
    img = Image.new('RGBA', (W, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, W, h), radius=26, fill=(255, 255, 255, 250))
    y = pad
    d.text((pad, y), info.get('label', 'Paper'), font=f_label, fill=(30, 110, 200, 255)); y += 44
    for l in title:
        d.text((pad, y), l, font=f_title, fill=(20, 20, 20, 255)); y += 62
    y += 12
    for l in auth:
        d.text((pad, y), l, font=f_auth, fill=(80, 80, 80, 255)); y += 36
    y += 14
    d.text((pad, y), info['ref'], font=f_ref, fill=(170, 40, 40, 255)); y += 44 + 24
    img.paste(fig, (pad, y)); y += fig.height + 10
    d.text((pad, y), info.get('figure_credit', ''), font=font(24), fill=(120, 120, 120, 255))
    return np.array(img)


def show_card(frame, card, w):
    """Dim the video and fade the card in (w = 0..1), with a small rise."""
    if card is None or w <= 0:
        return frame
    out = (frame * (1 - 0.65 * w)).astype(np.uint8)
    e = w * w * (3 - 2 * w)
    h, cw = card.shape[:2]
    s = min(1.0, 1000 / h)
    c = cv2.resize(card, (int(cw * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else card
    y = (1080 - c.shape[0]) // 2 + int(30 * (1 - e))
    blend(out, c, (1920 - c.shape[1]) // 2, max(y, 0), e)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video', type=Path)
    ap.add_argument('audio', type=Path)
    ap.add_argument('--style', choices=['spotlight', 'zoom'], default='spotlight')
    ap.add_argument('--offset', type=float, default=0.0, help='narration starts this many s into the video')
    ap.add_argument('--auto', action='store_true', help='rebuild timeline.txt from the transcript')
    ap.add_argument('--trim', type=float, default=None,
                    help='end the video this many s after the last spoken word (with a fade-out)')
    ap.add_argument('--layout', choices=['auto', 'nav', 'event'], default='auto',
                    help='video layout; auto = event if the video name contains "compensated"')
    ap.add_argument('--paper', type=Path, default=None, help='paper JSON for the "paper" card')
    ap.add_argument('--cut-silence', action='store_true', help='shorten pauses (see above)')
    ap.add_argument('--subtitles', action='store_true', help='burn in subtitles.srt')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    if args.layout == 'event' or (args.layout == 'auto' and 'compensated' in args.video.stem):
        global REGIONS, PANELS, NAMES, KEYWORDS
        REGIONS, PANELS, NAMES, KEYWORDS = EVENT_REGIONS, EVENT_PANELS, EVENT_NAMES, EVENT_KEYWORDS
        print('event-camera layout: plan | events | compensated')
    tag = re.sub(r'[^A-Za-z0-9]+', '_', args.audio.stem).strip('_')
    work = args.video.parent / f'{args.video.stem}_{tag}_narration'
    work.mkdir(exist_ok=True)

    tr = work / 'transcript.json'
    res = json.loads(tr.read_text()) if tr.exists() else transcribe(args.audio, tr)
    tl = work / 'timeline.txt'
    if args.auto or not tl.exists():
        write_timeline(auto_timeline(res), tl)
        print(f'wrote {tl} (edit it and run again to adjust the highlights)')
    rows = [(a + args.offset, b + args.offset, v) for a, b, v in read_timeline(tl)]

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = args.out or args.video.with_name(f'{args.video.stem}_{tag}.mp4')

    # which part of the original timeline ends up in the video
    end = n_frames / fps
    if args.trim is not None:
        last_word = max(w['end'] for seg in res['segments'] for w in seg.get('words', []))
        end = min(end, last_word + args.offset + args.trim)
    rate = 48000
    pcm = audio_pcm(args.audio, rate)
    # the narration starts args.offset s into the video: silence before it
    pcm = np.concatenate([np.zeros((int(args.offset * rate), 2), np.int16), pcm])
    if args.cut_silence:
        sil = [(a + args.offset, b + args.offset) for a, b in find_silences(pcm[int(args.offset * rate):], rate)]
        segs, cuts = keep_segments(sil, end, fps)
        words = [(w['start'] + args.offset, w['end'] + args.offset, w['word'].strip())
                 for seg in res['segments'] for w in seg.get('words', [])]
        lines = [f'# {len(cuts)} pauses shortened, {sum(b - a for a, b in cuts):.1f} s removed '
                 f'(original times; each pause keeps 0.35 s)']
        for a, b in cuts:
            before = ' '.join(w[2] for w in words if w[1] <= a + 0.3)[-45:]
            after = ' '.join(w[2] for w in words if w[0] >= b - 0.3)[:45]
            lines.append(f'{a:7.2f} - {b:7.2f}  ({b - a:4.1f} s)   ...{before} | {after}...')
        (work / 'cuts.txt').write_text('\n'.join(lines) + '\n')
        print(f'{len(cuts)} pauses shortened, {sum(b - a for a, b in cuts):.1f} s removed (see {work / "cuts.txt"})')
    else:
        segs = [(0.0, end)]
    new_end = sum(b - a for a, b in segs)

    subs = []
    if args.subtitles:
        srt = work / 'subtitles.srt'
        if not srt.exists():
            write_srt(subtitle_chunks(res), srt)
            print(f'wrote {srt} (edit the words and run again)')
        subs = [(a + args.offset, b + args.offset, t) for a, b, t in read_srt(srt)]
        write_srt([(remap(a, segs), remap(b, segs), t) for a, b, t in subs], out.with_suffix('.srt'))
        sub_img = {t: subtitle_image(t) for _, _, t in subs}
    card = paper_card(args.paper) if args.paper else None

    # audio: the same pieces as the video
    audio_cut = np.concatenate([pcm[int(round(a * rate)):int(round(b * rate))] for a, b in segs])
    audio_cut = np.concatenate([audio_cut, np.zeros((max(0, int(new_end * rate) - len(audio_cut)), 2), np.int16)])
    raw_audio = work / 'audio_cut.pcm'
    raw_audio.write_bytes(audio_cut[:int(new_end * rate)].tobytes())
    fade = ['-vf', f'fade=t=out:st={max(new_end - 1.2, 0):.2f}:d=1.2',
            '-af', f'afade=t=out:st={max(new_end - 1.2, 0):.2f}:d=1.2'] if args.trim is not None else []
    enc = subprocess.Popen(
        [ffmpeg(), '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
         '-r', str(fps), '-i', '-', '-f', 's16le', '-ar', str(rate), '-ac', '2', '-i', str(raw_audio),
         '-map', '0:v', '-map', '1:a', *fade, '-t', f'{new_end:.2f}', '-c:v', 'libx264', '-preset', 'medium',
         '-crf', '20', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart',
         str(out)], stdin=subprocess.PIPE)
    effect = spotlight if args.style == 'spotlight' else zoom
    written = 0
    for a, b in segs:
        k0, k1 = int(round(a * fps)), int(round(b * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, k0)
        for k in range(k0, k1):
            ok, frame = cap.read()
            if not ok:
                break
            t = k / fps
            best, bw = None, 0.0
            for ra, rb, v in rows:
                w = weight(t, ra, rb)
                if w > bw:
                    best, bw = v, w
            if best == 'paper':
                frame = show_card(frame, card, bw)
            else:
                frame = effect(frame, best, bw)
            for sa, sb, text in subs:
                if sa <= t < sb:
                    im = sub_img[text]
                    blend(frame, im, 0, H - im.shape[0] - 28)
                    break
            try:
                enc.stdin.write(frame.tobytes())
            except BrokenPipeError:
                break
            written += 1
    try:
        enc.stdin.close()
    except BrokenPipeError:
        pass
    enc.wait()
    raw_audio.unlink()
    print(f'wrote {out} ({written / fps:.0f} s, {args.style}'
          f'{", pauses cut" if args.cut_silence else ""}{", subtitles" if subs else ""})')


if __name__ == '__main__':
    main()
