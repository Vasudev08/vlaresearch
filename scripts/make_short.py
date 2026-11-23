#!/usr/bin/env python3
"""Cut a short reel (e.g. 60 s) from a narrated demo: your best sentences, each over the
video moment that shows it best.

Run in the VLA environment (like narrate_demo.py, whose pieces it reuses):
    vla/.venv/bin/python scripts/make_short.py VIDEO AUDIO CLIPS [--paper bags/paper/vamos.json]

CLIPS is a text file, one clip per line (times in seconds):
    audio_start  audio_end  video_start  view     # comment (what you say)
  audio_*      the part of your recording (narrate_demo.py's transcript.json shows word times)
  video_start  where the video plays from during this clip (it plays continuously)
  view         highlight for the clip: a view name (narrate_demo.py --layout event), "paper"
               for the paper card, "all" or "none"

Cut safety: each clip's start and end snap into the pause next to the given time (found in
the AUDIO loudness, not the transcript), so no word is clipped. Two clips that continue each
other in the recording (this clip's audio_start = the previous audio_end) are joined at
exactly that instant, without snapping or fades: the speech flows on while the video
switches (use it to change the picture in the middle of a sentence); pauses inside a clip are
shortened as in narrate_demo.py --cut-silence. Re-transcribe the result to check (the
script prints the words it expected).
Subtitles come from the transcript words inside each clip (with narrate_demo.py's fixes).
Output: <clips name>.mp4 next to the video, and a .srt with the subtitles.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

import narrate_demo as N

# wording fixes on top of narrate_demo.FIXES (phrases Whisper got wrong in these recordings)
PHRASE_FIXES = [('even even spying up', 'events firing up'), ('ego motion', 'ego-motion'),
                ('even camera', 'event camera'), ('off -road', 'off-road'), ('at the stationary', 'stationary')]


def snap_start(t, silences):
    """Move a clip start into the pause before it (keep 0.2 s of that pause)."""
    near = [(s, e) for s, e in silences if t - 0.8 <= e <= t + 0.3]
    if near:
        s, e = max(near, key=lambda x: x[1])
        return max(s, e - 0.2)
    return max(0.0, t - 0.1)


def snap_end(t, silences):
    """Move a clip end into the pause after it (keep 0.3 s of that pause)."""
    near = [(s, e) for s, e in silences if t - 0.3 <= s <= t + 0.8]
    if near:
        s, e = min(near, key=lambda x: x[0])
        return min(e, s + 0.3)
    return t + 0.15


def read_clips(path):
    clips = []
    for line in Path(path).read_text().splitlines():
        body, _, comment = line.partition('#')
        if body.strip():
            a, b, v, view = body.split()[:4]
            clips.append((float(a), float(b), float(v), view, comment.strip()))
    return clips


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video', type=Path)
    ap.add_argument('audio', type=Path)
    ap.add_argument('clips', type=Path)
    ap.add_argument('--paper', type=Path, default=None)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    N.REGIONS, N.PANELS, N.NAMES = N.EVENT_REGIONS, N.EVENT_PANELS, N.EVENT_NAMES   # event layout
    tag = re.sub(r'[^A-Za-z0-9]+', '_', args.audio.stem).strip('_')
    work = args.video.parent / f'{args.video.stem}_{tag}_narration'
    res = json.loads((work / 'transcript.json').read_text())
    out = args.out or args.video.with_name(f'{args.clips.stem}.mp4')

    rate = 48000
    pcm = N.audio_pcm(args.audio, rate)
    silences = N.find_silences(pcm, rate)
    words = [(w['start'], w['end'], w['word'].strip()) for s in res['segments'] for w in s.get('words', [])]
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    card = N.paper_card(args.paper) if args.paper else None

    # plan every clip: audio pieces (pauses shortened), output start, subtitles
    plan, t_out, audio, subs = [], 0.0, [], []
    print('clips (snapped into pauses):')
    clips = read_clips(args.clips)
    for i, (a, b, v0, view, comment) in enumerate(clips):
        join_prev = i > 0 and abs(clips[i - 1][1] - a) < 0.01     # continues the previous clip
        join_next = i + 1 < len(clips) and abs(clips[i + 1][0] - b) < 0.01
        a2 = a if join_prev else snap_start(a, silences)
        b2 = b if join_next else snap_end(b, silences)
        inside = [(s, e) for s, e in silences if s >= a2 and e <= b2]
        segs, _ = N.keep_segments([(s - a2, e - a2) for s, e in inside], b2 - a2, fps)
        segs = [(s + a2, e + a2) for s, e in segs]
        length = sum(e - s for s, e in segs)
        n = int(round(length * fps))
        length = n / fps
        piece = np.concatenate([pcm[int(s * rate):int(e * rate)] for s, e in segs])[:int(length * rate)]
        piece = np.concatenate([piece, np.zeros((int(length * rate) - len(piece), 2), np.int16)])
        ramp = min(len(piece) // 2, int(0.06 * rate))         # 60 ms fades: no clicks at the cuts
        env = np.ones(len(piece), np.float32)
        if not join_prev:
            env[:ramp] = np.linspace(0, 1, ramp)
        if not join_next:
            env[len(piece) - ramp:] = np.linspace(1, 0, ramp)
        audio.append((piece * env[:, None]).astype(np.int16))
        # subtitles from the words of this clip, moved to output time
        cw = [w for w in words if w[0] >= a2 - 0.05 and w[0] < b2 - 0.05 and w[1] <= b2 + 0.3]
        fake = {'segments': [{'words': [{'start': s, 'end': e, 'word': ' ' + x} for s, e, x in cw]}]}
        for sa, sb, text in N.subtitle_chunks(fake):
            for p, q in PHRASE_FIXES:
                text = re.sub(re.escape(p), q, text, flags=re.I)
            subs.append((t_out + N.remap(sa, segs) - N.remap(a2, segs),
                         min(t_out + N.remap(sb, segs) - N.remap(a2, segs), t_out + length), text))
        plan.append((t_out, length, v0, view))
        print(f'  {t_out:5.1f}s +{length:4.1f}s  audio {a2:6.2f}-{b2:6.2f}  video {v0:5.1f}s  {view:11s}  '
              f'"{" ".join(x for _, _, x in cw)}"')
        t_out += length
    # hold the last shot a little after the last word, so the fade-out doesn't swallow it
    TAIL = 1.2
    t0, length, v0, view = plan[-1]
    plan[-1] = (t0, length + TAIL, v0, view)
    audio.append(np.zeros((int(TAIL * rate), 2), np.int16))
    total = t_out + TAIL
    for k in range(len(subs) - 1):                            # no overlaps between clips
        subs[k] = (subs[k][0], min(subs[k][1], subs[k + 1][0]), subs[k][2])
    N.write_srt(subs, out.with_suffix('.srt'))
    sub_img = {t: N.subtitle_image(t) for _, _, t in subs}

    raw = work / 'short_audio.pcm'
    raw.write_bytes(np.concatenate(audio).tobytes())
    enc = subprocess.Popen(
        [N.ffmpeg(), '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
         '-r', str(fps), '-i', '-', '-f', 's16le', '-ar', str(rate), '-ac', '2', '-i', str(raw),
         '-map', '0:v', '-map', '1:a', '-vf', f'fade=t=in:d=0.5,fade=t=out:st={total - 1.0:.2f}:d=1.0',
         '-af', f'afade=t=out:st={total - 1.0:.2f}:d=1.0', '-t', f'{total:.2f}', '-c:v', 'libx264',
         '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
         '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
    for t0, length, v0, view in plan:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(v0 * fps)))
        for k in range(int(round(length * fps))):
            ok, frame = cap.read()
            if not ok:
                break
            t = t0 + k / fps
            w = N.weight(k / fps, 0.0, length) if view not in ('none',) else 0.0
            frame = N.show_card(frame, card, w) if view == 'paper' else N.spotlight(frame, view, w)
            for sa, sb, text in subs:
                if sa <= t < sb:
                    im = sub_img[text]
                    N.blend(frame, im, 0, H - im.shape[0] - 28)
                    break
            enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    enc.wait()
    raw.unlink()
    print(f'wrote {out} ({total:.1f} s) and {out.with_suffix(".srt").name}')


if __name__ == '__main__':
    main()
