"""Run the VAMOS planner on images and draw the paths it predicts.

VAMOS's planner is a vision-language model (PaliGemma 2, 3B parameters). You
give it a camera image plus a goal *in that image* (a pixel), optionally with a
language preference, and it writes back a path as text: 5 points in the image,
each encoded as a pair of "<locNNNN>" tokens (coordinates scaled to 0..1023).
Sampling it several times gives several candidate paths.

    prompt:  "Navigate to x=<loc0512>, y=<loc0400>. Stay on the left."
    output:  "<loc0512><loc1000><loc0508><loc0850> ..."   -> 5 (x, y) pixels

Run it through vla/vamos.sh (uses the vla/.venv Python), e.g.:
    vla/vamos.sh datasets/run1/rgb/000010.png
    vla/vamos.sh datasets/run1/rgb/ --goal 320 200 --instruction "Avoid the rock."
Results are saved to vla/outputs/<image name>_paths.png.

Based on upstream/vamos_demo.py (same prompt and decoding), plus 8/4-bit loading
so it fits next to the simulator on an 8 GB GPU.
"""
import argparse
import re
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, BitsAndBytesConfig, PaliGemmaForConditionalGeneration

VLA_DIR = Path(__file__).resolve().parent
LOC_SCALE = 1024  # VAMOS image coordinates run 0..1023 regardless of image size
# Parts kept un-quantized: the image encoder (small, and most sensitive to rounding)
# and lm_head (the output layer; it shares its weights with the input embeddings,
# which 8-bit loading can't handle).
SKIP_MODULES = ['vision_tower', 'multi_modal_projector', 'lm_head']


def load_model(model_dir, quant):
    """Load processor + model. quant: '8bit', '4bit' or 'none' (bfloat16)."""
    quant_config = None
    if quant == '8bit':
        quant_config = BitsAndBytesConfig(
            load_in_8bit=True, llm_int8_skip_modules=SKIP_MODULES)
    elif quant == '4bit':
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=SKIP_MODULES)

    processor = AutoProcessor.from_pretrained(model_dir)
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, quantization_config=quant_config, device_map='cuda')
    model.eval()
    return model, processor


def to_loc(value, size):
    """Pixel coordinate -> VAMOS location number 0..1023."""
    return max(0, min(LOC_SCALE - 1, int(value * LOC_SCALE / size)))


def decode_path(text, width, height):
    """Turn '<loc0512><loc1000>...' into a list of (x, y) pixels (same as upstream)."""
    last_line = text.split('\n')[-1]
    nums = [int(t[4:8]) for t in re.findall(r'<loc\d{4}>', last_line)]
    nums = nums[:len(nums) // 2 * 2]  # drop an unpaired last number
    return [(nums[i] * width / LOC_SCALE, nums[i + 1] * height / LOC_SCALE)
            for i in range(0, len(nums), 2)]


@torch.no_grad()
def predict_paths(model, processor, image, goal_xy, instruction, samples, temperature):
    w, h = image.size
    prompt = f'Navigate to x=<loc{to_loc(goal_xy[0], w):04d}>, y=<loc{to_loc(goal_xy[1], h):04d}>.'
    if instruction:
        prompt += ' ' + instruction
    inputs = processor(text=['<image><bos>' + prompt], images=[image],
                       return_tensors='pt').to('cuda')
    out = model.generate(**inputs, max_new_tokens=10, do_sample=temperature > 0,
                         temperature=temperature if temperature > 0 else None,
                         num_return_sequences=samples)
    texts = processor.batch_decode(out, skip_special_tokens=True)
    paths = [p for p in (decode_path(t, w, h) for t in texts) if len(p) >= 2]
    return prompt, paths


def draw(image, goal_xy, paths, out_file):
    img = image.copy()
    d = ImageDraw.Draw(img)
    for path in paths:
        d.line(path, fill=(0, 220, 255), width=3)
        for x, y in path:
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 255, 255))
    gx, gy = goal_xy
    d.ellipse([gx - 9, gy - 9, gx + 9, gy + 9], outline=(255, 0, 0), width=4)  # goal = red ring
    img.save(out_file)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('images', nargs='+', help='image files and/or folders of .png/.jpg')
    ap.add_argument('--goal', nargs=2, type=float, metavar=('X', 'Y'),
                    help='goal pixel in the image (default: centre, 40%% from the top)')
    ap.add_argument('--instruction', default='', help='optional language preference')
    ap.add_argument('--samples', type=int, default=10, help='candidate paths per image')
    ap.add_argument('--temperature', type=float, default=0.1)
    ap.add_argument('--model', default=str(VLA_DIR / 'models' / 'vamos'))
    ap.add_argument('--quant', choices=['8bit', '4bit', 'none'], default='8bit')
    ap.add_argument('--out', default=str(VLA_DIR / 'outputs'))
    args = ap.parse_args()

    files = []
    for p in map(Path, args.images):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg')) \
            if p.is_dir() else [p]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model, processor = load_model(args.model, args.quant)
    print(f'Model loaded ({args.quant}) in {time.time() - t0:.0f} s, '
          f'GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB')

    for f in files:
        image = Image.open(f).convert('RGB')
        goal = args.goal or (image.width / 2, image.height * 0.4)
        t0 = time.time()
        prompt, paths = predict_paths(model, processor, image, goal, args.instruction,
                                      args.samples, args.temperature)
        out_file = out_dir / f'{f.stem}_paths.png'
        draw(image, goal, paths, out_file)
        print(f'{f.name}: {len(paths)}/{args.samples} valid paths in {time.time() - t0:.1f} s '
              f'-> {out_file}')
    print(f'Prompt used: {prompt}')
    print(f'Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')


if __name__ == '__main__':
    main()
