"""Preview video of a MOSE1K clip: frames and ground-truth masks side by side (or frames only), as H.264 mp4.

    python tools/mose1k/mose1k_video.py data/MOSE1K_3d_hf/001_warehouse runs/mose1k_pilot/videos/001_warehouse.mp4 [--fps 20] [--width 1920]
"""
import argparse
import glob
import json
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--rgb_only", action="store_true")
    a = ap.parse_args()
    meta = json.load(open(f"{a.video}/mose1k.json"))
    pal = np.random.default_rng(0).integers(40, 256, (65536, 3)).astype(np.uint8)
    pal[0] = 0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fs = sorted(glob.glob(f"{a.video}/JPEGImages/*.jpg"))
    W = a.width if a.rgb_only else a.width // 2
    H = None
    proc = None
    for f in fs:
        im = np.array(Image.open(f).convert("RGB"))
        if H is None:
            H = int(round(im.shape[0] * W / im.shape[1] / 2)) * 2
            ow = W if a.rgb_only else 2 * W
            proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{H}",
                                     "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", a.out],
                                    stdin=subprocess.PIPE)
        tiles = [im]
        if not a.rgb_only:
            lab = np.array(Image.open(f.replace("JPEGImages", "Annotations").replace(".jpg", ".png")))
            ov = im.copy()
            m = lab > 0
            ov[m] = (.4 * im[m] + .6 * pal[lab[m]]).astype(np.uint8)
            tiles.append(ov)
        tiles = [Image.fromarray(t).resize((W, H), Image.LANCZOS) for t in tiles]
        d = ImageDraw.Draw(tiles[0])
        d.text((12, 10), f"{os.path.basename(a.video)}  {meta['n_objects']} objects  frame {os.path.basename(f)[:-4]}", fill=(255, 255, 255))
        proc.stdin.write(np.hstack([np.array(t) for t in tiles]).tobytes())
    proc.stdin.close()
    proc.wait()
    print(a.out, len(fs), "frames")


if __name__ == "__main__":
    main()
