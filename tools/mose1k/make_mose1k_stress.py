"""Scaling benchmark from one MOSE1K video: N of its targets, N = 16 .. 1024, as nested random subsets (seed 0), so
a larger N contains every smaller one. The video is cut to --frames frames; annotations keep only the chosen targets
with their original ids. Frames are symlinks to the packaged video, which is not modified. There is no meta.json, so
every frame is scored (targets do not divide).

    python3 tools/mose1k/make_mose1k_stress.py --src data/MOSE1K/013_drones_night_300 --out data/stress_m1k
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

NS = [16, 32, 64, 128, 256, 512, 1024]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    src = os.path.abspath(args.src)
    imgs = sorted(os.listdir(os.path.join(src, "JPEGImages")))[:args.frames]
    anns = [np.array(Image.open(os.path.join(src, "Annotations", f[:-4] + ".png"))) for f in imgs]
    pool = np.setdiff1d(np.unique(anns[0]), [0])  # targets prompted in frame 0
    assert len(pool) >= NS[-1], len(pool)
    order = np.random.default_rng(args.seed).permutation(pool)
    for n in NS:
        ids = np.sort(order[:n])
        d = os.path.join(args.out, f"N{n}")
        os.makedirs(os.path.join(d, "JPEGImages"), exist_ok=True)
        os.makedirs(os.path.join(d, "Annotations"), exist_ok=True)
        for f, a in zip(imgs, anns):
            dst = os.path.join(d, "JPEGImages", f)
            if not os.path.lexists(dst):
                os.symlink(os.path.join(src, "JPEGImages", f), dst)
            Image.fromarray(np.where(np.isin(a, ids), a, 0).astype(a.dtype)).save(os.path.join(d, "Annotations", f[:-4] + ".png"))
        json.dump(dict(src=src, frames=len(imgs), seed=args.seed, ids=[int(i) for i in ids]),
                  open(os.path.join(d, "stress.json"), "w"))
        print(n, d, flush=True)


if __name__ == "__main__":
    main()
