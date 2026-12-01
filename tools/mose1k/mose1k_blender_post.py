"""Rendered MOSE1K scene (tools/mose1k/mose1k_blender_traffic.py) -> VOS folder with JPEGImages, Annotations and mose1k.json.

Targets are the vehicles with at least --min_vis visible pixels in frame 0, renumbered from 1. The label map of a
frame holds their visible pixels (object-index pass of the renderer), so a vehicle under a deck or behind a building
has no pixel. Fog and rain are added here to the rendered frames, from the weather of scene.json. `sam2` env:

    python tools/mose1k/mose1k_blender_post.py --src <render dir> --out data/MOSE1K/<name>
"""
import argparse
import glob
import json
import os

import cv2
import sys

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_vis", type=int, default=80)
    ap.add_argument("--min_objects", type=int, default=1000)  # MOSE1K keeps only videos with 1000+ targets
    ap.add_argument("--max_motion", type=float, nargs=2, default=(.15, .4))  # per-frame motion / target size: median, p90
    ap.add_argument("--min_survival", type=float, default=0.)  # share of the targets still visible in the last frame (off: a video needs 1000+ targets, not a share per frame)
    a = ap.parse_args()
    sc = json.load(open(f"{a.src}/scene.json"))
    rng = np.random.default_rng(sc["seed"])
    fs = sorted(glob.glob(f"{a.src}/idx/*.npy"))
    n = sc["n_vehicles"]
    area = np.stack([np.bincount(np.load(f).ravel(), minlength=n + 1)[1:n + 1] for f in fs])  # [T, N]; maps streamed
    keep = np.nonzero(area[0] >= a.min_vis)[0]
    if len(keep) < a.min_objects:
        sys.exit(f"{a.src}: {len(keep)} targets < {a.min_objects}, video rejected")
    survival = float((area[-1, keep] > 0).mean())
    if survival < a.min_survival:
        sys.exit(f"{a.src}: only {survival:.2f} of the targets are visible in the last frame (< {a.min_survival}), video rejected")
    # per-frame motion of the kept targets, as a fraction of their size (centroid shift / sqrt(area)), on visible pairs
    H, W = np.load(fs[0]).shape
    yy, xx = np.mgrid[:H, :W]
    ratio = []
    for t in range(0, len(fs) - 1, max(1, (len(fs) - 1) // 12)):
        cen = []
        for l in (np.load(fs[t]), np.load(fs[t + 1])):
            ar = np.bincount(l.ravel(), minlength=n + 1)[1:n + 1].astype(np.float64)
            cy = np.bincount(l.ravel(), yy.ravel(), minlength=n + 1)[1:n + 1] / np.maximum(ar, 1)
            cx = np.bincount(l.ravel(), xx.ravel(), minlength=n + 1)[1:n + 1] / np.maximum(ar, 1)
            cen.append((ar, cy, cx))
        (a0, y0, x0), (a1, y1, x1) = cen
        ok = (a0[keep] >= a.min_vis) & (a1[keep] >= a.min_vis)
        ratio += list((np.hypot(y1 - y0, x1 - x0)[keep] / np.sqrt(np.maximum(a0[keep], 1)))[ok])
    motion = (float(np.median(ratio)), float(np.percentile(ratio, 90))) if ratio else (0.0, 0.0)
    if motion[0] > a.max_motion[0] or motion[1] > a.max_motion[1]:
        sys.exit(f"{a.src}: motion per frame {motion[0]:.2f} / {motion[1]:.2f} of target size exceeds {a.max_motion}, video rejected")
    lut = np.zeros(n + 1, np.uint16)
    lut[keep + 1] = np.arange(1, len(keep) + 1)
    os.makedirs(f"{a.out}/JPEGImages", exist_ok=True)
    os.makedirs(f"{a.out}/Annotations", exist_ok=True)
    os.makedirs(f"{a.out}/AnnotationsAll", exist_ok=True)  # every rendered object (scene ids), incl. later arrivals
    traffic = "scene" not in sc  # rain and snow streaks only for the traffic program (other scenes do not use them)
    for t, f in enumerate(fs):
        l = np.load(f)
        im = np.array(Image.open(f"{a.src}/rgb/{t:05d}.png").convert("RGB")).astype(np.float32)
        if sc["weather"] in ("fog", "murky"):  # haze (grey) or turbid water (green), slow large-scale variation
            if t == 0:
                lo, hi, col = (.35, .6, 205) if sc["weather"] == "fog" else (.25, .45, np.array([88, 118, 92], np.float32))
                haze = cv2.resize(rng.uniform(lo, hi, (6, 10)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
            im = im * (1 - haze) + col * haze
        if traffic and sc["weather"] in ("rain", "snow"):
            k = 2600 if sc["weather"] == "rain" else 1800
            ov = np.zeros((H, W), np.float32)
            xs, ys = rng.integers(0, W, k), rng.integers(0, H, k)
            if sc["weather"] == "rain":
                for x, y in zip(xs, ys):
                    cv2.line(ov, (int(x), int(y)), (int(x + 5), int(y + 26)), .5, 1)
                ov = cv2.GaussianBlur(ov, (0, 0), .8)
            else:
                for x, y in zip(xs, ys):
                    cv2.circle(ov, (int(x), int(y)), int(rng.integers(1, 3)), .8, -1)
                ov = cv2.GaussianBlur(ov, (0, 0), 1.0)
            im = im * (1 - ov[..., None] * .6) + 235 * ov[..., None] * .6
        Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(f"{a.out}/JPEGImages/{t:05d}.jpg", quality=92)
        Image.fromarray(lut[l]).save(f"{a.out}/Annotations/{t:05d}.png")
        Image.fromarray(l.astype(np.uint16)).save(f"{a.out}/AnnotationsAll/{t:05d}.png")
    vis = area[:, keep] / np.maximum(area[:, keep].max(0), 1)
    gone = vis < .05
    meta = dict(scene=sc.get("scene", "interchange"), program=sc.get("scene", "traffic"), weather=sc["weather"], seed=sc["seed"], n_objects=int(len(keep)),
                frames=len(fs), roads=sc["roads"], target_scene_ids=[int(i) + 1 for i in keep], survival=round(survival, 3), motion_med=round(motion[0], 3), motion_p90=round(motion[1], 3),
                objects={str(j + 1): dict(cat=sc["model"][i], road=sc["road"][i], min_vis=round(float(vis[:, j].min()), 3),
                                          mean_vis=round(float(vis[:, j].mean()), 3), hidden_frames=int(gone[:, j].sum()),
                                          reappears=int(((~gone[1:, j]) & gone[:-1, j]).sum()))
                         for j, i in enumerate(keep)})
    json.dump(meta, open(f"{a.out}/mose1k.json", "w"))
    print(os.path.basename(a.out), sc["weather"], len(keep), "hidden at some frame", round(float(gone.any(0).mean()), 3),
          "reappear", round(float((np.array([o["reappears"] for o in meta["objects"].values()]) > 0).mean()), 3))


if __name__ == "__main__":
    main()
