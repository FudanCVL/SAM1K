"""Run SAM1K on a VOS-format dataset and score the saved label maps with the MOSE1K metrics.

    # 1. track: one uint16 label map per frame under <out>/<video>/; J&F, frame time and peak memory in <out>/results.jsonl
    python scripts/evaluate.py run --base sam2.1 --checkpoint checkpoints/sam2.1_hiera_base_plus.pt \
        --data data/MOSE1K --videos data/MOSE1K/short.txt --out outputs/sam1k_2.1
    python scripts/evaluate.py run --base sam3 --checkpoint checkpoints/sam3.pt \
        --data data/MOSE1K --videos data/MOSE1K/short.txt --out outputs/sam1k_3
    # 2. score: J&F, J_vis, IDF1, correct and false-mask rate per video and their mean over videos
    python scripts/evaluate.py summarize --data data/MOSE1K --videos data/MOSE1K/short.txt --out outputs/sam1k_2.1

A video folder holds JPEGImages/<frame>.jpg and Annotations/<frame>.png. Every object of the first annotation is
prompted with its mask (VOS protocol) and keeps its id. `run` skips videos already in results.jsonl, so an interrupted
run resumes.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def video_list(data, videos):
    if os.path.isfile(videos):
        return [l.strip() for l in open(videos) if l.strip()]
    if videos:
        return videos.split(",")
    return sorted(v for v in os.listdir(data) if os.path.isdir(os.path.join(data, v, "JPEGImages")))


def run(a):
    import torch
    import torch.nn.functional as F
    from sam1k import SAM1K
    from sam1k.metrics import per_object_f, per_object_iou
    vids = video_list(a.data, a.videos)
    os.makedirs(a.out, exist_ok=True)
    log = os.path.join(a.out, "results.jsonl")
    done = {json.loads(l)["video"] for l in open(log)} if os.path.exists(log) else set()
    model = SAM1K.from_pretrained(a.base, a.checkpoint, **json.loads(a.options))
    for i, v in enumerate(vids):
        if v in done:
            continue
        vd, ad = os.path.join(a.data, v, "JPEGImages"), os.path.join(a.data, v, "Annotations")
        frames = sorted(f for f in os.listdir(vd) if f.lower().endswith((".jpg", ".jpeg")))
        prompt = np.array(Image.open(os.path.join(ad, frames[0][:-4] + ".png")))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rec = dict(video=v, base=a.base, frames=len(frames), objects=int((np.unique(prompt) > 0).sum()))
        times, Js, Fs, gen = [], [], [], model.track(vd, prompt, logits=True)
        try:
            while True:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                try:
                    fidx, ids, lr = next(gen)
                except StopIteration:
                    break
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
                if fidx == 0:
                    continue
                # J and F of every object from its own mask, upsampled in chunks (never N masks at video size)
                gt = torch.from_numpy(np.array(Image.open(os.path.join(ad, frames[fidx][:-4] + ".png"))).astype(np.int64)).cuda()
                H, W = gt.shape
                j, f = [], []
                for s in range(0, len(ids), 64):
                    m = F.interpolate(lr[s:s + 64].float(), size=(H, W), mode="bilinear", align_corners=False)[:, 0]
                    j.append(per_object_iou(m, gt, ids[s:s + 64]))
                    f.append(per_object_f(m, gt, ids[s:s + 64]))
                Js.append(np.concatenate(j))
                Fs.append(np.concatenate(f))
                lab = SAM1K.labels(lr, torch.as_tensor(ids, device="cuda"), H, W)
                p = os.path.join(a.out, v, frames[fidx][:-4] + ".png")
                os.makedirs(os.path.dirname(p), exist_ok=True)
                Image.fromarray(lab.cpu().numpy().astype(np.uint16)).save(p)
            # frame 0 encodes the prompts; frame time is the median over the tracked frames
            Jm, Fm = float(np.stack(Js).mean()), float(np.stack(Fs).mean())
            rec.update(status="ok", J=Jm, F=Fm, JF=(Jm + Fm) / 2, frame_ms_p50=float(np.median(times[1:]) * 1e3),
                       peak_gib=torch.cuda.max_memory_allocated() / 1024 ** 3)
        except torch.OutOfMemoryError as e:
            rec.update(status="OOM", error=str(e).splitlines()[0])
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{i + 1}/{len(vids)}] {v}: {rec['objects']} objects, {rec['status']}, J&F {100 * rec.get('JF', 0):.1f}, "
              f"{rec.get('frame_ms_p50', 0):.0f} ms/frame, {rec.get('peak_gib', 0):.1f} GiB", flush=True)


def summarize(a):
    from sam1k.metrics import video_metrics
    vids = video_list(a.data, a.videos)
    log = os.path.join(a.out, "results.jsonl")
    online = {r["video"]: r for r in map(json.loads, open(log)) if r["status"] == "ok"} if os.path.exists(log) else {}
    res = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for v in vids:
            r = video_metrics(os.path.join(a.out, v), os.path.join(a.data, v, "Annotations"), pool)
            if v in online:  # J and F of each object's own mask, as in the paper (label maps resolve overlaps)
                r.update({k: online[v][k] for k in ("J", "F", "JF", "frame_ms_p50", "peak_gib")})
            res[v] = r
            print(v, {k: round(x, 4) for k, x in r.items() if isinstance(x, float)}, flush=True)
    keys = ["JF", "J", "F", "J_vis", "idf1", "correct", "false_mask"]
    res["mean"] = {k: float(np.mean([res[v][k] for v in vids])) for k in keys}
    src = "per-object masks" if all(v in online for v in vids) else "label maps"
    print(f"mean over {len(vids)} videos (J&F from {src}):", "  ".join(f"{k} {100 * res['mean'][k]:.1f}" for k in keys))
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base", choices=["sam2.1", "sam3"], default="sam2.1")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--options", default="{}", help='json overrides of tracker options, e.g. \'{"classes": [64]}\'')
    s = sub.add_parser("summarize")
    s.add_argument("--workers", type=int, default=16)
    for p in (r, s):
        p.add_argument("--data", required=True, help="dataset root, one folder per video")
        p.add_argument("--videos", default="", help="file with one video per line, or comma-separated names")
        p.add_argument("--out", required=True, help="label maps under <out>/<video>/<frame>.png")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
