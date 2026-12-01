"""Queue jobs that render, check and package the MOSE1K videos of the plan (tools/mose1k/mose1k_manifest.py).

    python tools/mose1k/mose1k_generate.py [--manifest runs/mose1k_stats/plan/manifest.json] [--ids 000,001] > runs/queue/r13_mose1k.tsv

One job per video, shortest videos first so every scene type is seen early. A job renders on its GPU into
RENDER/<id> (rgb PNG + index maps; resumes after a crash), then tools/mose1k/mose1k_blender_post.py applies the hard rules
(1000+ targets, motion, survival) and writes data/MOSE1K/<id>, and tools/mose1k/mose1k_video.py makes a preview with
the ground truth. The index maps are deleted once the video passed; the lossless PNGs stay on the HDD.
Only implemented scene types are queued.
"""
import argparse
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BLENDER = os.environ.get("BLENDER", "blender")  # Blender 4.2
RENDER = os.environ.get("MOSE1K_RENDER", "renders")
OUT = "data/MOSE1K"
PREVIEW = "runs/mose1k/videos"


def job(m):
    vid = m["id"]
    src, log = f"{RENDER}/{vid}", f"{RENDER}/{vid}.log"
    common = f"--seed {m['seed']} --out {src} --frames {m['frames']} --dt 0.5 --samples 64 --gpu"
    if m["scene"] == "interchange":
        render = f"{BLENDER} -b -noaudio -t 16 -P tools/mose1k/mose1k_blender_traffic.py -- --weather {m['condition']} {common}"
    else:
        render = f"{BLENDER} -b -noaudio -t 16 -P tools/mose1k/mose1k_render.py -- --scene {m['scene']} --condition {m['condition']} {common}"
    cmd = (f"cd {ROOT} && mkdir -p {RENDER} {PREVIEW} && {render} > {log} 2>&1"
           f" && python3 tools/mose1k/mose1k_blender_post.py --src {src} --out {OUT}/{vid} >> {log} 2>&1"
           f" && rm -rf {src}/idx"
           f" && python3 tools/mose1k/mose1k_video.py {OUT}/{vid} {PREVIEW}/{vid}.mp4 --width 1920 >> {log} 2>&1")
    return f"r13_m1k_{vid}\t{cmd}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="runs/mose1k_stats/plan/manifest.json")
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    M = [m for m in json.load(open(os.path.join(ROOT, a.manifest))) if m["implemented"]]
    if a.ids:
        want = set(a.ids.split(","))
        M = [m for m in M if m["id"][:3] in want or m["id"] in want]
    for m in sorted(M, key=lambda m: (m["frames"], m["id"])):
        print(job(m))


if __name__ == "__main__":
    main()
