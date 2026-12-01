"""The MOSE1K plan: 10 scene types x 6 videos (2 x 300, 2 x 1000, 2 x 2500 frames), each with its condition and seed.

    python tools/mose1k/mose1k_manifest.py --out runs/mose1k_stats/plan   # writes manifest.json and plan.md

The generation queue reads manifest.json; the planned distribution tables come from the same file.
"""
import argparse
import json
import os
from collections import Counter

LENGTHS = [300, 300, 1000, 1000, 2500, 2500]
SCENES = {  # scene type: (categories of its targets, conditions of its six videos, implemented?)
    "interchange": (["car", "SUV", "van", "truck", "special vehicle", "race car"], ["clear", "rain", "overcast", "snow", "dusk", "fog"], True),
    "warehouse": (["parcel", "tote"], ["indoor", "indoor-dim", "indoor", "indoor-dim", "indoor", "indoor-dim"], True),
    "drones": (["drone"], ["night"] * 6, True),
    "fishpond": (["koi", "goldfish", "silver carp", "trout", "bass", "salmon", "tropical fish"],
                 ["clear", "overcast", "clear", "murky", "overcast", "murky"], True),
    "marbles": (["marble"], ["studio"] * 6, True),
    "circuit": (["race car", "car", "SUV"], ["clear", "overcast", "dusk", "clear", "fog", "overcast"], True),
    "birds": (["pigeon", "gull", "starling"], ["clear", "overcast", "dusk", "clear", "fog", "overcast"], False),
    "karting": (["kart"], ["clear", "overcast", "dusk", "clear", "fog", "overcast"], True),  # closed loop seen whole (author: targets should not leave for good)
    "parking": (["car", "SUV", "van", "truck"], ["clear", "overcast", "night", "rain", "clear", "snow"], False),
    "herd": (["sheep", "cow", "goat"], ["clear", "overcast", "dusk", "clear", "fog", "snow"], False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/mose1k_stats/plan")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    M = []
    for si, (scene, (cats, conds, ready)) in enumerate(SCENES.items()):
        for k, (frames, cond) in enumerate(zip(LENGTHS, conds)):
            M.append(dict(id=f"{len(M):03d}_{scene}_{cond}_{frames}", scene=scene, condition=cond, frames=frames,
                          seed=100 * si + k, categories=cats, implemented=ready))
    json.dump(M, open(f"{a.out}/manifest.json", "w"), indent=1)
    fr = sum(m["frames"] for m in M)
    with open(f"{a.out}/plan.md", "w") as f:
        f.write(f"{len(M)} videos, {fr} frames ({fr / 20 / 60:.0f} min at 20 fps), about {len(M) * 1250:,} target tracks, "
                f"about {fr * 1250 / 1e6:.0f} M masks (1250 targets per video)\n\n")
        f.write("| scene | categories | conditions | 300 / 1000 / 2500 frames | ready |\n|---|---|---|---|---|\n")
        for scene, (cats, conds, ready) in SCENES.items():
            f.write(f"| {scene} | {', '.join(cats)} | {', '.join(sorted(set(conds)))} | 2 / 2 / 2 | {'yes' if ready else 'to build'} |\n")
        f.write("\nconditions over all videos: " + ", ".join(f"{k} {n}" for k, n in Counter(m['condition'] for m in M).most_common()) + "\n")
    print(open(f"{a.out}/plan.md").read())


if __name__ == "__main__":
    main()
