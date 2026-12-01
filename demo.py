"""Quick start: track every target of a MOSE1K video from its first-frame masks and save an overlay of the last frame.

    python demo.py --base sam2.1 --checkpoint checkpoints/sam2.1_hiera_base_plus.pt \
        --video data/MOSE1K/000_interchange_clear_300 --frames 100
"""
import argparse
import os
import shutil
import tempfile
import time

import numpy as np
from PIL import Image

from sam1k import SAM1K

ap = argparse.ArgumentParser()
ap.add_argument("--base", choices=["sam2.1", "sam3"], default="sam2.1")
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--video", default="data/MOSE1K/000_interchange_clear_300")
ap.add_argument("--frames", type=int, default=100, help="track the first N frames")
ap.add_argument("--out", default="demo.jpg")
a = ap.parse_args()

# The tracker reads a folder of JPEG frames; link the first N frames into a temporary folder.
names = sorted(os.listdir(os.path.join(a.video, "JPEGImages")))[:a.frames]
tmp = tempfile.mkdtemp()
for f in names:
    os.symlink(os.path.abspath(os.path.join(a.video, "JPEGImages", f)), os.path.join(tmp, f))
prompt = np.array(Image.open(os.path.join(a.video, "Annotations", names[0][:-4] + ".png")))  # uint16 label map

model = SAM1K.from_pretrained(a.base, a.checkpoint)
t0 = time.time()
for frame_idx, label_map in model.track(tmp, prompt):
    pass
print(f"{len(np.unique(prompt)) - 1} objects, {len(names)} frames in {time.time() - t0:.1f} s")
shutil.rmtree(tmp)

# Overlay of the last frame: every tracked object in its own colour.
lab = label_map.cpu().numpy()
palette = np.random.default_rng(0).integers(40, 256, (int(lab.max()) + 1, 3)).astype(np.uint8)
img = np.array(Image.open(os.path.join(a.video, "JPEGImages", names[-1])).convert("RGB"))
mix = np.where(lab[..., None] > 0, (0.45 * img + 0.55 * palette[lab]).astype(np.uint8), img)
Image.fromarray(mix).save(a.out)
print("saved", a.out, "with", len(np.unique(lab)) - 1, "objects visible in the last frame")
