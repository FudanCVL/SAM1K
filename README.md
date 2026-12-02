# Tracking over a Thousand Objects with Frozen SAM

Kaining Ying, Henghui Ding<sup>✉</sup><br>
*Fudan University*

[![Project Page](https://img.shields.io/badge/Project-Page-514579?logo=googlechrome&logoColor=white)](https://fudancvl.github.io/robotics/sam1k/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.01656-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.01656)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](SAM1K.pdf)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MOSE1K-ffd21e)](https://huggingface.co/datasets/FudanCVL/MOSE1K)

![SAM1K](assets/teaser.png)

> **TL;DR:** SAM1K tracks a thousand prompted objects in one streaming pass of the unmodified SAM 2.1 or SAM 3 weights. Each object computes only inside an adaptive window, context shared by all objects is computed once per frame, and at 1024 targets on one 48 GiB GPU it runs 13.4× to 14.6× faster than full-frame tracking with the same models. We also release MOSE1K, rendered videos with over a thousand prompted targets each.

## Release

- [x] Paper ([arXiv](https://arxiv.org/abs/2612.01656), [PDF](SAM1K.pdf))
- [x] SAM1K-2.1 and SAM1K-3 inference and evaluation code (Apache-2.0)
- [x] MOSE1K dataset on [Hugging Face](https://huggingface.co/datasets/FudanCVL/MOSE1K) (CC BY-NC-SA 4.0)
- [x] MOSE1K rendering code ([tools/mose1k](tools/mose1k))

SAM1K is training-free and has no weights of its own: it runs the released SAM 2.1 and SAM 3 checkpoints.

## Installation

```bash
git clone https://github.com/FudanCVL/SAM1K.git
cd SAM1K
pip install -e .
```

Install the base tracker you want to run and download its checkpoint into `checkpoints/`. Our results use [SAM 2](https://github.com/facebookresearch/sam2) at commit `c2ec8e1` with `sam2.1_hiera_base_plus.pt` (PyTorch 2.7), and [SAM 3](https://github.com/facebookresearch/sam3) at commit `bfbed07` with `sam3.pt` (PyTorch 2.5).

```bash
pip install git+https://github.com/facebookresearch/sam2.git@c2ec8e1
pip install git+https://github.com/facebookresearch/sam3.git@bfbed07
```

## Quick Start

SAM1K takes a folder of JPEG frames and either the label map of the first frame (one id per object) or point clicks. It yields a label map for every frame, where each object keeps its prompt id.

```python
import numpy as np
from PIL import Image
from sam1k import SAM1K

model = SAM1K.from_pretrained("sam2.1", "checkpoints/sam2.1_hiera_base_plus.pt")   # or "sam3", "checkpoints/sam3.pt"
video = "data/MOSE1K/000_interchange_clear_300"
prompt = np.array(Image.open(f"{video}/Annotations/00000.png"))                     # 1,028 targets
for frame_idx, label_map in model.track(f"{video}/JPEGImages", prompt):
    ...   # label_map: [H, W] tensor, 0 = background, else the object's prompt id
```

Points work the same way: `model.track(frames, points={1: [[x, y]], 2: [[x, y]]})`. [demo.py](demo.py) tracks the first 100 frames of a MOSE1K video and saves an overlay of the last frame:

```bash
python demo.py --base sam2.1 --checkpoint checkpoints/sam2.1_hiera_base_plus.pt --video data/MOSE1K/000_interchange_clear_300
```

The first video compiles the image encoder and captures CUDA graphs, which takes a few minutes; later videos start at once. `SAM1K.from_pretrained(..., classes=[64])` (or `[72]` for SAM 3) fixes every window to the full frame and reduces SAM1K to the official per-object tracker.

## Evaluation

MOSE1K and its layout are described in [docs/DATA.md](docs/DATA.md). `run` tracks every target from its first-frame mask, scores J&F of each object's own mask and saves label maps; `summarize` adds J<sub>vis</sub>, IDF1, the share of correct target-frames and the false-mask rate from the label maps.

```bash
python scripts/evaluate.py run --base sam2.1 --checkpoint checkpoints/sam2.1_hiera_base_plus.pt \
    --data data/MOSE1K --videos data/MOSE1K/short.txt --out outputs/sam1k_2.1
python scripts/evaluate.py summarize --data data/MOSE1K --videos data/MOSE1K/short.txt --out outputs/sam1k_2.1
```

MOSE1K Short, paper and this code (one 48 GiB RTX 4090):

| Method | J&F | J<sub>vis</sub> | IDF1 | Correct | FP |
|---|---|---|---|---|---|
| SAM1K-2.1 (paper) | 61.5 | 45.0 | 60.6 | 56.1 | 15.7 |
| SAM1K-2.1 (this code) | 61.3 | 44.9 | 60.5 | 55.9 | 15.7 |
| SAM1K-3 (paper) | 65.3 | 51.7 | 66.6 | 64.9 | 31.7 |
| SAM1K-3 (this code) | 65.3 | 51.7 | 66.6 | 64.9 | 31.7 |

SAM1K-2.1 differs from the paper by at most 0.3 J&F per video, as two runs of the same code do: some GPU kernels are not deterministic, and a thousand coupled tracks amplify their rounding over 300 frames.

The released SAM 2.1, SAM 3.1 and SAM-MT predictors run out of memory on every MOSE1K video. The window policy keeps the frame time near a target using per-window costs measured on an RTX 4090 (`cost_ms` in [sam1k/api.py](sam1k/api.py)); other GPUs run the same algorithm, with possibly different window sizes.

The scaling clips of the paper (16 to 1,024 targets of one video, 100 frames) are nested random subsets:

```bash
python tools/mose1k/make_mose1k_stress.py --src data/MOSE1K/013_drones_night_300 --out data/stress/013a --seed 0
```

## License

The code is released under the [Apache-2.0 License](LICENSE). MOSE1K is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for non-commercial research. SAM 2.1 and SAM 3 keep their own licenses.

## Citation

```bibtex
@article{ying2026sam1k,
  title   = {Tracking over a Thousand Objects with Frozen SAM},
  author  = {Ying, Kaining and Ding, Henghui},
  journal = {arXiv preprint arXiv:2612.01656},
  year    = {2026}
}
```
