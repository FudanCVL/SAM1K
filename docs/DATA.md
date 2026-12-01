# MOSE1K

MOSE1K is a benchmark of 10 rendered videos (5 Short, 5 Long) with over a thousand prompted targets each; two further rendered videos, 013 and 031, only provide stress clips. Every video is rendered with Blender (Cycles) from a procedural scene, and an object-index pass gives exact masks of every target, including occlusion and exit.

| Split | Videos | Frames per video | Targets per video | Used for |
|---|---|---|---|---|
| Short | 000, 006, 012, 018, 024 | 300 | 1,028 to 1,636 | main table |
| Long | 003, 008, 009, 014, 032 | 1,000 | 1,023 to 1,545 | main table |
| Stress sources | 000, 006, 013, 018, 024, 031 | first 100 | 16 to 1,024 | scaling clips |

Scenes: a highway interchange with elevated decks (interchange), parcels on conveyor belts (warehouse), a drone show above a city at night (drones), fish in a pond seen from above (fishpond), marbles on a pegged board (marbles), and a race circuit with a bridge and a tunnel (circuit).

## Layout

```
MOSE1K/
├── short.txt                      # video names of each split, one per line
├── long.txt
├── stress_extra.txt               # the two stress sources outside Short and Long
└── 000_interchange_clear_300/
    ├── JPEGImages/00000.jpg ...   # 1920 x 1080
    ├── Annotations/00000.png ...  # uint16 label maps
    └── mose1k.json                # per-video and per-target attributes
```

- `Annotations/<frame>.png` holds the visible pixels of every target, with ids 1..N. A target that is fully occluded or outside the frame has no pixel in that frame. The ids of frame 0 are the targets: every one of them is prompted with its frame-0 mask (VOS protocol), and a tracker must keep its id.
- `mose1k.json`: `scene`, `program`, `weather`, `seed`, `frames`, `n_objects` (targets), `survival` (share of targets visible in the last frame), `motion_med` and `motion_p90` (centroid motion per frame relative to target size, over targets), and `objects`, which maps every target id to its category `cat`, its minimum and mean visible fraction `min_vis` and `mean_vis`, the number of frames it is hidden `hidden_frames`, and how often it reappears `reappears`. `roads` and the per-target `road` record the generator layout (roads, belts or flight levels) and are not needed for evaluation.

## Metrics

`scripts/evaluate.py` scores frames 1.. of every video (frame 0 is the prompt):

- **J&F**: DAVIS J and boundary F (tolerance 0.008 of the image diagonal) per target and frame, where an empty prediction on an empty ground truth counts 1; averaged over frames, then targets, then videos. Each target is scored on its own predicted mask.
- **J<sub>vis</sub>**: mean IoU over the target-frames where the target is visible.
- **IDF1**: a predicted id matches a ground-truth target in a frame at IoU ≥ 0.5; predicted and true tracks are put in one-to-one correspondence that maximises the matched frames.
- **Correct**: share of visible target-frames with IoU ≥ 0.5 against the own ground truth.
- **FP**: share of target-frames with an empty ground truth where the prediction is not empty.

J<sub>vis</sub>, IDF1, Correct and FP are computed from label maps (one id per pixel), the output format of a multi-object tracker.

## Scaling clips

`tools/mose1k/make_mose1k_stress.py` cuts the first 100 frames of a video and keeps N = 16, 32, ..., 1,024 of its targets as nested random subsets, so a larger N contains every smaller one. The paper uses seed 0 on 000, 006, 018, 024 and 031, and seeds 0 and 1 on 013.

## Rendering

`tools/mose1k/` holds the generator: `mose1k_manifest.py` writes the plan (scene, condition, seed and length of every video), `mose1k_blender_traffic.py` and `mose1k_render.py` render the scenes in Blender 4.2 with an object-index pass, `mose1k_blender_post.py` keeps the targets visible in frame 0 and writes the VOS folders, and `mose1k_generate.py` queues the three steps for every video. The renderer reads CC0 assets (Kenney Car Kit, Poly Haven textures and skies) and Objaverse models from `$MOSE1K_ASSETS`; set `$BLENDER` to the Blender binary.
