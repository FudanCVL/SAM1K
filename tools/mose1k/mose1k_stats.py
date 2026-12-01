"""MOSE1K statistics: scene and category distribution, video length, target count, target size and challenge attributes.

    python tools/mose1k/mose1k_stats.py data/MOSE1K [more dirs ...] --out runs/mose1k_stats

Every video dir holds JPEGImages/, Annotations/ (uint16 ids) and mose1k.json (from tools/mose1k/mose1k_blender_post.py). Per-object
measurements use every k-th frame (about 60 frames per video). Challenge attributes are computed from the masks, so the
same definitions apply to every video:

  OCC  heavy occlusion      >= 25% of targets are fully hidden (< 5% of their largest area) on some frame inside the image
  DR   disappear-reappear   >= 10% of targets vanish for >= 1 s and come back
  OV   out of view          >= 10% of targets leave the image and come back
  SO   small objects        >= 50% of targets have median area < 16^2 px (tiny)
  CR   crowding             median target has >= 6 other targets within 3 body sizes
  LA   look-alikes          median target has >= 4 same-category targets within 3 body sizes
  SV   scale variation      >= 20% of targets change area by more than 4x while visible
  AW   adverse visibility   rain, snow, fog or murky water
  LL   low light            night, dusk or dim indoor light
  LV   long video           >= 2500 frames
"""
import argparse
import glob
import json
import os
from collections import Counter

import numpy as np
from PIL import Image

FPS = 20
# fine model names -> category shown in the statistics
CATEGORY = {
    "sedan": "car", "sedan-sports": "car", "hatchback-sports": "car", "taxi": "car", "police": "car",
    "suv": "SUV", "suv-luxury": "SUV", "van": "van", "ambulance": "special vehicle", "firetruck": "special vehicle",
    "garbage-truck": "special vehicle", "truck": "truck", "truck-flat": "truck", "delivery": "truck", "delivery-flat": "truck",
    "race": "race car", "race-future": "race car", "parcel": "parcel", "tote": "tote", "drone": "drone", "marble": "marble",
}
TINY, SMALL, MEDIUM = 16 ** 2, 32 ** 2, 64 ** 2  # 1000+ targets in 1080p: COCO's 32^2 / 96^2 would call nearly all small


def category(name):
    return CATEGORY.get(name, name)


def video_stats(v):
    meta = json.load(open(f"{v}/mose1k.json"))
    fs = sorted(glob.glob(f"{v}/Annotations/*.png"))
    T, N = len(fs), int(meta["n_objects"])
    step = max(1, T // 60)
    idx = list(range(0, T, step))
    H = W = None
    area, cy, cx, border = [], [], [], []
    for t in idx:
        lab = np.array(Image.open(fs[t])).astype(np.int64)
        if H is None:
            H, W = lab.shape
            yy, xx = np.mgrid[:H, :W]
        a = np.bincount(lab.ravel(), minlength=N + 1)[1:N + 1].astype(np.float64)
        area.append(a)
        cy.append(np.bincount(lab.ravel(), yy.ravel(), minlength=N + 1)[1:N + 1] / np.maximum(a, 1))
        cx.append(np.bincount(lab.ravel(), xx.ravel(), minlength=N + 1)[1:N + 1] / np.maximum(a, 1))
        edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        b = np.zeros(N, bool)
        b[edge[edge > 0] - 1] = True
        border.append(b)
    area, cy, cx, border = map(np.stack, (area, cy, cx, border))  # [F, N]
    amax = area.max(0)
    vis = area / np.maximum(amax, 1)
    gone = vis < .05
    near_edge = border | ((cx < 20) | (cx > W - 20) | (cy < 20) | (cy > H - 20)) & (area > 0)
    # a target is "out of view" on a frame when it is gone and was last seen touching the border
    last_edge = np.zeros(N, bool)
    out = np.zeros_like(gone)
    for f in range(len(idx)):
        out[f] = gone[f] & last_edge
        last_edge = np.where(~gone[f], near_edge[f], last_edge)
    hidden_in = gone & ~out
    min_gap = max(1, int(round(FPS / step)))  # 1 s in sampled frames

    def back_after(mask):  # target vanishes for >= 1 s and is seen again
        res = np.zeros(N, bool)
        for j in range(N):
            run = 0
            for f in range(len(idx)):
                if mask[f, j]:
                    run += 1
                else:
                    if run >= min_gap and f > run:
                        res[j] = True
                    run = 0
        return res

    dr, ov = back_after(gone), back_after(out)
    med_area = np.array([np.median(area[:, j][area[:, j] > 0]) if (area[:, j] > 0).any() else 0 for j in range(N)])
    visible = vis > .5
    scale_var = np.array([(area[visible[:, j], j].max() / max(area[visible[:, j], j].min(), 1)) if visible[:, j].sum() > 1 else 1
                          for j in range(N)])
    # neighbours on the first frame within 3 body sizes, all and same category
    cats = [category(meta["objects"][str(j + 1)]["cat"]) for j in range(N)]
    a0 = area[0]
    ok = a0 > 0
    P = np.stack([cx[0], cy[0]], 1)[ok]
    r = 3 * np.sqrt(a0[ok])
    d = np.linalg.norm(P[:, None] - P[None], axis=2)
    nb = (d < r[:, None]) & ~np.eye(len(P), dtype=bool)
    cat_ok = np.array(cats)[ok]
    same = nb & (cat_ok[:, None] == cat_ok[None])
    weather = meta.get("weather", "clear")
    s = dict(video=os.path.basename(v), scene=meta.get("scene", "interchange"), weather=weather, frames=T, seconds=T / FPS,
             n_objects=N, categories=dict(Counter(cats)),
             size=dict(tiny=int((med_area < TINY).sum()), small=int(((med_area >= TINY) & (med_area < SMALL)).sum()),
                       medium=int(((med_area >= SMALL) & (med_area < MEDIUM)).sum()), large=int((med_area >= MEDIUM).sum())),
             median_area=float(np.median(med_area)), occluded_frac=float((hidden_in.any(0)).mean()), dr_frac=float(dr.mean()),
             ov_frac=float(ov.mean()), small_frac=float((med_area < TINY).mean()),
             neighbours=float(np.median(nb.sum(1))) if len(P) else 0.0, same_neighbours=float(np.median(same.sum(1))) if len(P) else 0.0,
             scale_var_frac=float((scale_var > 4).mean()), motion_med=meta.get("motion_med"), motion_p90=meta.get("motion_p90"))
    s["challenges"] = [k for k, on in [
        ("OCC", s["occluded_frac"] >= .25), ("DR", s["dr_frac"] >= .10), ("OV", s["ov_frac"] >= .10),
        ("SO", s["small_frac"] >= .5), ("CR", s["neighbours"] >= 6), ("LA", s["same_neighbours"] >= 4),
        ("SV", s["scale_var_frac"] >= .2), ("AW", weather in ("rain", "snow", "fog", "murky")), ("LL", weather in ("night", "dusk", "indoor-dim")),
        ("LV", T >= 2500)] if on]
    return s


CHALLENGES = ["OCC", "DR", "OV", "SO", "CR", "LA", "SV", "AW", "LL", "LV"]


def figure(S, cat, size, ch, out):
    """Four-panel statistics figure in the paper style (tools/mose1k/paper_style.py); writes out.pdf and out.png."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import paper_style as ps
    ps.setup()
    P = ps.PALETTE
    scenes = sorted({s["scene"] for s in S})
    fig, ax = plt.subplots(1, 4, figsize=(6.9, 1.75), gridspec_kw=dict(width_ratios=[1.3, 1, 1.15, 1.2], wspace=.75))
    # r12 (opus r11): no length panel, every video of a split has the same length (given in the caption)
    BAR = "#6E6E80"  # neutral grey: no method colour in a dataset figure (figure review r1)
    # (a) target tracks per category
    top = cat.most_common(12)[::-1]
    a0 = ax[0]
    ps.chart(a0, grid=None)
    a0.grid(axis="x", color=ps.GRID, lw=.6)
    a0.barh(range(len(top)), [n for _, n in top], color=BAR, height=.7)
    a0.set_yticks(range(len(top)), [k if k.isupper() else k.title() for k, _ in top], fontsize=6.5)
    ps.plain_log(a0, "x")
    a0.set_xlabel("Target Tracks (Log Scale)")
    ps.panel(a0, "a", "Categories")
    # (b) targets per video, one labelled point per video
    a2 = ax[1]
    ps.chart(a2, grid=None)
    a2.grid(axis="x", color=ps.GRID, lw=.6)
    Sv = sorted(S, key=lambda s: s["video"])
    n = [s["n_objects"] for s in Sv]
    a2.hlines(range(len(Sv)), 900, n, color=BAR, lw=1.2)
    a2.scatter(n, range(len(Sv)), s=14, color=BAR, zorder=3)
    for i, x in enumerate(n):
        a2.text(x + 45, i, f"{x:,}", va="center", fontsize=5.5, color=ps.INK)
    a2.set_yticks(range(len(Sv)), [f"{s['video'][:3]} {s['scene'].capitalize()}" for s in Sv], fontsize=6)
    a2.invert_yaxis()
    a2.set_xlim(900, max(n) * 1.17)
    a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a2.set_xticks([1000, 1500])
    a2.set_xlabel("Targets per Video")
    ps.panel(a2, "b", "Targets")
    # (c) target size per scene type, stacked shares; medium and large merged (no large target occurs)
    a3 = ax[2]
    ps.chart(a3, grid=None)
    a3.grid(axis="x", color=ps.GRID, lw=.6)
    groups = [("Tiny $<16^2$", ["tiny"]), ("Small $16^2$–$32^2$", ["small"]), (r"$\geq32^2$", ["medium", "large"])]
    cols = ["#3F3F4E", "#9C9CB0", "#DADAE4"]
    left = np.zeros(len(scenes))
    for (nm, keys), c in zip(groups, cols):
        v = np.array([sum(s["size"][k] for s in S if s["scene"] == sc for k in keys) / sum(sum(s["size"].values()) for s in S if s["scene"] == sc)
                      for sc in scenes]) * 100
        bars = a3.barh(range(len(scenes)), v, left=left, color=c, height=.66, label=nm)
        for b, x in zip(bars, v):
            if x >= 9:
                a3.text(b.get_x() + x / 2, b.get_y() + b.get_height() / 2, f"{x:.0f}", ha="center", va="center", fontsize=5.5,
                        color="white" if c == cols[0] else ps.INK)
        left += v
    a3.set_yticks(range(len(scenes)), [sc.capitalize() for sc in scenes], fontsize=6.5)
    a3.invert_yaxis()
    a3.set_xlim(0, 100)
    a3.set_xticks([0, 50, 100])
    a3.set_xlabel("Targets (%)")
    a3.legend(ncol=3, loc="upper center", fontsize=5.5, handlelength=.7, columnspacing=.5, handletextpad=.25,
              borderaxespad=0, bbox_to_anchor=(.4, -.32))
    ps.panel(a3, "c", "Size (Pixels)")
    # (d) challenges (horizontal bars: ten labels stay apart); zero counts are written out
    a4 = ax[3]
    ps.chart(a4, grid=None)
    a4.grid(axis="x", color=ps.GRID, lw=.6)
    v = [ch.get(k, 0) for k in CHALLENGES]
    bars = a4.barh(range(len(CHALLENGES)), v, color=BAR, height=.66)
    for bb, x in zip(bars, v):
        a4.text(x + max(v) * .03, bb.get_y() + bb.get_height() / 2, f"{x}", va="center", fontsize=5.5)
    a4.set_yticks(range(len(CHALLENGES)), CHALLENGES, fontsize=6)
    a4.invert_yaxis()
    a4.set_xlabel("Videos")
    a4.set_xlim(0, max(max(v), 1) * 1.25)
    ps.panel(a4, "d", "Challenges")
    a4.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=4))
    ps.save(fig, out + ".pdf")
    ps.save(fig, out + ".png", dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="runs/mose1k_stats")
    ap.add_argument("--videos", default="", help="file with one video name per line (the evaluated cohort); default: all")
    ap.add_argument("--from_json", action="store_true", help="only redraw the figure from <out>/per_video.json")
    a = ap.parse_args()
    vids = sorted(v for d in a.dirs for v in glob.glob(f"{d}/*") if os.path.exists(f"{v}/mose1k.json"))
    if a.videos:
        keep = {l.strip() for l in open(a.videos) if l.strip()}
        vids = [v for v in vids if os.path.basename(v) in keep]
        assert len(vids) == len(keep), f"cohort videos missing: {keep - {os.path.basename(v) for v in vids}}"
    os.makedirs(a.out, exist_ok=True)
    if a.from_json:  # redraw from the stored per-video statistics
        S = json.load(open(f"{a.out}/per_video.json"))
        cat, size = Counter(), Counter()
        for s in S:
            cat.update(s["categories"])
            size.update(s["size"])
        figure(S, cat, size, Counter(c for s in S for c in s["challenges"]), f"{a.out}/stats")
        return
    S = []
    for v in vids:
        s = video_stats(v)
        S.append(s)
        print(f"{s['video']:28s} {s['scene']:12s} {s['frames']:5d} fr {s['n_objects']:5d} obj  {' '.join(s['challenges'])}", flush=True)
    json.dump(S, open(f"{a.out}/per_video.json", "w"), indent=1)

    cat = Counter()
    for s in S:
        cat.update(s["categories"])
    size = Counter()
    for s in S:
        size.update(s["size"])
    ch = Counter(c for s in S for c in s["challenges"])
    summ = dict(videos=len(S), frames=int(sum(s["frames"] for s in S)), tracks=int(sum(s["n_objects"] for s in S)),
                masks_approx=int(sum(s["frames"] * s["n_objects"] for s in S)),
                scenes=dict(Counter(s["scene"] for s in S)), categories=dict(cat.most_common()), sizes=dict(size),
                challenges=dict(ch.most_common()), weather=dict(Counter(s["weather"] for s in S)),
                frames_hist=dict(Counter(s["frames"] for s in S)),
                objects=dict(min=min(s["n_objects"] for s in S), median=float(np.median([s["n_objects"] for s in S])),
                             max=max(s["n_objects"] for s in S)))
    json.dump(summ, open(f"{a.out}/summary.json", "w"), indent=1)

    figure(S, cat, size, ch, f"{a.out}/stats")

    with open(f"{a.out}/summary.md", "w") as f:
        f.write(f"videos {summ['videos']}, frames {summ['frames']}, target tracks {summ['tracks']}, masks ~{summ['masks_approx']:,}\n\n")
        f.write("| video | scene | frames | targets | tiny/small/med/large | occluded | DR | OV | neighbours | same-cat | challenges |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
        for s in S:
            z = s["size"]
            f.write(f"| {s['video']} | {s['scene']} | {s['frames']} | {s['n_objects']} | {z['tiny']}/{z['small']}/{z['medium']}/{z['large']} | "
                    f"{100 * s['occluded_frac']:.0f}% | {100 * s['dr_frac']:.0f}% | {100 * s['ov_frac']:.0f}% | {s['neighbours']:.0f} | "
                    f"{s['same_neighbours']:.0f} | {' '.join(s['challenges'])} |\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
