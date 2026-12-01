"""MOSE1K metrics. Per-object J and F are scored online from each object's own mask (scores_per_object; overlapping
masks are allowed, as in the paper), the identity and visibility metrics from label maps of every frame (uint16 PNG, one object id per pixel, 0 = background).

Every target keeps the id of its first-frame prompt, which is also its ground-truth id; the ground truth holds the
visible pixels only and is empty while a target is fully occluded or outside the frame. Frame 0 (the prompt) is not
scored. Per video:

  JF        DAVIS J and boundary F per target and frame (both empty -> 1, one empty -> 0), averaged over frames, then
            targets; the boundary tolerance is 0.008 of the image diagonal. The paper scores each object's own mask
            (`evaluate.py run`); the same quantity from label maps (`video_metrics`) is lower where masks overlap.
  J_vis     mean IoU over visible target-frames.
  correct   share of visible target-frames with IoU >= 0.5 against the own ground truth.
  idf1      mask IDF1: a prediction matches a ground-truth target in a frame at IoU >= 0.5; predicted and true tracks
            are put in one-to-one correspondence that maximises the matched frames (Hungarian).
  false_mask  share of absent target-frames (empty ground truth) with a non-empty prediction (FP in the paper).
"""
import os

import numpy as np
import torch
from PIL import Image


def _boundary(m):
    """DAVIS seg2bmap on a bool crop: a pixel differs from its right, bottom or bottom-right neighbour."""
    e, s, se = np.zeros_like(m), np.zeros_like(m), np.zeros_like(m)
    e[:, :-1], s[:-1, :], se[:-1, :-1] = m[:, 1:], m[1:, :], m[1:, 1:]
    return (m ^ e) | (m ^ s) | (m ^ se)


def boundary_f(p, g, r):
    """Boundary F of bool masks p, g (same crop) with tolerance radius r pixels (DAVIS f_measure)."""
    bp, bg = _boundary(p), _boundary(g)
    if not bp.any() and not bg.any():
        return 1.0
    if not bp.any() or not bg.any():
        return 0.0
    import cv2
    k = 2 * int(np.ceil(r)) + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dp = cv2.dilate(bp.astype(np.uint8), disk) > 0
    dg = cv2.dilate(bg.astype(np.uint8), disk) > 0
    prec = (bp & dg).sum() / bp.sum()
    rec = (bg & dp).sum() / bg.sum()
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def read(path):
    return np.array(Image.open(path)).astype(np.int64)


def frame_scores(job):
    """Per-target scores of one frame: J, F, visibility, prediction present, and the (pred, gt) pairs at IoU >= 0.5."""
    pred_png, gt_png, ids = job
    p, g = read(pred_png), read(gt_png)
    H, W = g.shape
    r = max(1, int(np.ceil(0.008 * np.hypot(H, W))))
    M = int(max(p.max(), g.max(), ids.max())) + 1
    inter = np.bincount((p * M + g).ravel(), minlength=M * M).reshape(M, M)
    ap, ag = inter.sum(1), inter.sum(0)
    union = ap[:, None] + ag[None, :] - inter
    iou = inter / np.maximum(union, 1)
    u = union[ids, ids]
    J = np.where(u > 0, iou[ids, ids], 1.0)
    vis, has = ag[ids] > 0, ap[ids] > 0
    F = np.ones(len(ids))
    for k in np.nonzero(u > 0)[0]:
        if not (vis[k] and has[k]):
            F[k] = 0.0
            continue
        o = ids[k]
        ys, xs = np.nonzero((g == o) | (p == o))
        y0, y1 = max(ys.min() - r - 2, 0), min(ys.max() + r + 3, H)
        x0, x1 = max(xs.min() - r - 2, 0), min(xs.max() + r + 3, W)
        F[k] = boundary_f(p[y0:y1, x0:x1] == o, g[y0:y1, x0:x1] == o, r)
    pi, gi = np.nonzero(iou[1:, 1:] >= .5)
    pairs = list(zip((pi + 1).tolist(), (gi + 1).tolist()))
    n_pred = int(has.sum())
    return J, F, vis, has, iou[ids, ids], pairs, n_pred


def video_metrics(pred_dir, gt_dir, pool=None):
    """Metrics of one video from <pred_dir>/<frame>.png against <gt_dir>/<frame>.png (frame names of the ground truth)."""
    frames = sorted(os.listdir(gt_dir))
    ids = np.unique(read(os.path.join(gt_dir, frames[0])))
    ids = ids[ids > 0]
    jobs = [(os.path.join(pred_dir, f), os.path.join(gt_dir, f), ids) for f in frames[1:]]
    out = list(pool.map(frame_scores, jobs, chunksize=4) if pool else map(frame_scores, jobs))
    J, F, V, P, IoU = (np.stack([o[k] for o in out]) for k in range(5))
    match = {}
    for o in out:
        for a in o[5]:
            match[a] = match.get(a, 0) + 1
    n_gt, n_pred = int(V.sum()), sum(o[6] for o in out)
    idtp = 0.0
    if match:
        from scipy.optimize import linear_sum_assignment
        Pi, Gi = sorted({a for a, _ in match}), sorted({b for _, b in match})
        pix, gix = {a: k for k, a in enumerate(Pi)}, {b: k for k, b in enumerate(Gi)}
        C = np.zeros((len(Pi), len(Gi)))
        for (a, b), c in match.items():
            C[pix[a], gix[b]] = c
        r, c = linear_sum_assignment(-C)
        idtp = float(C[r, c].sum())
    Jm, Fm = float(J.mean(0).mean()), float(F.mean(0).mean())
    absent = ~V
    return dict(frames=len(frames), targets=int(len(ids)), J=Jm, F=Fm, JF=(Jm + Fm) / 2,
                J_vis=float(IoU[V].mean()), correct=float((IoU[V] >= .5).mean()),
                idf1=2 * idtp / max(n_gt + n_pred, 1),
                false_mask=float(P[absent].sum() / max(absent.sum(), 1)))


# ---------------------------------------------------------------- per-object J and F of one frame on the GPU

@torch.no_grad()
def per_object_iou(pred, gt, obj_ids, chunk=64):
    """pred: [N, H, W] logits, channel i <-> obj_ids[i]; gt: [H, W] instance map. Both empty -> 1."""
    ious = []
    for s in range(0, len(obj_ids), chunk):
        p = pred[s:s + chunk] > 0
        g = gt[None] == torch.as_tensor(obj_ids[s:s + chunk], device=gt.device)[:, None, None]
        inter = (p & g).flatten(1).sum(1).float()
        union = (p | g).flatten(1).sum(1).float()
        ious.append(torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union)).cpu())
    return torch.cat(ious).numpy()


def _bmap(m):
    """DAVIS seg2bmap for [N, H, W] bool masks (davis2017-evaluation, metrics.py)."""
    e, s, se = torch.zeros_like(m), torch.zeros_like(m), torch.zeros_like(m)
    e[:, :, :-1], s[:, :-1, :], se[:, :-1, :-1] = m[:, :, 1:], m[:, 1:, :], m[:, 1:, 1:]
    b = (m ^ e) | (m ^ s) | (m ^ se)
    b[:, -1, :] = m[:, -1, :] ^ e[:, -1, :]
    b[:, :, -1] = m[:, :, -1] ^ s[:, :, -1]
    b[:, -1, -1] = False
    return b


_DISK = {}


def _dilate(b, r):
    """Binary dilation of [H, W] bool with a disk of radius r (skimage.morphology.disk), as a convolution."""
    if r not in _DISK:
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        _DISK[r] = torch.from_numpy((x * x + y * y <= r * r).astype(np.float32))
    k = _DISK[r].to(b.device, torch.float16)[None, None]
    return torch.nn.functional.conv2d(b[None, None].half(), k, padding=r)[0, 0] > 0


@torch.no_grad()
def per_object_f(pred, gt, obj_ids, chunk=64, bound_th=0.008):
    """Boundary F per object as in the DAVIS 2017 evaluation (tolerance 0.008 of the image diagonal, disk dilation).
    Both empty -> 1. Dilation runs on the bounding box of the two boundaries plus the tolerance, which is exact."""
    H, W = gt.shape
    r = int(np.ceil(bound_th * np.sqrt(H * H + W * W)))
    out = np.ones(len(obj_ids), np.float32)
    for s in range(0, len(obj_ids), chunk):
        p = pred[s:s + chunk] > 0
        ids = torch.as_tensor(obj_ids[s:s + chunk], device=gt.device)[:, None, None]
        bp, bg = _bmap(p), _bmap(gt[None] == ids)
        npix_p, npix_g = bp.flatten(1).sum(1).tolist(), bg.flatten(1).sum(1).tolist()
        both = bp | bg
        rows, cols = both.any(2), both.any(1)
        for k in range(len(npix_p)):
            n_p, n_g = npix_p[k], npix_g[k]
            if n_p == 0 and n_g == 0:
                continue
            if n_p == 0 or n_g == 0:
                out[s + k] = 0.0
                continue
            ys, xs = torch.nonzero(rows[k])[:, 0], torch.nonzero(cols[k])[:, 0]
            y0, y1 = max(int(ys[0]) - r, 0), min(int(ys[-1]) + r + 1, H)
            x0, x1 = max(int(xs[0]) - r, 0), min(int(xs[-1]) + r + 1, W)
            cp, cg = bp[k, y0:y1, x0:x1], bg[k, y0:y1, x0:x1]
            prec = float((cp & _dilate(cg, r)).sum()) / n_p
            rec = float((cg & _dilate(cp, r)).sum()) / n_g
            out[s + k] = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return out
