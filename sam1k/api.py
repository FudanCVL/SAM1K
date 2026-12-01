"""SAM1K: a windowed tracker on frozen SAM 2.1 or SAM 3 weights that tracks every object of a first-frame label map
(or of point prompts) through a folder of JPEG frames.

    from sam1k import SAM1K
    model = SAM1K.from_pretrained("sam2.1", "checkpoints/sam2.1_hiera_base_plus.pt")
    for frame_idx, label_map in model.track("video/JPEGImages", prompt_label):
        ...  # label_map: [H, W] int64 tensor, 0 = background, else the object id of the prompt

The model weights are never changed. With every window fixed to the full token grid (classes=[64] for SAM 2.1,
classes=[72] for SAM 3) the trackers reduce to the official per-object trackers.
"""
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

# Tracker options of the paper. cost_ms holds the per-window costs (ms) measured on an RTX 4090; the window policy
# uses them only to keep the frame time near lat_target, so other GPUs give the same masks up to that choice.
SAM1K_21 = dict(
    classes=[8, 12, 16, 24, 32, 48, 64], lost_size=32, lat_target=120, sat_tokens=64, graphs="manual",
    compile_backbone="max-autotune-no-cudagraphs", tok_chunk=16384, enc_halo=0, search_budget=-1, search_min=0,
    shrink_delay=10, edge_retry=16, bg_ctx=-1, bg_ctx_max=64, ctx_shared=True, ctx_exact=True, anchor=True,
    confirm=True, doubt_ratio=0, doubt_abs=4.0, doubt_hold=0, retry_shrink="full", full_fast=True, warm_eager=True,
    dec_ctx=True, policy_v2=True,
    cost_ms={"8": 0.0416, "12": 0.1048, "16": 0.2019, "24": 0.6152, "32": 1.3564, "48": 4.9192, "64": 5.6737,
             "fixed_full": 15.91, "fixed": 36.59,
             "sat": {"8": 0.0704, "12": 0.1185, "16": 0.234, "24": 0.6305, "32": 1.3636, "48": 4.9518}})
SAM1K_3 = dict(
    classes=[18, 27, 36, 54, 72], lost_size=36, lat_target=200, sat_tokens=64, graphs="manual", tok_chunk=20736,
    enc_halo=0, search_budget=-1, search_min=0, shrink_delay=10, edge_retry=16, bg_ctx=-1, bg_ctx_max=72,
    ctx_shared=True, ctx_exact=True, anchor=True, confirm=True, cond_tol=0.001, doubt_ratio=0.0, doubt_abs=4.0,
    doubt_hold=1, doubt_full=True, dec_ctx=True, policy_v2=True,
    cost_ms={"fixed": 67.4, "9": 0.0661, "14": 0.1183, "18": 0.2496, "27": 0.736, "36": 1.6156, "54": 4.5589,
             "72": 10.4014, "sat": {"18": 0.3928, "27": 0.7491, "36": 1.6319, "54": 4.5589}})
OPTIONS = {"sam2.1": SAM1K_21, "sam3": SAM1K_3}


def build_sam2(checkpoint):
    """Official SAM 2.1 Hiera-B+ video predictor without post-processing."""
    from sam2.build_sam import build_sam2_video_predictor
    return build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_b+.yaml", checkpoint, apply_postprocessing=False,
                                      hydra_overrides_extra=["++model.non_overlap_masks=false"])


def build_sam3(checkpoint):
    """SAM 3 tracker (non-multiplex) with the SAM 3 image backbone, weights from sam3.pt."""
    try:
        import flash_attn_interface  # noqa: F401
    except ImportError:  # the tracker never calls FA3; satisfy the import of sam3 with SDPA
        fa = types.ModuleType("flash_attn_interface")
        fa.flash_attn_func = lambda q, k, v, **kw: F.scaled_dot_product_attention(q, k, v)
        sys.modules["flash_attn_interface"] = fa
    from sam3.model_builder import build_tracker
    model = build_tracker(apply_temporal_disambiguation=False, with_backbone=True)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    mapped = {}
    for k, v in state.items():
        if k.startswith("tracker."):
            mapped[k[len("tracker."):]] = v
        elif k.startswith("detector.backbone.vision_backbone."):
            mapped["backbone." + k[len("detector.backbone."):]] = v
    missing = [k for k in model.state_dict() if k not in mapped and "freqs_cis" not in k]
    assert not missing, f"missing weights: {missing[:8]}"
    model.load_state_dict(mapped, strict=False)
    return model.cuda().eval()


class LabelMasks:
    """Lazy [N, H, W] bool masks of a label map; the trackers only take len() and slices."""

    def __init__(self, lab, ids):
        self.lab, self.ids = lab, torch.as_tensor(ids, device=lab.device)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, s):
        return self.lab[None] == self.ids[s][:, None, None]


class SAM1K:
    def __init__(self, base, model, tracker):
        self.base, self.model, self.tracker = base, model, tracker

    @classmethod
    def from_pretrained(cls, base="sam2.1", checkpoint=None, **options):
        """base: "sam2.1" (SAM1K-2.1, checkpoint sam2.1_hiera_base_plus.pt) or "sam3" (SAM1K-3, checkpoint sam3.pt).
        options replace single tracker options of the paper, e.g. classes=[64] for full-frame windows."""
        kw = dict(OPTIONS[base], **options)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if base == "sam2.1":
                from .sam2_window import WindowSAM2
                model = build_sam2(checkpoint)
                tracker = WindowSAM2(model, **kw)
            else:
                from .sam3_window import WindowSAM3
                model = build_sam3(checkpoint)
                tracker = WindowSAM3(model, **kw)
        return cls(base, model, tracker)

    def track(self, video_dir, prompt_label=None, points=None, logits=False):
        """Tracks every prompted object through the JPEG frames of video_dir (sorted by name).

        prompt_label: [H, W] integer label map of the first frame, one id per object (numpy array or PIL image), or
        points: {object id: [[x, y], ...]} positive clicks in the first frame (video pixels).
        Yields (frame_idx, label_map [H, W] int64 cuda tensor): every pixel takes the id of the object with the highest
        positive logit, 0 where no object is positive. Frame 0 returns the prompt as the tracker encodes it.
        logits=True yields (frame_idx, object ids, low-res logits [N, 1, 256, 256] for SAM 2.1 or 288 for SAM 3) instead;
        upsample them bilinearly to the video size, positive logits are the object's mask."""
        n = sum(f.lower().endswith((".jpg", ".jpeg")) for f in os.listdir(video_dir))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.model.init_state(video_path=video_dir, offload_video_to_cpu=n > 200)
            H, W = state["video_height"], state["video_width"]
            if prompt_label is not None:
                lab = torch.as_tensor(np.asarray(prompt_label).astype(np.int64)).cuda()
                ids = sorted(int(i) for i in torch.unique(lab).tolist() if i > 0)
                prompt = dict(masks=LabelMasks(lab, ids))
            else:
                ids = sorted(int(i) for i in points)
                prompt = dict(points=[points[i] for i in ids])
            id_t = torch.as_tensor(ids, device="cuda")
            for fidx, lr in self.tracker.track(state["images"], (H, W), **prompt):
                yield (fidx, ids, lr) if logits else (fidx, self.labels(lr, id_t, H, W))
            del state

    @staticmethod
    def labels(lr, ids, H, W, chunk=32):
        """Low-res logits [n, 1, h, w] -> label map at video resolution, merged in chunks of objects."""
        best = torch.full((H, W), float("-inf"), device=lr.device)
        lab = torch.zeros((H, W), dtype=torch.int64, device=lr.device)
        for s in range(0, len(lr), chunk):
            x = F.interpolate(lr[s:s + chunk].float(), size=(H, W), mode="bilinear", align_corners=False)[:, 0]
            v, a = x.max(0)
            upd = v > best
            best = torch.where(upd, v, best)
            lab = torch.where(upd, ids[s:s + chunk][a], lab)
        return torch.where(best > 0, lab, torch.zeros_like(lab))
