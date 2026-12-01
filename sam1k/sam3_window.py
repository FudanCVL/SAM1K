"""Windowed per-object SAM 3 tracker ("SAM1K-3"): WindowSAM2 (sam1k/sam2_window.py) on the SAM 3 (non-multiplex)
tracker, `sam3.model_builder.build_tracker(apply_temporal_disambiguation=False, with_backbone=True)`.

Every object is tracked by the unmodified SAM 3 tracker weights, but its memory attention + mask decoder run only on
an S x S token window around it instead of the full 72 x 72 grid (1008 px / stride 14). Training-free; with
classes=(72,) it reduces to the official per-frame path of Sam3TrackerPredictor (up to bf16 noise).

Code reuse. The window policy, factorized memory, prompt anchor, exact shared outside context, edge retry, shrink delay,
adaptive window floor (lat_target) and adaptive absent-object search are WindowSAM2's own code: this module loads a
separate instance of sam2_window.py whose module constant G is 72 (`core` below), and subclasses its WindowSAM2. Only
the model-specific parts are overridden:
  * RoPE is applied in float32 (as sam3.sam.rope.apply_rotary_enc) instead of in the activation dtype;
  * the memory attention is `transformer.encoder`, the memory encoder `maskmem_backbone` with SAM 3's mask chain
    (low-res 288 -> 1008 bilinear -> sigmoid*20-10 -> 1152 antialiased -> 4 stride-2 convs -> 72), run on region crops;
  * memory tokens are concatenated as in the official tracker (bf16 maskmem + fp32 pointers -> fp32);
  * prompt frame: SAM 3's add_new_mask / preflight semantics (see _init_frame and _encode_patches).

SAM 3 prompt-frame semantics reproduced from sam3_tracking_predictor.py / sam3_tracker_base.py:
  * mask prompts (VOS protocol): add_new_mask outputs the input mask at video resolution as +-1024 logits, later
    objects' masks overriding earlier ones; preflight consolidates them to 288 (antialiased). The object score is
    +10 if the (1152-res, antialiased) input mask is non-empty, else -10 (_use_mask_as_output), i.e. presence comes
    from the prompt mask, not from the decoder. The object pointer comes from the decoder on the mask prompt.
  * point prompts: the decoder on the image features + no_mem_embed (multimask with 1 point, dynamic otherwise).
  * the prompt-frame memory is encoded by the preflight consolidation: low-res logits -> 1008, a *global* per-pixel
    non-overlap over all objects (always on in SAM 3's _consolidate_temp_output_across_obj, independent of
    non_overlap_masks_for_mem_enc), then *binarized* (is_mask_from_pts=True), unlike SAM 2.1's sigmoid of the logits.
  * frame-0 presence for the window policy: the object score alone (as WindowSAM2).

Speed paths. graphs="manual" captures memory attention + decoder (eager; torch.compile of SAM 3's decoder diverges)
in CUDA graphs for batches below direct_tokens window tokens; larger batches (e.g. full windows) run directly without
padding. compile_mem_attn compiles only the memory attention (bf16-level differences).

Extra options (off in configS3I): global_ctx = P x P block means of the memory outside the window as extra
cross-attention keys; mem_ctx_cond = exact prompt-frame memory outside the window in the cross-attention
(_xattn_exact). Neither improves stress_sheep N64 at fixed window classes (runs/sam3win_test/abl, jobs s3_abl2/3).

Fixes (off by default, on in configS3J; runs/sam3win_test/fix):
  * cond_tol: the prompt-frame non-overlap test (an object keeps a 1008-res pixel where its logit equals the per-pixel
    max over all objects) compared a crop-upsampled logit with the full-map-upsampled max; bilinear interpolation of a
    crop differs by up to 0.035 on the +-1024 mask-prompt logits, so with an exact comparison ~30% of the objects' own
    pixels were dropped from their prompt-frame memory (stress_sheep N64, S=18 regions: 5521 of 7852 kept).
    This, not the window itself, was the main loss on small objects: stress_sheep N64 59.6 -> 74.2 (official 74.4).
  * dec_full: the mask decoder's two-way transformer runs on the full grid (window tokens pasted on the shared
    background pass); SAM 3's decoder tokens attend to the whole image. bg_ptr: the shared background pass also reads
    the mean object pointers. Together about +0.5 J on stress_sheep at +20-35 ms per frame.

Development context options (all off by default; only S < G):
  * dec_ctx: keep window image tokens in the decoder, completing its three token-to-image attentions with cached
    shared outside states using core._dec_transformer / core._attn_dec_ctx. Alternative to dec_full.
  * mem_xctx: core._attn_cross_ctx over shared outside background memory, without object-dependent absence shifts.
    mem_xctx_frames=0 uses all real history frames; k > 0 uses the first min(k, M), prompt frame first. Alternative
    to mem_ctx_cond (which retains its present / absent variants) and global_ctx.
  * policy_v2: passed through to the core's window/search/retry policy and video-start reset.
dec_ctx and mem_xctx do not enable bg_ctx implicitly. The decoder stays eager inside CUDA graphs.

Usage (inside torch.inference_mode + bf16 autocast):
    trk = WindowSAM3(model, **json.load(open("runs/diag_sparse/configS3I.json")))
    for t, logits in trk.track(images, video_hw, masks=masks): ...
logits: [n_out, 1, 288, 288] low-res mask logits (full-frame canvas) for `out_idx`.
"""
import importlib.util
import math
import os
import sys

import torch
import torch.nn.functional as F

G = 72  # token grid (1008 / 14)
PX = 14  # image px per token
MPX = 16  # memory-encoder mask px per token (1152 / 72)


def _load_core(g):
    """A separate instance of sam2_window.py with token grid g (module-level G and the _grid default)."""
    name = f"sam1k._sam2_window_g{g}"
    if name in sys.modules:
        return sys.modules[name]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam2_window.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.G = g
    mod._grid.__defaults__ = (1, g)
    mod._rot = _rot32  # SAM 3 applies RoPE in float32 (used by _attn, _attn_exact_ctx inside the core)
    sys.modules[name] = mod
    return mod


def _rot32(x, cs):
    """RoPE as sam3.sam.rope.apply_rotary_enc: float32 rotation, cast back to x's dtype. x: [B, M*L, D];
    cs = (cos, sin) [B, L, D/2] (float32), shared by the M consecutive groups of L tokens."""
    c, s = cs
    B, Lp, D = x.shape
    L = c.shape[1]
    xf = x.float().reshape(B, Lp // L, L, D // 2, 2)
    if not torch.compiler.is_compiling():  # eager: the official complex product (bit-identical)
        f = torch.complex(c.float(), s.float())[:, None]
        return torch.view_as_real(torch.view_as_complex(xf.contiguous()) * f).reshape(B, Lp, D).type_as(x)
    a, b = xf[..., 0], xf[..., 1]  # compiled: real arithmetic (complex ops are not compiled), fp32-ulp differences
    c, s = c[:, None].float(), s[:, None].float()
    return torch.stack((a * c - b * s, a * s + b * c), -1).reshape(B, Lp, D).type_as(x)


core = _load_core(G)
NO_OBJ = core.NO_OBJ
_grid = core._grid


def _lse_chunked(q, k, bias, max_elems=1 << 26):
    """log-sum-exp over keys of the scaled logits q k^T / sqrt(D) (+ bias [B, K]) -> [B, L] float32, in batch chunks."""
    B, L, D = q.shape
    K = k.shape[1]
    cb = max(1, max_elems // max(1, L * K))
    out = []
    for i in range(0, B, cb):
        lg = torch.matmul(q[i:i + cb], k[i:i + cb].transpose(1, 2)).float() / math.sqrt(D)
        if bias is not None:
            lg = lg + bias[i:i + cb, None, :].float()
        out.append(torch.logsumexp(lg, -1))
    return torch.cat(out)


def _xattn_exact(a, t2, fq, k_in, memory, n_sp, kmask, fk, x):
    """Memory cross-attention of window queries over the window memory keys (+ pointers, anchor) plus every token
    outside the window of the prompt-frame memory, where the outside tokens are the prompt frame's shared background
    memory (exact, merged through log-sum-exp as core._attn_exact_ctx; no per-object key copies).
    x = (kc, vc [V, G*G, D]: rotated keys / values of the shared prompt-frame memory, V variants (present / absent);
    vi [B]: variant per object; kci, vci [B, L, D]: the same at the window positions; kca, vca [B, L, D], am [B, L]:
    the same at the anchor positions, am True where the anchor token lies outside the window (read from the object's
    own prompt-frame memory instead, so its shared copy is removed))."""
    kc, vc, vi, kci, vci, kca, vca, am = x
    q = _rot32(a.q_proj(t2), fq)
    k, v = a.k_proj(k_in), a.v_proj(memory)
    fk = fq if fk is None else fk
    k = torch.cat([_rot32(k[:, :n_sp], fk), k[:, n_sp:]], 1)
    B, L, D = q.shape
    bias = None if kmask is None else kmask.to(q.dtype)
    if core.F32_MERGE["on"]:  # r12 control: fp32 merge terms (core._attn_lse_f32)
        o1, l1 = core._attn_lse_f32(q[:, None], k[:, None], v[:, None], bias)
        o1, l1 = o1[:, 0], l1[:, 0]
    else:
        o1 = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None],
                                            attn_mask=None if bias is None else bias[:, None, None, :])[:, 0]
        l1 = _lse_chunked(q, k, bias)
    o2, l2 = core._fa_m(q, kci, vci)  # shared tokens inside the window (removed)
    qf = q.reshape(1, B * L, -1)
    o3, l3 = zip(*[core._fa_m(qf, kc[j:j + 1], vc[j:j + 1]) for j in range(kc.shape[0])])
    ar = torch.arange(B, device=q.device)
    o3 = torch.stack(o3).view(-1, B, L, D)[vi, ar]
    l3 = torch.stack(l3).view(-1, B, L)[vi, ar]
    mx = torch.maximum(l1, l3)
    w1, w2, w3 = (l1 - mx).exp(), (l2 - mx).exp(), (l3 - mx).exp()
    num = w1[..., None] * o1.float() + w3[..., None] * o3.float() - w2[..., None] * o2.float()
    rem = w2
    if kca is not None:  # shared tokens at the anchor positions outside the window (removed)
        lg = torch.matmul(q, kca.transpose(1, 2)).float() / math.sqrt(D)
        lg = lg.masked_fill(~am[:, None, :], -1e30)
        l4 = torch.logsumexp(lg, -1)
        o4 = torch.matmul(torch.softmax(lg, -1).to(vca.dtype), vca)
        w4 = (l4 - mx).exp()
        num = num - w4[..., None] * o4.float()
        rem = rem + w4
    o = num / (w1 + (w3 - rem).clamp(min=0))[..., None]
    return a.out_proj(o.to(t2.dtype))


def _mem_attn3(ma, curr, curr_pos, memory, memory_pos, c, s, n_sp, km_cross, fk, ctx, x):
    """core._mem_attn with the exact prompt-frame outside context x in the cross-attention (_xattn_exact)."""
    fq = (c, s)
    out = curr + 0.1 * curr_pos
    k_in = memory + memory_pos
    for li, ly in enumerate(ma.layers):
        t2 = ly.norm1(out)
        if ctx is None:
            out = out + core._attn(ly.self_attn, t2, t2, t2, fq, t2.shape[1])
        else:
            out = out + core._attn_exact_ctx(ly.self_attn, t2, fq, ctx[0][li], ctx[1][li], ctx[2][li], ctx[3][li])
        t2 = ly.norm2(out)
        xl = (x[0][li], x[1][li], x[2], x[3][li], x[4][li], None if x[5] is None else x[5][li],
              None if x[6] is None else x[6][li], x[7])
        out = out + _xattn_exact(ly.cross_attn_image, t2, fq, k_in, memory, n_sp, km_cross, fk, xl)
        t2 = ly.norm3(out)
        out = out + ly.linear2(ly.activation(ly.linear1(t2)))
    return ma.norm(out)


def _decode_full3(m, pixf, pef, fidx, S, hr1, hr0, sparse, no_mask):
    """core._decode with the two-way transformer of the mask decoder on the full grid: pixf [B, C, G, G] (the window
    tokens pasted on the shared background pass), pef [1, C, G, G] dense PE. The output upscaling and mask heads are
    local (stride-2 transposed convs), so they run on the window part fidx [B, S*S] of the decoder's image tokens only."""
    d = m.sam_mask_decoder
    B = pixf.shape[0]
    tok = torch.cat([d.obj_score_token.weight, d.iou_token.weight, d.mask_tokens.weight], 0)
    tok = torch.cat([tok[None].expand(B, -1, -1), sparse.expand(B, -1, -1)], 1)
    hs, src = d.transformer(pixf + no_mask.reshape(1, -1, 1, 1), pef, tok)  # src [B, G*G, C]
    src = torch.gather(src, 1, fidx[:, :S * S, None].expand(-1, -1, src.shape[-1]))  # satellites follow the window
    src = src.transpose(1, 2).reshape(B, -1, S, S)
    dc1, ln1, act1, dc2, act2 = d.output_upscaling
    up = act1(ln1(dc1(src) + hr1))
    up = act2(dc2(up) + hr0)
    mt = hs[:, 2:2 + d.num_mask_tokens]
    hyper = torch.stack([d.output_hypernetworks_mlps[i](mt[:, i]) for i in range(d.num_mask_tokens)], 1)
    masks = (hyper @ up.flatten(2)).reshape(B, -1, 4 * S, 4 * S)
    iou = d.iou_prediction_head(hs[:, 1])
    score = d.pred_obj_score_head(hs[:, 0]).float()
    masks, iou, mt = masks[:, 1:], iou[:, 1:], mt[:, 1:]
    best = iou.argmax(-1)
    ar = torch.arange(B, device=pixf.device)
    appear = score > 0
    lr = torch.where(appear[:, :, None, None], masks[ar, best][:, None].float(), NO_OBJ)
    ptr = m.obj_ptr_proj(mt[ar, best])
    lam = appear.float()
    ptr = lam * ptr + (1 - lam) * m.no_obj_ptr
    return lr, ptr.float(), score


def _track_core3(m, curr, curr_pos, memory, memory_pos, c, s, n_sp, S, pe, hr1, hr0, sparse, no_mask, kbias=None,
                 kc=None, ks=None, ek=None, ev=None, eki=None, evi=None, mem_attn=None, xkc=None, xvc=None, xvi=None,
                 xkci=None, xvci=None, xkca=None, xvca=None, xam=None, fill=None, pef=None, fidx=None,
                 mk=None, mv=None, mki=None, mvi=None, mib=None, dk=None, dv=None, dki=None, dvi=None, xpe=None):
    """Memory attention + mask decoder for one batch of windows (single graph in CUDA-graph mode). kbias: additive
    cross-attention key bias [B, Lk] (padded memory frames / pointers, anchor tokens inside the window). kc, ks: RoPE
    of the spatial memory keys if they differ from the queries' (anchor). ek, ev, eki, evi: exact shared outside
    context of the self-attention (core._attn_exact_ctx). xkc ... xam: exact prompt-frame outside context of the
    cross-attention (_xattn_exact; per-layer tensors stacked on dim 0). mem_attn: core._mem_attn or a compiled version
    of it. mk ... mib / dk ... dvi: core memory-cross / decoder caches, passed as tensors so graph replay refreshes
    every cache. The mask decoder always runs eagerly: torch.compile of SAM 3's decoder diverges from eager (wrong object
    pointers / mask choice, checked with runs/sam3win_test/debug_graphs2.py), so CUDA graphs capture this function
    uncompiled."""
    B = curr.shape[0]
    fk = None if kc is None else (kc, ks)
    ctx = None if ek is None else (ek, ev, eki, evi)
    if xkc is not None:
        pix = _mem_attn3(m.transformer.encoder, curr, curr_pos, memory, memory_pos, c, s, n_sp, kbias, fk, ctx,
                         (xkc, xvc, xvi, xkci, xvci, xkca, xvca, xam))
    else:
        xctx = None if mk is None else (mk, mv, mki, mvi, mib)
        pix = (mem_attn or core._mem_attn)(m.transformer.encoder, curr, curr_pos, memory, memory_pos, c, s, n_sp,
                                           None, kbias, fk, ctx, xctx=xctx)
    if fill is not None:  # dec_full: decoder on the full grid, outside the window the shared background pass
        C = pix.shape[-1]
        pixf = fill[None].expand(B, -1, -1).clone().scatter_(2, fidx[:, None, :].expand(-1, C, -1),
                                                               pix.transpose(1, 2).to(fill.dtype))
        return _decode_full3(m, pixf.view(B, C, G, G), pef, fidx, S, hr1, hr0, sparse, no_mask)
    xpix = None
    if xpe is not None:  # satellite tokens (sat_tokens) follow the S * S window tokens
        pix, xpix = pix[:, :S * S], pix[:, S * S:]
    pix = pix.transpose(1, 2).reshape(B, -1, S, S)
    return core._decode(m, pix, pe, hr1, hr0, sparse, no_mask, dk, dv, dki, dvi, xpix, xpe)


def _mask_chain3(lr, scale, bias, cmax=None, tol=0.0):
    """Low-res logits [B, 1, 4R, 4R] of an R x R token region -> memory-encoder mask input [B, 1, 16R, 16R], as SAM 3:
    1008-grid bilinear upsampling, sigmoid (or, prompt frame, non-overlap against the per-pixel max over all objects
    cmax [B, 1, 14R, 14R] and binarization), scale / bias, antialiased resize to the 1152 grid.
    tol: an object keeps a pixel if its logit is >= cmax - tol * max(|cmax|, 1). cmax comes from upsampling the full
    low-res maps, hr from upsampling a crop; bilinear interpolation of a crop is not bit-identical to that of the full
    map (up to 0.035 on the +-1024 logits of mask prompts, runs/sam3win_test/fix/diag8.py), so with tol=0 about 30% of
    the objects' own pixels (hr == cmax up to rounding) are dropped from their prompt-frame memory."""
    R = lr.shape[-1] // 4
    hr = F.interpolate(lr.float(), size=(PX * R, PX * R), mode="bilinear", align_corners=False)
    if cmax is None:
        mask = torch.sigmoid(hr)
    else:
        hr = torch.where(hr >= cmax - tol * cmax.abs().clamp(min=1.0), hr, hr.clamp(max=-10.0))
        mask = (hr > 0).float()
    mask = mask * scale + bias
    return F.interpolate(mask, size=(MPX * R, MPX * R), mode="bilinear", align_corners=False, antialias=True)


def _mem_enc3(me, pix, mask):
    """SimpleMaskEncoder on a [B, C, R, R] feature crop and its [B, 1, 16R, 16R] (1152-grid) mask input."""
    x = me.pix_feat_proj(pix) + me.mask_downsampler.encoder(mask)
    return me.out_proj(me.fuser(x))


def _enc_core3(me, pix, lr, scale, bias):
    return _mem_enc3(me, pix, _mask_chain3(lr, scale, bias))


# per-object cost table (ms per object and window class, plus fixed per-frame cost) for the lat_target policy,
# measured with profiling/cost_sam3win.py on an RTX 4090 (runs/profiling/cost_sam3/cost.json, = configS3I.json)
COST_MS_DEFAULT = {"fixed": 66.0, 9: 0.0661, 14: 0.1183, 18: 0.2496, 27: 0.736, 36: 1.6156, 54: 4.5589, 72: 10.4014}
UNSUPPORTED = dict(key_pool=0, mem_ctx=0, dec_size=0, diag=None, adapter=None, pos_mode="abs",
                   bg_memory=True, token_budget=0, full_tokens=0, backoff=0)


class WindowSAM3(core.WindowSAM2):
    def __init__(self, model, classes=(9, 14, 18, 27, 36, 54, 72), lost_size=72, cost_ms=None, init_chunk=32,
                 graph_backbone=False, compile_mem_attn=False, direct_tokens=2 * G * G, mem_ctx_cond=False,
                 mem_ctx_max=G - 1, dec_full=False, bg_ptr=False, cond_tol=0.0, **kw):
        for k, v in UNSUPPORTED.items():  # WindowSAM2 options not ported to SAM 3 (ablations / diagnostics)
            assert kw.get(k, v) == v, f"WindowSAM3 does not support {k}={kw[k]!r}"
        assert kw.get("bg_ctx", 0) == 0 or (kw["bg_ctx"] == -1 and kw.get("ctx_exact")), \
            "WindowSAM3 supports the shared outside context only in its exact form (bg_ctx=-1, ctx_exact=True)"
        assert not (kw.get("global_ctx") and kw.get("ctx_shared")), \
            "WindowSAM3 implements global_ctx only with the exact window subtraction (ctx_shared=False)"
        assert kw.get("graphs", False) in (False, "manual")
        cost_ms = {(int(k) if str(k).isdigit() else k): v for k, v in (cost_ms or COST_MS_DEFAULT).items()}  # "fixed", "sat"
        self.init_chunk = init_chunk
        # direct_tokens: with graphs, batches of at least this many query tokens (e.g. full-grid windows) are
        # compute bound; they run without CUDA graph, without padding the batch / memory frames / pointers (flash
        # attention without key bias), i.e. as the official tracker
        self.direct_tokens = direct_tokens
        # mem_ctx_cond: windows of at most mem_ctx_max tokens also read, in the memory cross-attention, every token
        # outside the window of the prompt-frame memory (exact, from the prompt frame's shared background memory;
        # _xattn_exact). SAM 3 needs memory keys outside the window as an attention sink: restricting the
        # cross-attention of all memory frames to the window loses accuracy, keeping any one frame's outside tokens
        # does not (runs/sam3win_test/debug9.py)
        self.mem_ctx_cond, self.mem_ctx_max = mem_ctx_cond, mem_ctx_max
        self._xcond = None
        # dec_full: the mask decoder of a window smaller than the grid runs its two-way transformer on the full grid,
        # with the window's memory-attention output pasted on the output of the shared background pass (bg_ctx);
        # only the mask upscaling runs on the window. SAM 3's decoder tokens attend to the whole image (about half of
        # the first token-to-image attention lies outside a 19 x 19 neighbourhood of a small object), so a windowed
        # decoder flips the multimask choice and lowers the object score (runs/sam3win_test/fix, diag1/diag2)
        # bg_ptr: the shared background pass also reads the object pointers (mean over objects of every pointer frame)
        self.dec_full, self.bg_ptr = dec_full, bg_ptr
        # cond_tol: relative tolerance of the prompt-frame non-overlap test on window crops (see _mask_chain3); 0 =
        # configS3I behaviour, where float rounding drops part of every object's own mask from its prompt-frame memory
        self.cond_tol = cond_tol
        assert not (dec_full or bg_ptr) or (kw.get("bg_ctx") == -1 and kw.get("ctx_exact")), \
            "dec_full / bg_ptr need the shared background pass (bg_ctx=-1, ctx_exact=True)"
        self._ptrs, self._ptr_cur, self._fidx, self._T = {}, None, 0, 1
        super().__init__(model, classes=classes, lost_size=lost_size, cost_ms=cost_ms, **kw)
        # compile_mem_attn (graphs="manual" or compile=True): the memory attention is torch.compiled inside the graph
        # (RoPE then in real fp32 arithmetic: agreement with the official tracker drops from bit-exact to bf16 noise,
        # no consistent speed gain on an RTX 4090, so off by default)
        self._mem_attn_fn = torch.compile(core._mem_attn, dynamic=True) \
            if compile_mem_attn and (self.graphs or kw.get("compile")) else core._mem_attn
        if self.graphs == "manual":
            self._track_core = core._GraphFn(_track_core3, dynamic=None)
            self._enc_core = core._GraphFn(_enc_core3)
        elif kw.get("compile"):
            self._track_core, self._enc_core = _track_core3, torch.compile(_enc_core3, dynamic=True)
        else:
            self._track_core, self._enc_core = _track_core3, _enc_core3
        # the SAM 3 ViT backbone is compute bound; CUDA graphs only on request
        self._backbone = core._GraphFn(model.forward_image, dynamic=None) if graph_backbone else model.forward_image

    def _setup_model(self, global_ctx):
        m, dev = self.m, next(self.m.parameters()).device
        self._setup_blocks(global_ctx, dev)
        assert m.image_size == G * PX and m.backbone_stride == PX
        enc = m.transformer.encoder
        sa = enc.layers[0].self_attn
        assert sa.num_heads == 1 and enc.layers[0].cross_attn_image.num_heads == 1
        assert enc.pos_enc_at_input and enc.layers[0].pre_norm and not enc.layers[0].cross_attention_first
        assert not m.use_memory_selection and m.memory_temporal_stride_for_eval == 1
        assert m.multimask_output_in_sam and m.multimask_output_for_tracking and m.multimask_min_pt_num == 0
        assert not m.non_overlap_masks_for_mem_enc and getattr(m, "cond_frame_spatial_embedding", None) is None
        assert getattr(m, "cond_frame_obj_ptr_embedding", None) is None
        from sam3.sam.rope import compute_axial_cis
        f = compute_axial_cis(dim=sa.internal_dim, end_x=G, end_y=G, device=dev)  # [5184, 128] complex64
        self.rcos, self.rsin = f.real.contiguous(), f.imag.contiguous()  # float32, kept in float32
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pe = m.maskmem_backbone.position_encoding(torch.zeros(1, m.mem_dim, G, G, device=dev,
                                                                  dtype=torch.bfloat16))
        # SimpleMaskEncoder casts its pos enc to the (bf16) output dtype
        self.mem_pe = pe.to(torch.bfloat16).flatten(2)[0].T.contiguous()  # [5184, 64]
        if global_ctx:
            self._mpe_ii = core._integral(self.mem_pe.float())
        p = m.sam_prompt_encoder
        self.dense_pe = p.get_dense_pe().flatten(2)[0].T.contiguous()  # [5184, 256]
        self.pe_full = self.dense_pe.T.reshape(1, -1, G, G).contiguous()  # [1, 256, 72, 72] (dec_full)
        sp, _ = p(points=(torch.zeros(1, 1, 2, device=dev), -torch.ones(1, 1, dtype=torch.int32, device=dev)),
                  boxes=None, masks=None)
        self.sparse = sp  # [1, 2, 256] "no prompt" tokens of tracking frames
        self.no_mask = p.no_mask_embed.weight.reshape(-1)
        self.stats = dict(tokens=[], sizes=[])
        self._ev, self._pred = None, None
        self._local, self._canvas, self._tpos_key = {}, None, None

    def _setup_blocks(self, P, dev):
        """global_ctx = P: P x P memory blocks (origins, RoPE phases at the block centres, integral of the memory PE)."""
        if not P:
            return
        assert G % P == 0
        nb = G // P
        by, bx = torch.meshgrid(torch.arange(nb, device=dev) * P, torch.arange(nb, device=dev) * P, indexing="ij")
        self.blk = (by.flatten(), bx.flatten())
        d = self.m.transformer.encoder.layers[0].cross_attn_image.internal_dim
        base = 1.0 / (10000.0 ** (torch.arange(0, d, 4, device=dev)[: d // 4].float() / d))
        fx = torch.outer(bx.flatten().float() + (P - 1) / 2, base)
        fy = torch.outer(by.flatten().float() + (P - 1) / 2, base)
        self.blk_cos = torch.cat([fx.cos(), fy.cos()], -1)
        self.blk_sin = torch.cat([fx.sin(), fy.sin()], -1)
        self._blk_P = P

    # ------------------------------------------------------------------ features
    def _frame_feats(self, img):
        bo = self._backbone(img[None])  # conv_s0 / conv_s1 already applied to the high-res levels
        f0, f1, f2 = bo["backbone_fpn"][-3:]
        pos = bo["vision_pos_enc"][-1]
        assert f2.shape[-1] == G and f1.shape[-1] == 2 * G and f0.shape[-1] == 4 * G
        return dict(hr0=f0[0], hr1=f1[0], pix=f2[0], pos=pos[0], pix_flat=f2[0].flatten(1).T,
                    pos_flat=pos[0].flatten(1).T)

    def _bg_memory(self, ft):
        m = self.m
        mask = torch.full((1, 1, G * MPX, G * MPX), m.sigmoid_bias_for_mem_enc, device=ft["pix"].device)
        x = _mem_enc3(m.maskmem_backbone, ft["pix"][None], mask)
        return x.flatten(2)[0].T.to(torch.bfloat16).contiguous()  # [5184, 64]

    @staticmethod
    def _crop(fmap, y0, x0, s, scale):
        """fmap [C, H, W] -> [B, C, s*scale, s*scale] crops at token offsets (y0, x0). A full-grid "crop" is an
        expanded view, i.e. the same tensor layout as the official batched path (bf16 GEMMs are layout-sensitive)."""
        if s * scale == fmap.shape[-1]:
            return fmap[None].expand(len(y0), -1, -1, -1)
        idx = _grid(y0, x0, s, scale, G)
        C = fmap.shape[0]
        return fmap.flatten(1)[:, idx].permute(1, 0, 2).reshape(len(y0), C, s * scale, s * scale)

    # ------------------------------------------------------------------ memory
    def _gather_mem(self, entry, obj, pos):
        """Memory tokens of objects `obj` at flat positions pos [B, L] from one frame entry -> [B, L, 64] bf16."""
        y, x = pos // G, pos % G
        meta = entry["meta"][obj]  # [B, 5] = y0, x0, h, w, off
        py, px, ph, pw, off = (meta[:, k:k + 1] for k in range(5))
        ly, lx = y - py, x - px
        inside = (ly >= 0) & (ly < ph) & (lx >= 0) & (lx < pw)
        out = entry["mbg"][pos]
        if entry["pool"].shape[0]:
            pidx = (off + ly * pw + lx).clamp(0, entry["pool"].shape[0] - 1)
            out = torch.where(inside[..., None], entry["pool"][pidx], out)
        absent = entry["absent"][obj]
        # official: bf16 maskmem += (1 - appear) * no_obj_embed_spatial (computed in fp32, stored bf16)
        return (out.float() + absent[:, None, None] * self.m.no_obj_embed_spatial.float()).to(torch.bfloat16)

    def _encode_patches(self, ft, y0, x0, S, lr_R, ry0, rx0, Rs):
        """Memory patches for windows (y0, x0, S) of a batch, encoded on regions (ry0, rx0, Rs) with low-res logits
        lr_R [B, 1, 4Rs, 4Rs]. On the prompt frame (self._canvas set) with SAM 3's global non-overlap + binarized
        masks. Returns [B, S*S, 64] (window part only)."""
        m, me = self.m, self.m.maskmem_backbone
        pix = self._crop(ft["pix"], ry0, rx0, Rs, 1)
        sc, bi = m.sigmoid_scale_for_mem_enc, m.sigmoid_bias_for_mem_enc
        if self._canvas is not None:
            cmax = self._canvas.view(-1)[_grid(ry0, rx0, Rs, PX, G)].view(len(ry0), 1, PX * Rs, PX * Rs)
            # full-grid regions upsample exactly as the canvas: exact comparison (bit-identical to SAM 3)
            x = _mem_enc3(me, pix, _mask_chain3(lr_R, sc, bi, cmax, self.cond_tol if Rs < G else 0.0))
        elif self.graphs:
            x = self._enc_core(me, pix, lr_R, sc, bi).clone()
        else:
            x = self._enc_core(me, pix, lr_R, sc, bi)
        idx = _grid(y0 - ry0, x0 - rx0, S, 1, Rs)  # window inside region
        return torch.gather(x.flatten(2), 2, idx[:, None].expand(-1, x.shape[1], -1)).transpose(1, 2)

    def _encode_frame_memory(self, ft, groups, N, cond=False):
        e = super()._encode_frame_memory(ft, groups, N, cond=cond)
        cond = cond or self._canvas is not None
        if self.bg_ptr:  # pointers of this frame (all objects are tracked every frame; retries override)
            self._ptrs[self._fidx] = self._ptr_cur
            if self._fidx - self.m.max_obj_ptrs_in_encoder >= 1:  # older pointers are never read again
                self._ptrs.pop(self._fidx - self.m.max_obj_ptrs_in_encoder, None)
            self._ptr_cur = self._ptr_cur.clone()
        self._fidx += 1
        self._canvas = None  # the prompt-frame canvas is used once
        if cond and self.mem_ctx_cond:
            self._xcond = self._cond_ctx(e)
        return e

    def _cond_ctx(self, e):
        """Shared prompt-frame memory keys / values of every cross-attention layer at all positions (rotated), for
        objects present (variant 0) and absent (variant 1, only if any) on the prompt frame."""
        m = self.m
        absent = e["absent"] > 0
        xs = [e["mbg"].float()]
        if bool(absent.any()):
            xs.append(xs[0] + m.no_obj_embed_spatial.float())
        xs = torch.stack([x.to(torch.bfloat16).float() for x in xs])  # [V, GG, 64] as read by _gather_mem
        kin = xs + (self.mem_pe.float() + m.maskmem_tpos_enc[m.num_maskmem - 1].reshape(1, -1).float())[None]
        cs = (self.rcos[None].expand(len(xs), -1, -1), self.rsin[None].expand(len(xs), -1, -1))
        layers = m.transformer.encoder.layers
        kc = torch.stack([_rot32(ly.cross_attn_image.k_proj(kin), cs) for ly in layers]).to(torch.bfloat16)
        vc = torch.stack([ly.cross_attn_image.v_proj(xs) for ly in layers]).to(torch.bfloat16)
        vi = absent.long() if len(xs) > 1 else torch.zeros_like(absent, dtype=torch.long)
        return kc, vc, vi

    def _bg_states(self, ft, hist):
        """SAM 3 shared caches: fp32 RoPE, transformer.encoder, optional mean pointers in the background pass.
        Memory-cross caches use only real spatial history, before pointers; decoder caches record all three
        token-to-image call sites after final memory normalization and addition of no_mask."""
        m = self.m
        enc = m.transformer.encoder
        mem = torch.cat([e["mbg"][None].float() for e, _ in hist], 1)
        mpos = torch.cat([(self.mem_pe + m.maskmem_tpos_enc[ti].reshape(1, -1))[None] for _, ti in hist], 1)
        n_sp = mem.shape[1]
        cs = (self.rcos[None], self.rsin[None])
        cache = {}
        if self.mem_xctx:
            # Same semantics as the core: outside memory has no per-object no_obj_embed_spatial shift.
            nx = min(self.mem_xctx_frames or len(hist), len(hist)) * G * G
            cache["mk"] = torch.stack([_rot32(ly.cross_attn_image.k_proj((mem + mpos)[:, :nx]), cs)
                                       for ly in enc.layers])
            cache["mv"] = torch.stack([ly.cross_attn_image.v_proj(mem[:, :nx]) for ly in enc.layers])
        if not (self.bg_ctx or self.dec_ctx or self.dec_full):
            return cache
        if self.sat_tokens:
            # first-layer cross-attention queries of the shared pass (background memory only) and the log-sum-exp of
            # their logits over the background memory (_sat_select)
            ly = enc.layers[0]
            x = ft["pix_flat"][None] + 0.1 * ft["pos_flat"][None]
            t2 = ly.norm1(x)
            x = x + core._attn(ly.self_attn, t2, t2, t2, cs, t2.shape[1])
            a = ly.cross_attn_image
            q = _rot32(a.q_proj(ly.norm2(x)), cs)
            ks = _rot32(a.k_proj((mem + mpos).to(q.dtype)), cs)
            cache["sq"], cache["sl"] = q[0].float(), core._fa(q, ks, ks)[1][0].float()
        if self.bg_ptr and self._fidx >= 1:  # mean object pointer of every pointer frame (as read at frame t)
            t, k = self._fidx, m.hidden_dim // m.mem_dim
            n_ptr = min(self._T, m.max_obj_ptrs_in_encoder)
            ph = [(t, self._ptrs[0])] + [(d, self._ptrs[t - d]) for d in range(1, n_ptr) if t - d >= 1]
            tpos, ps = zip(*ph)
            pm = torch.stack([p.float().mean(0) for p in ps])  # [nP, C]
            op = self._tpos(tpos, self._T)
            mem = torch.cat([mem, pm.reshape(1, len(tpos) * k, m.mem_dim)], 1)
            mpos = torch.cat([mpos.float(), op.repeat_interleave(k, 0)[None].float()], 1)
        rec = []
        out = core._mem_attn(enc, ft["pix_flat"][None], ft["pos_flat"][None], mem, mpos, cs[0], cs[1], n_sp,
                             record=rec)
        if self.bg_ctx:
            cache["k"] = torch.stack([_rot32(ly.self_attn.k_proj(r), cs) for ly, r in zip(enc.layers, rec)])
            cache["v"] = torch.stack([ly.self_attn.v_proj(r) for ly, r in zip(enc.layers, rec)])
        cache["fill"] = out[0].T.contiguous()  # [C, G*G] final normalized memory output (dec_full)
        if self.dec_ctx:
            d = m.sam_mask_decoder
            tok = torch.cat([d.obj_score_token.weight, d.iou_token.weight, d.mask_tokens.weight], 0)[None]
            tok = torch.cat([tok, self.sparse], 1)
            src = out.transpose(1, 2).reshape(1, -1, G, G) + self.no_mask.reshape(1, -1, 1, 1)
            dr = []
            core._dec_transformer(d.transformer, src, self.pe_full, tok, record=dr)
            cache["dk"], cache["dv"] = (torch.stack([r[i] for r in dr]) for i in (0, 1))
        return cache

    def _sat_select(self, bgs, obj, pos, ptr_hist, num_frames, K):
        """core._sat_select with SAM 3's pointer temporal encodings and memory attention."""
        m = self.m
        a = m.transformer.encoder.layers[0].cross_attn_image
        tpos, ptrs = zip(*ptr_hist)
        k = m.hidden_dim // m.mem_dim
        kp = torch.stack([p[obj] for p in ptrs], 1).float().reshape(len(obj), len(tpos) * k, m.mem_dim)
        kp = kp + self._tpos(tpos, num_frames).repeat_interleave(k, 0)[None].float()
        q = bgs["sq"]
        kp = a.k_proj(kp.to(a.k_proj.weight.dtype)).float()
        w = ((kp @ q.T) * q.shape[-1] ** -0.5).logsumexp(1) - bgs["sl"][None]
        if self.sat_mode == "random":  # satellite control (core.WindowSAM2 sat_mode)
            w = core._hash_uniform(kp, w.shape[1])
        w.scatter_(1, pos, float("-inf"))
        return w.topk(K, 1).indices

    def _tpos(self, tpos, num_frames):
        """Object-pointer temporal encodings (official _get_tpos_enc), cached for the current frame."""
        key = (tuple(tpos), num_frames)
        if self._tpos_key != key:
            m = self.m
            self._tpos_val = m._get_tpos_enc(list(tpos), device=self.rcos.device,
                                             max_abs_pos=min(num_frames, m.max_obj_ptrs_in_encoder))
            self._tpos_key = key
        return self._tpos_val

    # ------------------------------------------------------------------ one batch of same-size windows
    def _batches(self, S_all):
        """WindowSAM2._batches; with graphs, only batches below direct_tokens are padded to power-of-two buckets."""
        by = {}
        for i, S in enumerate(S_all.tolist()):
            by.setdefault(S, []).append(i)
        for S in sorted(by):
            if self.sat_tokens and 0 < S < G and self.graphs:  # batch sizes aligned with the attention kernels
                s = 0
                for b in self._sat_split(len(by[S]), S):
                    lst = by[S][s:s + b]
                    lst, s = lst + [lst[-1]] * (b - len(lst)), s + b
                    yield S, torch.tensor(lst, device=S_all.device), lst
                continue
            cb = max(1, self.tok_chunk // (S * S))
            for s in range(0, len(by[S]), cb):
                lst = by[S][s:s + cb]
                if self.graphs and len(lst) * S * S < self.direct_tokens:
                    b = 1 << (len(lst) - 1).bit_length()
                    lst = lst + [lst[-1]] * (min(b, max(cb, len(lst))) - len(lst))
                yield S, torch.tensor(lst, device=S_all.device), lst

    def _step_batch_core(self, ft, t, obj, y0, x0, S, hist, ptr_hist, num_frames, vmask=None, bgs=None):
        assert vmask is None
        if S < G and (self.dec_ctx or self.mem_xctx):
            if self._pooled(S):
                raise ValueError("dec_ctx / mem_xctx require dense window tokens (disable pool_tokens)")
            if self.dec_ctx and self.dec_full:
                raise ValueError("dec_ctx and dec_full are alternative decoder paths; enable only one")
            if self.mem_xctx and (self.mem_ctx_cond or self.global_ctx):
                raise ValueError("mem_xctx replaces mem_ctx_cond / global_ctx; enable only one")
            if bgs is None:
                raise ValueError("dec_ctx / mem_xctx require this frame's _bg_states cache")
        m = self.m
        B = len(obj)
        n_pad_m, n_pad_p = self._pad if self.graphs else (0, 0)
        direct = not self.graphs or B * S * S >= self.direct_tokens
        if direct and (n_pad_m or n_pad_p):  # drop the padded memory frames / pointers
            hist, ptr_hist, n_pad_m, n_pad_p = hist[n_pad_m:], ptr_hist[n_pad_p:], 0, 0
        pos = _grid(y0, x0, S)  # [B, L]
        L = S * S
        sat = None
        if self.sat_tokens and S < G and bgs is not None and "sq" in bgs and ptr_hist:
            assert not (self.global_ctx or self.mem_xctx or self._pooled(S))
            sat = self._sat_select(bgs, obj, pos, ptr_hist[n_pad_p:], num_frames, self._nsat(S))
            if getattr(self, "sat_trace", None) is not None:  # figures: satellite positions (flat grid index) per object
                self.sat_trace.append(dict(t=int(t), S=int(S), obj=obj.tolist(), sat=sat.tolist()))
            pos = torch.cat([pos, sat], 1)  # satellites follow the window tokens in every per-token tensor below
        Lq = pos.shape[1]
        fq = (self.rcos[pos], self.rsin[pos])  # float32
        # current features / sine PE, sequence-first then batch-first views (official tensor layouts)
        if sat is None:
            curr = self._crop(ft["pix"], y0, x0, S, 1).flatten(2).permute(2, 0, 1).transpose(0, 1)
            curr_pos = self._crop(ft["pos"], y0, x0, S, 1).flatten(2).permute(2, 0, 1).transpose(0, 1)
        else:
            curr, curr_pos = ft["pix_flat"][pos], ft["pos_flat"][pos]
        # spatial memories: cond frame + previous num_maskmem-1 frames (oldest first), read at the window positions
        mem, mpos = [], []
        for entry, tidx in hist:
            mem.append(self._gather_mem(entry, obj, pos))
            mpos.append(self.mem_pe[pos] + m.maskmem_tpos_enc[tidx].reshape(1, 1, -1))
        fk, anc, apos, a_in = (None, None), None, None, None
        if self.anchor and S < G:
            # prompt-frame memory in a window around the object's prompt-frame position; tokens inside the current
            # read window are masked (they are already read from the cond-frame entry above)
            ay0 = (self._anc[0][obj] - S / 2).round().long().clamp(0, G - S)
            ax0 = (self._anc[1][obj] - S / 2).round().long().clamp(0, G - S)
            apos = _grid(ay0, ax0, S)
            mem.append(self._gather_mem(self._cond, obj, apos))
            mpos.append(self.mem_pe[apos] + m.maskmem_tpos_enc[m.num_maskmem - 1].reshape(1, 1, -1))
            M = len(hist)
            fk = tuple(torch.cat([f.repeat(1, M, 1), a_], 1) for f, a_ in zip(fq, (self.rcos[apos], self.rsin[apos])))
            ar = torch.arange(S, device=pos.device)
            yy = (ay0[:, None] + ar[None]) - y0[:, None]
            xx = (ax0[:, None] + ar[None]) - x0[:, None]
            iny, inx = (yy >= 0) & (yy < S), (xx >= 0) & (xx < S)
            a_in = (iny[:, :, None] & inx[:, None, :]).reshape(B, L)
            if sat is not None:  # prompt-frame keys at satellite positions are read with the memory frames already
                a_in = a_in | (apos[:, :, None] == sat[:, None, :]).any(-1)
            anc = (torch.where(a_in, float("-inf"), 0.0), M * Lq)
        blk = None
        if self.global_ctx and S < G:
            # memory outside the window: per memory frame, P x P block means of the frame's shared background memory
            # (window part subtracted exactly through integral images, + no_obj_embed_spatial if absent), RoPE at the
            # block centres, key bias log(#outside tokens of the block) so that a block weighs as its tokens would
            P = self.global_ctx
            by, bx = self.blk
            iy0 = torch.maximum(by[None], y0[:, None])
            iy1 = torch.maximum(torch.minimum(by[None] + P, (y0 + S)[:, None]), iy0)
            ix0 = torch.maximum(bx[None], x0[:, None])
            ix1 = torch.maximum(torch.minimum(bx[None] + P, (x0 + S)[:, None]), ix0)
            n_out = (P * P - (iy1 - iy0) * (ix1 - ix0)).float()  # [B, nb]
            Y0, X0 = by[None].expand_as(iy0), bx[None].expand_as(ix0)
            def out_mean(ii):
                tot = core._rect_sum(ii, Y0, X0, Y0 + P, X0 + P) - core._rect_sum(ii, iy0, ix0, iy1, ix1)
                return tot / n_out.clamp(min=1)[..., None]
            gpos = out_mean(self._mpe_ii)
            nb, M = by.shape[0], len(hist)
            for entry, tidx in hist:
                ab = entry["absent"][obj][:, None, None]
                mem.append(out_mean(entry["mbg_ii"]) + ab * self.m.no_obj_embed_spatial.float())
                mpos.append(gpos + m.maskmem_tpos_enc[tidx].reshape(1, 1, -1).float())
            fkk = fq if fk[0] is None else fk
            fk = tuple(torch.cat([f.repeat(1, M, 1) if fk[0] is None else f, bf[None].expand(B, -1, -1).repeat(1, M, 1)], 1)
                       for f, bf in zip(fkk, (self.blk_cos, self.blk_sin)))
            blk_off = sum(x.shape[1] for x in mem) - M * nb
            blk = (blk_off, torch.where(n_out > 0, n_out.log(), float("-inf")).repeat(1, M), nb)
        n_sp = sum(x.shape[1] for x in mem)
        # object pointers, each 256-d pointer split into 4 x 64 tokens
        k = m.hidden_dim // m.mem_dim
        if ptr_hist:
            tpos, ptrs = zip(*ptr_hist)
            P = torch.stack([p[obj] for p in ptrs], 1)  # [B, nP, C]
            op = self._tpos(tpos, num_frames)
            mem.append(P.reshape(B, len(tpos) * k, m.mem_dim))
            mpos.append(op.repeat_interleave(k, 0)[None].expand(B, -1, -1))
        # official: seq-first cat of bf16 maskmem + fp32 ptrs -> fp32, then batch-first view
        memory = torch.cat([x.float().transpose(0, 1) for x in mem], 0).transpose(0, 1)
        memory_pos = torch.cat([x.float().transpose(0, 1) for x in mpos], 0).transpose(0, 1)
        kb = None
        if n_pad_m or n_pad_p or anc is not None or blk is not None:
            kb = memory.new_zeros(B, memory.shape[1])
            if blk is not None:
                kb[:, blk[0]:blk[0] + blk[1].shape[1]] = blk[1]
                if n_pad_m:
                    kb[:, blk[0]:blk[0] + n_pad_m * blk[2]] = float("-inf")
            if n_pad_m:  # padded memory frames are the first n_pad_m frames
                kb[:, :n_pad_m * Lq] = float("-inf")
            if n_pad_p:  # padded pointers are the first n_pad_p pointers
                kb[:, n_sp:n_sp + n_pad_p * k] = float("-inf")
            if anc is not None:
                kb[:, anc[1]:anc[1] + L] = anc[0]
        ek = ev = eki = evi = None
        if self.bg_ctx and bgs is not None and S < G:
            ek, ev = bgs["k"], bgs["v"]
            eki, evi = ek[:, 0][:, pos], ev[:, 0][:, pos]
        x = [None] * 8
        if self.mem_ctx_cond and S < G and S <= self.mem_ctx_max:
            kc, vc, vi = self._xcond
            xvi = vi[obj]
            x = [kc, vc, xvi, kc[:, xvi[:, None], pos], vc[:, xvi[:, None], pos], None, None, None]
            if apos is not None:
                x[5:] = [kc[:, xvi[:, None], apos], vc[:, xvi[:, None], apos], ~a_in]
        dpe = self.dense_pe[pos]
        pe = dpe[:, :L].transpose(1, 2).reshape(B, -1, S, S)
        xpe = None if sat is None or self.dec_full else dpe[:, L:]
        dfull = [None] * 3
        if self.dec_full and bgs is not None and S < G:
            dfull = [bgs["fill"], self.pe_full, pos]
        mxc, dc = (None,) * 5, (None,) * 4
        if self.mem_xctx and S < G:
            mxc = self._mem_xctx_keys(bgs, pos, apos, None if anc is None else anc[0])
        if self.dec_ctx and S < G:
            dk, dv = bgs["dk"], bgs["dv"]
            dc = (dk, dv, dk[:, 0][:, pos], dv[:, 0][:, pos])
        out = (_track_core3 if direct else self._track_core)(m, curr, curr_pos, memory, memory_pos, fq[0], fq[1], n_sp, S, pe,
                               self._crop(ft["hr1"], y0, x0, S, 2), self._crop(ft["hr0"], y0, x0, S, 4),
                               self.sparse, self.no_mask, kb, fk[0], fk[1], ek, ev, eki, evi, self._mem_attn_fn, *x,
                               *dfull, *mxc, *dc, xpe)
        out = out if direct else tuple(o.clone() for o in out)
        if self.bg_ptr:
            self._ptr_cur[obj] = out[1].to(self._ptr_cur.dtype)
        return out

    def track(self, images, video_hw, points=None, masks=None, out_idx=None):
        self._ptrs, self._ptr_cur, self._fidx, self._T = {}, None, 0, len(images)
        yield from super().track(images, video_hw, points=points, masks=masks, out_idx=out_idx)

    # ------------------------------------------------------------------ frame 0 (prompts, full frame = SAM 3)
    def _init_frame(self, ft, video_hw, points=None, masks=None, chunk=None):
        m = self.m
        chunk = chunk or self.init_chunk
        H, W = video_hw
        N = len(points) if points is not None else len(masks)
        dev = ft["pix"].device
        lrs, ptrs, scores = [], [], []
        if masks is not None:
            # add_new_mask: later objects' input masks override earlier ones on the output logits. later[s] = union
            # of the masks of objects >= s + chunk (masks may be a lazy sequence that only supports slicing)
            later, acc = {}, None
            for s in reversed(range(0, N, chunk)):
                later[s] = acc
                mk = torch.as_tensor(masks[s:min(N, s + chunk)], device=dev).bool().any(0)
                acc = mk if acc is None else acc | mk
            del acc
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            b = e - s
            pix = ft["pix"][None].expand(b, -1, -1, -1)
            hrf = [ft["hr0"][None].expand(b, -1, -1, -1), ft["hr1"][None].expand(b, -1, -1, -1)]
            if points is not None:
                pc = torch.stack([torch.as_tensor(p, dtype=torch.float32) for p in points[s:e]]).to(dev)
                pc = pc / torch.tensor([W, H], device=dev) * m.image_size
                pl = torch.ones(pc.shape[:2], dtype=torch.int32, device=dev)
                pin = dict(point_coords=pc, point_labels=pl)
                pixm = (ft["pix_flat"] + m.no_mem_embed.reshape(1, -1)).T.reshape(1, -1, G, G).expand(b, -1, -1, -1)
                out = m._forward_sam_heads(backbone_features=pixm, point_inputs=pin, high_res_features=hrf,
                                           multimask_output=m._use_multimask(True, pin))
                _, _, _, lr, _, ptr, sc = out
            else:
                mk = torch.as_tensor(masks[s:e], device=dev).bool()
                owned = mk.clone()
                for i in range(b - 1, -1, -1):  # within the chunk, later objects override earlier ones
                    if later[s] is not None:
                        owned[i] &= ~later[s]
                    if i + 1 < b:
                        owned[i] &= ~mk[i + 1:].any(0)
                mk_in = F.interpolate(mk.float()[:, None], size=(m.input_mask_size, m.input_mask_size),
                                      mode="bilinear", align_corners=False, antialias=True)
                _, _, _, _, _, ptr, sc = m._use_mask_as_output(pix, hrf, mk_in)
                vr = torch.where(owned[:, None], -NO_OBJ, NO_OBJ).float()
                lr = F.interpolate(vr, size=(4 * G, 4 * G), mode="bilinear", align_corners=False, antialias=True)
                del mk, owned, mk_in, vr
            lrs.append(lr.float())
            ptrs.append(ptr.float())
            scores.append(sc.float())
        lr0 = torch.cat(lrs)
        self._canvas = self._cond_canvas(lr0)  # consumed by the prompt-frame _encode_frame_memory
        ptrs = torch.cat(ptrs)
        self._ptr_cur = ptrs.clone()
        return lr0, ptrs, torch.cat(scores)

    @staticmethod
    def _cond_canvas(lr0, chunk=16):
        """Per-pixel max over all objects of the 1008-res prompt-frame logits (SAM 3 preflight non-overlap)."""
        canvas = torch.full((G * PX, G * PX), -1e9, device=lr0.device)
        for s in range(0, len(lr0), chunk):
            hr = F.interpolate(lr0[s:s + chunk].float(), size=(G * PX, G * PX), mode="bilinear", align_corners=False)
            canvas = torch.maximum(canvas, hr.amax((0, 1)))
        return canvas
