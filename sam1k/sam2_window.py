"""Windowed per-object SAM 2.1 tracker ("SAM1K-2.1"): every object is tracked by the unmodified SAM 2.1 weights,
but each object's memory attention + mask decoder run only on an S x S token window around it (S from a few size
classes), instead of the full 64 x 64 grid. Training-free; with classes=(64,) it reduces to official SAM 2.1.

Memory factorization. SAM 2's memory encoder sees (frame feature, object mask). Away from the object the mask is
background, so the memory there is object-independent. Per frame we therefore encode ONE shared background memory
M_bg (mask = background everywhere) and, per object, only a patch around its window. Object o's memory at token p is
    patch_o(p) if p is inside o's stored patch else M_bg(p)   (+ no_obj_embed_spatial if o was absent).
Memory tokens are read at the *current* query window positions, with the same absolute positional encodings (sine
PE + RoPE at absolute 64x64 positions) as in the full-frame model, so windows may move / resize freely every frame.

Usage (inside torch.inference_mode + bf16 autocast):
    trk = WindowSAM2(model)
    for t, ids, logits in trk.track(images, video_hw, points={oid: [[x, y], ...]}): ...
logits: [n_out, 1, 256, 256] low-res mask logits (full-frame canvas) for `out_ids`.
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import record_function

NO_OBJ = -1024.0


STAGE_SYNC = {"on": False, "excl": {}, "stack": []}  # profiling/stage_profile.py: exclusive synchronized stage times
# r8 peak-memory attribution (time_fair.py --mem_stages): per stage, the largest transient allocation above the memory
# allocated at its entry, and for the global peak the stage that reached it and the memory allocated at its entry
MEM_STAGE = {"on": False, "stack": [], "transient": {}, "peak": 0, "peak_stage": None, "peak_base": 0}


def _mem_scope(name, f, a, k):
    M, cu = MEM_STAGE, torch.cuda
    st = M["stack"]
    if st:  # fold the parent's running peak before resetting the counter for this stage
        st[-1][1] = max(st[-1][1], cu.max_memory_allocated())
    base = cu.memory_allocated()
    cu.reset_peak_memory_stats()
    st.append([base, base])
    try:
        return f(*a, **k)
    finally:
        b0, pk = st.pop()
        pk = max(pk, cu.max_memory_allocated())
        M["transient"][name] = max(M["transient"].get(name, 0), pk - b0)
        if pk > M["peak"]:
            M["peak"], M["peak_stage"], M["peak_base"] = pk, name, b0
        if st:
            st[-1][1] = max(st[-1][1], pk)
        cu.reset_peak_memory_stats()


def _scope(name):
    def deco(f):
        def g(*a, **k):
            if MEM_STAGE["on"]:
                return _mem_scope(name, f, a, k)
            if not STAGE_SYNC["on"]:
                with record_function(name):
                    return f(*a, **k)
            # synchronized wall time of this range minus that of the ranges nested in it (additive breakdown)
            st = STAGE_SYNC["stack"]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            st.append(0.0)
            try:
                return f(*a, **k)
            finally:
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                child = st.pop()
                STAGE_SYNC["excl"][name] = STAGE_SYNC["excl"].get(name, 0.0) + dt - child
                if st:
                    st[-1] += dt
        return g
    return deco
G = 64  # token grid (1024 / 16)
# diagnostic (SAM1K_DBG_MM=1, eager runs only): _decode appends (predicted IoUs [B, 3], positive part of the three
# mask candidates [B, 3, 4S, 4S]) of every call, which the one-step comparison reads
_DBG = [] if os.environ.get("SAM1K_DBG_MM") else None
_ORACLE = os.environ.get("SAM1K_ORACLE")  # "1": which shared quantity matters; "2": satellite tokens (see _oracle_cmp)


def _rot(x, cs):
    """RoPE with per-sample frequencies (real arithmetic in x's dtype). x: [B, M*L, D]; cs = (cos, sin) [B, L, D/2],
    shared by the M consecutive groups of L tokens (= memory frames read at the query positions)."""
    c, s = cs
    B, Lp, D = x.shape
    L = c.shape[1]
    x = x.view(B, Lp // L, L, D // 2, 2)
    a, b = x[..., 0], x[..., 1]
    c, s = c[:, None].to(x.dtype), s[:, None].to(x.dtype)
    return torch.stack((a * c - b * s, a * s + b * c), -1).view(B, Lp, D)


def _attn(a, q, k, v, fq, n_rope_k, kmask=None, fk=None):
    """sam2 RoPEAttention (num_heads=1) with explicit absolute-position frequencies for q and the first n_rope_k keys
    (fk: key frequencies per memory frame if keys are read at other positions than the queries)."""
    fk = fq if fk is None else fk
    q, k, v = a.q_proj(q), a.k_proj(k), a.v_proj(v)
    q = _rot(q, fq)
    if n_rope_k == k.shape[1]:
        k = _rot(k, fk)
    elif n_rope_k:
        k = torch.cat([_rot(k[:, :n_rope_k], fk), k[:, n_rope_k:]], 1)
    am = None if kmask is None else kmask[:, None, None, :]
    if am is not None and am.dtype != torch.bool:
        am = am.to(q.dtype)
    o = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], attn_mask=am)[:, 0]
    return a.out_proj(o)


# r12 control (sol r11): with f32_merge the three attentions of every merge (Eq. 3) run in fp32 instead of bf16 flash
# attention, so the subtraction of nearly equal shared terms no longer amplifies the bf16 rounding of their outputs.
F32_MERGE = {"on": False}


def _attn_lse_f32(q, k, v, kmask=None, budget=1 << 30):
    """fp32 attention and log-sum-exp, [B, H, L, D], in chunks of queries so that the scores stay below budget bytes."""
    B, H, L, D = q.shape
    step = max(1, budget // (4 * max(B, k.shape[0]) * H * k.shape[-2]))
    outs, lses = [], []
    with torch.autocast(device_type=q.device.type, enabled=False):
        kf, vf = k.float(), v.float()
        for s in range(0, L, step):
            z = (q[:, :, s:s + step].float() @ kf.transpose(-2, -1)) * (D ** -0.5)
            if kmask is not None:
                mask = kmask[:, None, None, :]
                z = z.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else z + mask.float()
            lse = z.logsumexp(-1)
            outs.append((z - torch.where(torch.isfinite(lse), lse, 0.0)[..., None]).exp() @ vf)
            lses.append(lse)
    return torch.cat(outs, 2), torch.cat(lses, 2)


def _fa_m(q, k, v):
    """Attention of a merge term: bf16 flash attention (_fa), or fp32 with f32_merge; [B, L, D] -> out, lse [B, L]."""
    if not F32_MERGE["on"]:
        return _fa(q, k, v)
    o, lse = _attn_lse_f32(q[:, None], k[:, None], v[:, None])
    return o[:, 0], lse[:, 0]


def _fa(q, k, v):
    """Flash attention [B, L, D] (one head) that also returns the log-sum-exp of the logits [B, L] (fp32)."""
    if q.dtype == torch.float32:
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    o, lse = torch.ops.aten._scaled_dot_product_flash_attention(q[:, None], k[:, None], v[:, None], 0.0, False, False)[:2]
    return o[:, 0], lse[:, 0]


def _attn_exact_ctx(a, t2, fq, kb, vb, kin, vin, own_logw=0.0):
    """Self-attention of window tokens over the window plus every token outside it, where the outside tokens are the
    shared background-context states. kb, vb [1, G*G, D]: projected (rotated) keys / values of the shared states at
    all positions; kin, vin [B, L, D]: the same at the window positions. The outside part is computed with one shared
    call for all windows (no per-object key copies) minus the window part, merged through log-sum-exp."""
    q = _rot(a.q_proj(t2), fq)
    k = _rot(a.k_proj(t2), fq)
    v = a.v_proj(t2)
    B, L, D = q.shape
    o1, l1 = _fa_m(q, k, v)  # own window tokens
    if own_logw:  # pooled windows: each own token stands for P x P tokens
        l1 = l1 + own_logw
    o2, l2 = _fa_m(q, kin, vin)  # shared states inside the window (to be removed)
    o3, l3 = _fa_m(q.reshape(1, B * L, D), kb, vb)  # shared states everywhere
    o3, l3 = o3.view(B, L, D), l3.view(B, L)
    mx = torch.maximum(l1, l3)
    w1, w2, w3 = (l1 - mx).exp(), (l2 - mx).exp(), (l3 - mx).exp()
    z_out = (w3 - w2).clamp(min=0)
    num = w1[..., None] * o1.float() + w3[..., None] * o3.float() - w2[..., None] * o2.float()
    o = num / (w1 + z_out)[..., None]
    if LSE_CHECK is not None and not own_logw:
        _lse_check(q, k, v, kb, vb, kin, vin, o)
    return a.out_proj(o.to(t2.dtype))


# Diagnostic of Eq. 3 on real tensors (r8; env LSE_CHECK=<out.npz>, needs graphs off): for a random sample of the
# queries of some calls, the merged output is compared with fp64 attention over the union of the own tokens and the
# shared states outside the window, and so is direct attention with bf16 inputs and a bf16 output (the floor).
LSE_CHECK = None
if os.environ.get("LSE_CHECK"):
    import atexit
    LSE_CHECK = dict(path=os.environ["LSE_CHECK"], p=float(os.environ.get("LSE_CHECK_P", "0.05")), rows=[],
                     gen=torch.Generator().manual_seed(0))
    atexit.register(lambda: np.savez_compressed(LSE_CHECK["path"], **{k: np.concatenate([r[k] for r in LSE_CHECK["rows"]])
                                                                     for k in (LSE_CHECK["rows"][0] if LSE_CHECK["rows"] else [])}))


@torch.no_grad()
def _lse_check(q, k, v, kb, vb, kin, vin, o):
    C = LSE_CHECK
    if torch.cuda.is_current_stream_capturing() or torch.rand(1, generator=C["gen"]).item() > C["p"]:
        return
    B, L, D = q.shape
    idx = torch.randperm(B * L, generator=C["gen"])[:256].to(q.device)
    b, l = idx // L, idx % L
    qq = q[b, l].double()
    sc = D ** -0.5

    def parts(cast):
        f = (lambda x: x.bfloat16().double()) if cast else (lambda x: x.double())
        s1 = torch.einsum("nd,nld->nl", f(qq), f(k[b])) * sc
        s2 = torch.einsum("nd,nld->nl", f(qq), f(kin[b])) * sc
        s3 = f(qq) @ f(kb[0]).T * sc
        l1, l2, l3 = (x.logsumexp(1) for x in (s1, s2, s3))
        o1 = torch.einsum("nl,nld->nd", (s1 - l1[:, None]).exp(), f(v[b]))
        o2 = torch.einsum("nl,nld->nd", (s2 - l2[:, None]).exp(), f(vin[b]))
        o3 = (s3 - l3[:, None]).exp() @ f(vb[0])
        mx = torch.maximum(l1, l3)
        w1, w2, w3 = (l1 - mx).exp(), (l2 - mx).exp(), (l3 - mx).exp()
        out = (w1[:, None] * o1 + w3[:, None] * o3 - w2[:, None] * o2) / (w1 + w3 - w2)[:, None]
        return out, w1, w2, w3
    ref, w1, w2, w3 = parts(False)  # exact in fp64: the identity of Eq. 3 holds and cancellation is ~1e-16
    flo = parts(True)[0].bfloat16().double()  # direct attention over the union, bf16 inputs and output
    rms = ref.pow(2).mean(1).sqrt().clamp(min=1e-12)
    C["rows"].append(dict(err=((o[b, l].double() - ref).pow(2).mean(1).sqrt() / rms).cpu().numpy(),
                          floor=((flo - ref).pow(2).mean(1).sqrt() / rms).cpu().numpy(),
                          out_share=((w3 - w2) / (w1 + w3 - w2)).cpu().numpy(),
                          inside_of_shared=(w2 / w3).cpu().numpy(), L=np.full(len(idx), L), site=np.zeros(len(idx))))


def _attn_lse(q, k, v, kmask=None):
    """Attention and fp32 log-sum-exp, [B, H, L, D]. Masked parts (including empty anchor subsets) use fp32 math;
    unmasked CUDA half inputs use flash without copying the shared keys for each object."""
    if kmask is None and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        return torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)[:2]
    with torch.autocast(device_type=q.device.type, enabled=False):
        z = (q.float() @ k.float().transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        if kmask is not None:
            mask = kmask[:, None, None, :]
            z = z.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else z + mask.float()
        lse = z.logsumexp(-1)
        p = (z - torch.where(torch.isfinite(lse), lse, 0.0)[..., None]).exp()
        return p @ v.float(), lse


def _attn_merge(q, k, v, kb, vb, kin, vin, kmask=None, imask=None):
    """Own + shared-all - shared-inside, independently per head. Shared keys [1, H, G*G (or M*G*G), D] stay shared;
    only the queries are folded across objects. imask excludes duplicate anchor positions from the subtraction."""
    B, H, L, D = q.shape
    att = _attn_lse_f32 if F32_MERGE["on"] else _attn_lse
    o1, l1 = att(q, k, v, kmask)
    o2, l2 = att(q, kin, vin, imask)
    o3, l3 = att(q.transpose(0, 1).reshape(1, H, B * L, D), kb, vb)
    o3, l3 = o3.reshape(H, B, L, D).transpose(0, 1), l3.reshape(H, B, L).transpose(0, 1)
    mx = torch.maximum(l1, l3)
    w1, w2, w3 = (l1 - mx).exp(), (l2 - mx).exp(), (l3 - mx).exp()
    num = w1[..., None] * o1.float() + w3[..., None] * o3.float() - w2[..., None] * o2.float()
    o = num / (w1 + (w3 - w2).clamp(min=0))[..., None]
    if LSE_CHECK is not None:
        _lse_check_merge(q, k, v, kb, vb, kin, vin, kmask, imask, o)
    return o.to(q.dtype)


def _lse_check_merge(q, k, v, kb, vb, kin, vin, kmask, imask, o):
    """LSE_CHECK of the multi-head merges (memory cross-attention with outside background memory, decoder
    token-to-image attention): as _lse_check, with key masks; site = number of heads (1: memory, 8: decoder)."""
    C = LSE_CHECK
    if torch.cuda.is_current_stream_capturing() or torch.rand(1, generator=C["gen"]).item() > C["p"]:
        return
    B, H, L, D = q.shape
    idx = torch.randperm(B * H * L, generator=C["gen"])[:256].to(q.device)
    b, h, l = idx // (H * L), (idx // L) % H, idx % L
    sc = D ** -0.5

    def parts(cast, rows):
        f = (lambda x: x.bfloat16().double()) if cast else (lambda x: x.double())
        bb, hh, ll = b[rows], h[rows], l[rows]
        qq = f(q[bb, hh, ll])

        def att(kk, vv, m, kb_):
            z = torch.einsum("nd,nld->nl", qq, f(kk[kb_, hh])) * sc
            if m is not None:
                mm = m[bb]
                z = z.masked_fill(~mm, float("-inf")) if mm.dtype == torch.bool else z + mm.double()
            lse = z.logsumexp(1)
            pz = torch.where(torch.isfinite(lse)[:, None], (z - lse[:, None]).exp(), 0.0)
            return torch.einsum("nl,nld->nd", pz, f(vv[kb_, hh])), lse
        o1, l1 = att(k, v, kmask, bb)
        o2, l2 = att(kin, vin, imask, bb)
        o3, l3 = att(kb, vb, None, torch.zeros_like(bb))
        mx = torch.maximum(l1, l3)
        w1, w2, w3 = (l1 - mx).exp(), (l2 - mx).exp(), (l3 - mx).exp()
        out = (w1[:, None] * o1 + w3[:, None] * o3 - w2[:, None] * o2) / (w1 + w3 - w2)[:, None]
        return out, w1, w2, w3
    # rows in chunks of 8: the gathered fp64 keys of a full window with seven memory frames take ~60 MB per row
    ch = [torch.arange(i, min(i + 8, len(idx)), device=q.device) for i in range(0, len(idx), 8)]
    R = [parts(False, r) for r in ch]
    ref, w1, w2, w3 = (torch.cat([x[i] for x in R]) for i in range(4))
    flo = torch.cat([parts(True, r)[0] for r in ch]).bfloat16().double()
    rms = ref.pow(2).mean(1).sqrt().clamp(min=1e-12)
    C["rows"].append(dict(err=((o[b, h, l].double() - ref).pow(2).mean(1).sqrt() / rms).cpu().numpy(),
                          floor=((flo - ref).pow(2).mean(1).sqrt() / rms).cpu().numpy(),
                          out_share=((w3 - w2) / (w1 + w3 - w2)).cpu().numpy(),
                          inside_of_shared=(w2 / w3).cpu().numpy(), L=np.full(len(idx), L), site=np.full(len(idx), H)))


def _attn_cross_ctx(a, q, k, v, fq, n_sp, kb, vb, kin, vin, imask=None, kmask=None, fk=None):
    """Memory RoPE cross-attention with outside background memory; pointers keep their unrotated keys and own bias."""
    q, k, v = _rot(a.q_proj(q), fq), a.k_proj(k), a.v_proj(v)
    if n_sp:
        k = torch.cat([_rot(k[:, :n_sp], fq if fk is None else fk), k[:, n_sp:]], 1)
    o = _attn_merge(q[:, None], k[:, None], v[:, None], kb[:, None], vb[:, None], kin[:, None], vin[:, None],
                    kmask, imask)[:, 0]
    return a.out_proj(o)


def _attn_dec_ctx(a, q, k, v, kb, vb, kin, vin):
    """Decoder token-to-image attention; its eight heads have separate normalizers (internal dim is downsampled)."""
    h = lambda x: a._separate_heads(x, a.num_heads)  # noqa: E731
    o = _attn_merge(h(a.q_proj(q)), h(a.k_proj(k)), h(a.v_proj(v)), h(kb), h(vb), h(kin), h(vin))
    return a.out_proj(a._recombine_heads(o))


def _mem_attn(ma, curr, curr_pos, memory, memory_pos, c, s, n_sp, km_self=None, km_cross=None, fk=None, ctx=None,
              record=None, own_logw=0.0, xctx=None):
    """sam2 MemoryAttention on a batch of windows; c, s: RoPE cos/sin of the query positions [B, L, D/2].
    ctx: optional per-layer extra self-attention keys outside the window, (states [B, Lx, C] per layer, (cos, sin) of
    their positions [B, Lx, D/2], additive key bias [B, L + Lx]). record: list that receives each layer's norm1 states.
    xctx: shared cross-attention keys / values, inside keys / values, and an optional inside-subtraction bias."""
    fq = (c, s)
    out = curr + 0.1 * curr_pos
    k_in = memory + memory_pos
    for li, ly in enumerate(ma.layers):
        t2 = ly.norm1(out)
        if record is not None:
            record.append(t2)
        if ctx is None:
            out = out + _attn(ly.self_attn, t2, t2, t2, fq, t2.shape[1], km_self)
        elif len(ctx) == 4:  # exact outside context (see _attn_exact_ctx)
            out = out + _attn_exact_ctx(ly.self_attn, t2, fq, ctx[0][li], ctx[1][li], ctx[2][li], ctx[3][li], own_logw)
        else:
            xs, (xc, xsn), xb = ctx[0][li], ctx[1], ctx[2]
            kv = torch.cat([t2, xs.to(t2.dtype)], 1)
            fkk = (torch.cat([c, xc], 1), torch.cat([s, xsn], 1))
            out = out + _attn(ly.self_attn, t2, kv, kv, fq, kv.shape[1], xb.to(t2.dtype), fkk)
        t2 = ly.norm2(out)
        if xctx is None:
            out = out + _attn(ly.cross_attn_image, t2, k_in, memory, fq, n_sp, km_cross, fk)
        else:
            out = out + _attn_cross_ctx(ly.cross_attn_image, t2, k_in, memory, fq, n_sp, xctx[0][li], xctx[1][li],
                                       xctx[2][li], xctx[3][li], xctx[4], km_cross, fk)
        t2 = ly.norm3(out)
        out = out + ly.linear2(ly.activation(ly.linear1(t2)))
    return ma.norm(out)


class _GraphFn:
    """`fn` compiled once with dynamic shapes; one CUDA graph captured per input signature (shapes, dtypes, plain
    arguments), which costs milliseconds instead of a recompile. All graphs share one memory pool; tensor arguments are
    copied into the graph's static inputs and outputs are cloned, so replays are independent."""

    BUDGET = int(os.environ.get("SAM1K_GRAPH_BUDGET_GIB", "12")) << 30  # bytes of static inputs/outputs of all cached graphs
    MAX_CALL = 256 << 20  # larger calls are compute bound: run the compiled function without a graph
    # run those large calls uncompiled instead: the dynamic-shape compile of the core keeps several GiB of transient
    # activations at large window batches (8 GiB at 16 full windows), the eager kernels about 1 GiB
    RAW_BIG = os.environ.get("SAM1K_RAW_BIG", "0") == "1"
    ALL, USED, BIG = [], [0], [0]  # BIG: calls above MAX_CALL (run without a graph)

    def __init__(self, fn, dynamic=True, mode=None):  # mode: torch.compile mode, e.g. max-autotune-no-cudagraphs
        self.fn = torch.compile(fn, dynamic=dynamic, mode=mode) if dynamic is not None else fn
        self.raw = fn
        self.graphs, self.pool = {}, None
        _GraphFn.ALL.append(self)

    @classmethod
    def clear_all(cls):
        """Drop every cached graph (and its pool), e.g. when the cache exceeds its budget. Graphs are recaptured on
        demand, which costs milliseconds per input signature."""
        for f in cls.ALL:
            f.graphs, f.pool = {}, None
        cls.USED[0] = 0

    @staticmethod
    def _key(a):
        if torch.is_tensor(a):
            return (tuple(a.shape), a.dtype)
        return a if isinstance(a, (int, float, bool, str, type(None))) else id(a)

    def __call__(self, *args):
        from torch.utils._pytree import tree_map
        nbytes = sum(a.numel() * a.element_size() for a in args if torch.is_tensor(a))
        if nbytes > _GraphFn.MAX_CALL:
            _GraphFn.BIG[0] += 1
            return (self.raw if _GraphFn.RAW_BIG else self.fn)(*args)
        key = tuple(self._key(a) for a in args)
        g = self.graphs.get(key)
        if g is None:
            if _GraphFn.USED[0] + 2 * nbytes > _GraphFn.BUDGET:
                _GraphFn.clear_all()
            _GraphFn.USED[0] += 2 * nbytes  # static inputs, plus outputs and pool growth of the same order
            static = [a.clone() if torch.is_tensor(a) else a for a in args]
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2):
                    self.fn(*static)
            torch.cuda.current_stream().wait_stream(st)
            graph = torch.cuda.CUDAGraph()
            # thread_local: the frame prefetcher may upload on its own stream while a graph is being captured
            with torch.cuda.graph(graph, pool=self.pool, capture_error_mode="thread_local"):
                out = self.fn(*static)
            if self.pool is None:
                self.pool = graph.pool()
            g = self.graphs[key] = (graph, static, out)
        graph, static, out = g
        for d, a in zip(static, args):
            if torch.is_tensor(a) and d.data_ptr() != a.data_ptr():
                d.copy_(a)
        graph.replay()
        return tree_map(lambda o: o.clone() if torch.is_tensor(o) else o, out)


class _MemEntry(dict):
    """Memory entry of one frame. The background memory "mbg" is encoded on first use: a frame whose windows all cover
    the grid stores every object's memory in full, so B_t is read only by the shared context pass of later frames."""

    def __missing__(self, k):
        if k != "mbg" or "_mk_bg" not in self:
            raise KeyError(k)
        v = self["mbg"] = self.pop("_mk_bg")()
        return v


class _Prefetcher:
    """Uploads frame t+1 to the GPU (pinned memory, side stream, background thread) while frame t is tracked."""

    def __init__(self, images, dev):
        import threading
        self.images, self.dev = images, dev
        self.stream = torch.cuda.Stream(dev)
        self.slots, self.lock, self.threading = {}, threading.Lock(), threading

    def _load(self, t):
        x = self.images[t]
        with torch.cuda.stream(self.stream):
            if x.device.type == "cpu":
                x = x.pin_memory().to(self.dev, non_blocking=True)
            x = x.float()
            ev = torch.cuda.Event()
            ev.record(self.stream)
        self.slots[t] = (x, ev)

    def request(self, t):
        th = self.threading.Thread(target=self._load, args=(t,))
        th.start()
        self.slots[("th", t)] = th

    def get(self, t):
        self.slots.pop(("th", t)).join()
        x, ev = self.slots.pop(t)
        torch.cuda.current_stream(self.dev).wait_event(ev)
        x.record_stream(torch.cuda.current_stream(self.dev))
        return x


def _dec_transformer(t, pix, pe, tok, ctx=None, record=None, extra=None):
    """TwoWayTransformer with optional outside image keys. Record the projected image keys / values at the exact
    token-to-image call sites, including the final attention after both image-to-token updates. extra: image tokens
    [B, K, C] outside the window and their dense PE (satellite tokens), appended to the window's."""
    keys, key_pe = pix.flatten(2).transpose(1, 2), pe.flatten(2).transpose(1, 2)
    if extra is not None:
        keys, key_pe = torch.cat([keys, extra[0]], 1), torch.cat([key_pe, extra[1].to(key_pe.dtype)], 1)
    queries = tok
    for li, ly in enumerate(t.layers):
        if ly.skip_first_layer_pe:
            queries = ly.self_attn(q=queries, k=queries, v=queries)
        else:
            q = queries + tok
            queries = queries + ly.self_attn(q=q, k=q, v=queries)
        queries = ly.norm1(queries)
        a, q, k = ly.cross_attn_token_to_image, queries + tok, keys + key_pe
        if record is not None:
            record.append((a.k_proj(k), a.v_proj(keys)))
        attn = a(q=q, k=k, v=keys) if ctx is None else \
            _attn_dec_ctx(a, q, k, keys, ctx[0][li], ctx[1][li], ctx[2][li], ctx[3][li])
        queries = ly.norm2(queries + attn)
        queries = ly.norm3(queries + ly.mlp(queries))
        keys = ly.norm4(keys + ly.cross_attn_image_to_token(q=keys + key_pe, k=queries + tok, v=queries))
    a, q, k = t.final_attn_token_to_image, queries + tok, keys + key_pe
    if record is not None:
        record.append((a.k_proj(k), a.v_proj(keys)))
    attn = a(q=q, k=k, v=keys) if ctx is None else \
        _attn_dec_ctx(a, q, k, keys, ctx[0][-1], ctx[1][-1], ctx[2][-1], ctx[3][-1])
    return t.norm_final_attn(queries + attn), keys


def _decode(m, pix, pe, hr1, hr0, sparse, no_mask, dk=None, dv=None, dki=None, dvi=None, xpix=None, xpe=None):
    """SAM 2 mask decoder on a batch of S x S windows (tracking frame: no prompt, multimask, best predicted IoU).
    xpix [B, K, C], xpe [B, K, C]: satellite tokens, image tokens of the two-way transformer without a mask output.
    Returns low-res logits [B, 1, 4S, 4S] (NO_OBJ if absent), object pointer [B, C], object score [B, 1]."""
    d = m.sam_mask_decoder
    B, S = pix.shape[0], pix.shape[-1]
    tok = torch.cat([d.obj_score_token.weight, d.iou_token.weight, d.mask_tokens.weight], 0)
    tok = torch.cat([tok[None].expand(B, -1, -1), sparse.expand(B, -1, -1)], 1)
    if dk is None and xpix is None:
        hs, src = d.transformer(pix + no_mask.reshape(1, -1, 1, 1), pe, tok)
    else:
        hs, src = _dec_transformer(d.transformer, pix + no_mask.reshape(1, -1, 1, 1), pe, tok,
                                   None if dk is None else (dk, dv, dki, dvi),
                                   extra=None if xpix is None else (xpix + no_mask.reshape(1, 1, -1), xpe))
    src = src[:, :S * S].transpose(1, 2).reshape(B, -1, S, S)
    dc1, ln1, act1, dc2, act2 = d.output_upscaling
    up = act1(ln1(dc1(src) + hr1))
    up = act2(dc2(up) + hr0)
    mt = hs[:, 2:2 + d.num_mask_tokens]
    hyper = torch.stack([d.output_hypernetworks_mlps[i](mt[:, i]) for i in range(d.num_mask_tokens)], 1)
    masks = (hyper @ up.flatten(2)).reshape(B, -1, 4 * S, 4 * S)
    iou = d.iou_prediction_head(hs[:, 1])
    score = d.pred_obj_score_head(hs[:, 0]).float()  # [B, 1]
    masks, iou, mt = masks[:, 1:], iou[:, 1:], mt[:, 1:]
    best = iou.argmax(-1)
    if _DBG is not None:
        _DBG[:] = [(iou.float(), masks > 0)]  # the last call only
    ar = torch.arange(B, device=pix.device)
    appear = score > 0
    lr = torch.where(appear[:, :, None, None], masks[ar, best][:, None].float(), NO_OBJ)
    ptr = m.obj_ptr_proj(mt[ar, best])
    lam = appear.float()
    ptr = lam * ptr + (1 - lam) * m.no_obj_ptr
    return lr, ptr.float(), score


def _track_core(m, curr, curr_pos, memory, memory_pos, c, s, n_sp, S, pe, hr1, hr0, sparse, no_mask, kbias=None,
                kc=None, ks=None, xs=None, xc=None, xsn=None, xb=None, ek=None, ev=None, eki=None, evi=None, own_logw=0.0,
                mixb=None, mixp=None, mk=None, mv=None, mki=None, mvi=None, mib=None, dk=None, dv=None, dki=None, dvi=None,
                xpe=None):
    """Memory attention + mask decoder for one batch of windows (single graph in CUDA-graph mode). kbias: additive
    cross-attention key bias [B, Lk] (-inf for padded memory frames / pointers, log block size for block keys).
    kc, ks: RoPE of the rotated memory keys if they differ from the queries'. xs [layers, B, Lx, C], xc, xsn, xb:
    self-attention context outside the window (see _mem_attn). mk / mv / mki / mvi / mib and dk / dv / dki / dvi are
    memory-cross / decoder caches, flattened into tensor arguments so _GraphFn copies fresh data on every replay."""
    B = curr.shape[0]
    fk = None if kc is None else (kc, ks)
    ctx = None if xs is None else (xs, (xc, xsn), xb)
    if ek is not None:
        ctx = (ek, ev, eki, evi)
    xctx = None if mk is None else (mk, mv, mki, mvi, mib)
    pix = _mem_attn(m.memory_attention, curr, curr_pos, memory, memory_pos, c, s, n_sp, km_cross=kbias, fk=fk, ctx=ctx,
                    own_logw=own_logw, xctx=xctx)
    xpix = None
    if xpe is not None:  # satellite tokens follow the S * S window tokens
        pix, xpix = pix[:, :S * S], pix[:, S * S:]
    pix = pix.transpose(1, 2).reshape(B, -1, S, S)
    if mixb is not None:  # boundary band [B, 1, S, S]: full-resolution tokens there, mixp (pooled, upsampled) elsewhere
        pix = torch.where(mixb, pix, mixp)
    return _decode(m, pix, pe, hr1, hr0, sparse, no_mask, dk, dv, dki, dvi, xpix, xpe)


def _pool_pix(m, curr, curr_pos, memory, memory_pos, c, s, n_sp, T, S, kbias, kc, ks, ek=None, ev=None, eki=None,
              evi=None, own_logw=0.0):
    """Memory attention of pooled windows on T x T block tokens, upsampled to S x S (no decoding)."""
    B = curr.shape[0]
    ctx = None if ek is None else (ek, ev, eki, evi)
    pix = _mem_attn(m.memory_attention, curr, curr_pos, memory, memory_pos, c, s, n_sp, km_cross=kbias, fk=(kc, ks),
                    ctx=ctx, own_logw=own_logw)
    pix = pix.transpose(1, 2).reshape(B, -1, T, T)
    return F.interpolate(pix.float(), size=(S, S), mode="bilinear", align_corners=False).to(curr.dtype)


def _pool_rec(m, curr, curr_pos, memory, memory_pos, c, s, n_sp, T, S, kbias, kc, ks):
    """_pool_pix that also returns every layer's norm1 states of the block tokens [layers, B, T*T, C]."""
    B = curr.shape[0]
    rec = []
    pix = _mem_attn(m.memory_attention, curr, curr_pos, memory, memory_pos, c, s, n_sp, km_cross=kbias, fk=(kc, ks),
                    record=rec)
    pix = pix.transpose(1, 2).reshape(B, -1, T, T)
    pix = F.interpolate(pix.float(), size=(S, S), mode="bilinear", align_corners=False).to(curr.dtype)
    return pix, torch.stack(rec)


def _edge_core(m, curr, curr_pos, memory, memory_pos, c, s, n_sp, S, pe, hr1, hr0, sparse, no_mask, kbias, kc, ks,
               idx, valid, pix_p, xs, xc, xsn, xbx):
    """Boundary-band windows: memory attention for the K band tokens idx [B, K] (valid [B, K]) at full resolution,
    whose self-attention also reads the block tokens of the pooled pass (states xs [layers, B, T*T, C], RoPE xc / xsn,
    key bias xbx [B, T*T] = log of the non-band tokens per block); every other token keeps the pooled result pix_p
    [B, C, S, S]. Memory keys are read at the window positions (RoPE c, s or kc, ks)."""
    B, C = curr.shape[0], curr.shape[-1]
    g = lambda x: x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))  # noqa: E731
    cb, sb = g(c), g(s)
    kc_, ks_ = (c, s) if kc is None else (kc, ks)
    xb = torch.cat([torch.where(valid, 0.0, float("-inf")).to(xbx.dtype), xbx], 1)
    ob = _mem_attn(m.memory_attention, g(curr), g(curr_pos), memory, memory_pos, cb, sb, n_sp, km_cross=kbias,
                   fk=(kc_, ks_), ctx=(xs, (xc, xsn), xb))
    pix = pix_p.flatten(2).transpose(1, 2)  # [B, S*S, C]
    ob = torch.where(valid[..., None], ob.to(pix.dtype), g(pix))
    pix = pix.scatter(1, idx[..., None].expand(-1, -1, C), ob)
    pix = pix.transpose(1, 2).reshape(B, C, S, S)
    return _decode(m, pix, pe, hr1, hr0, sparse, no_mask)


def _pool_core(m, curr, curr_pos, memory, memory_pos, c, s, n_sp, T, S, pe, hr1, hr0, sparse, no_mask, kbias, kc, ks,
               ek=None, ev=None, eki=None, evi=None, own_logw=0.0):
    """Pooled windows: memory attention on T x T block tokens, then the updated tokens are upsampled to the S x S window
    and decoded at full resolution (dense PE and high-resolution features of the window)."""
    B = curr.shape[0]
    ctx = None if ek is None else (ek, ev, eki, evi)
    pix = _mem_attn(m.memory_attention, curr, curr_pos, memory, memory_pos, c, s, n_sp, km_cross=kbias, fk=(kc, ks),
                    ctx=ctx, own_logw=own_logw)
    pix = pix.transpose(1, 2).reshape(B, -1, T, T)
    pix = F.interpolate(pix.float(), size=(S, S), mode="bilinear", align_corners=False).to(curr.dtype)
    return _decode(m, pix, pe, hr1, hr0, sparse, no_mask)


def _enc_core(me, pix, lr, scale, bias):
    """Memory encoder on a batch of regions from low-res logits (single graph in CUDA-graph mode)."""
    return _mem_enc(me, pix, _mask_for_mem(lr, scale, bias).to(pix.dtype))


def _mask_for_mem(lr, scale, bias):
    hr = F.interpolate(lr.float(), scale_factor=4, mode="bilinear", align_corners=False)
    return torch.sigmoid(hr) * scale + bias


def _mem_enc(me, pix, mask):
    x = me.pix_feat_proj(pix) + me.mask_downsampler(mask)
    return me.out_proj(me.fuser(x))


def _blockmean(x, P):
    """[G*G, C] map -> [(G/P)^2, C] means of P x P blocks (row-major blocks)."""
    C = x.shape[-1]
    return F.avg_pool2d(x.T.reshape(1, C, G, G).float(), P).reshape(C, -1).T


def _integral(x):
    """[G*G, C] map -> flattened integral image [(G+1)^2, C]."""
    ii = x.view(G, G, -1).cumsum(0).cumsum(1)
    return F.pad(ii, (0, 0, 1, 0, 1, 0)).reshape((G + 1) ** 2, -1)


def _rect_sum(ii, y0, x0, y1, x1):
    """Sums of rectangles [y0, y1) x [x0, x1) from a flattened integral image; index tensors of any shape."""
    W1 = G + 1
    return ii[y1 * W1 + x1] - ii[y0 * W1 + x1] - ii[y1 * W1 + x0] + ii[y0 * W1 + x0]


def _grid(y0, x0, s, scale=1, size=G):
    """Flat indices [B, (s*scale)^2] of the windows (y0, x0, s tokens) on a (size*scale)^2 map."""
    r = torch.arange(s * scale, device=y0.device)
    ys = y0[:, None] * scale + r
    xs = x0[:, None] * scale + r
    return (ys[:, :, None] * (size * scale) + xs[:, None, :]).flatten(1)



def _hash_uniform(kp, n):
    """[B, n] pseudo-random numbers in [0, 1) that depend only on the pointer keys kp [B, T, D] of each object, so
    identical rows (padded copies of an object) give identical draws (satellite control, sat_mode="random")."""
    seed = kp.double().sum((1, 2)) % 1000.0
    t = torch.arange(n, device=kp.device, dtype=torch.float64)
    return torch.frac(torch.sin(t[None] * 12.9898 + seed[:, None] * 78.233) * 43758.5453).float()

class WindowSAM2:
    def __init__(self, model, classes=(16, 24, 32, 48, 64), rel_margin=0.5, abs_margin=2, lost_size=64,
                 enc_halo=4, tok_chunk=1 << 16, bg_memory=True, pos_mode="abs",
                 compile=False, compile_backbone=None, diag=None, mem_ctx=0, global_ctx=0, bg_ctx=0, dec_size=0,
                 token_budget=0, graphs=False, search_budget=0, budget_cap=64, full_tokens=0, shrink_delay=0, edge_retry=0, lat_target=0, cost_ms=None, ctx_shared=False, key_pool=0, key_pool_min=48, bg_ctx_max=64, adapter=None, calibrate=False, anchor=False, backoff=0, search_cap=0, bg_full_min=0, ctx_exact=False, search_min=None, confirm=False, pool_tokens=0, pool_min=32, pool_max=G, pool_dec="full", pool_stride=0, core_mode=None, edge_width=1, full_fast=False, warm_eager=False,
                 graph_budget_gib=None, doubt_ratio=0.0, doubt_abs=4.0, doubt_hold=5,
                 doubt_full=True, retry_shrink=False, onestep=False, dense_mem=False, floor_fixed=0,
                 dec_ctx=False, mem_xctx=False, policy_v2=False, mem_xctx_frames=0, search_pool=0,
                 search_pool_thr=0.0, dup_iou=0.0, mem_track=False, sat_tokens=0, sat_frac=0.0, sat_mode="score", search_full_min=0,
                 f32_merge=False):
        self.m = model
        F32_MERGE["on"] = bool(f32_merge)  # r12 control: fp32 merge terms (see _attn_lse_f32)
        # sat_tokens = K > 0 (with ctx_exact; windows smaller than the grid): the shared context pass has no object
        # pointers, so a token outside a window that resembles the window's object (a look-alike, or the object itself
        # after it left the window) carries the same state for every object, whereas the full-frame model marks it
        # with the object's pointers. Each window therefore also computes K satellite tokens: the K tokens outside it
        # that would give the largest share of their first cross-attention to the object's pointers (one product per
        # pointer key with cached queries of the shared pass). Satellites are ordinary query tokens of the window
        # (own memory read, own pointers, self-attention with the window and the shared outside states, image tokens
        # of the decoder); they replace the shared states at their positions and produce no mask output.
        self.sat_tokens = sat_tokens
        self.sat_frac = sat_frac  # > 0: a window of S x S tokens gets at most sat_frac * S * S satellite tokens
        # sat_mode = "random" (control of the r8 ablation): the K satellites are drawn uniformly among the tokens outside
        # the window instead of by the pointer score, with the same K and cost. The draw is a deterministic function of
        # the object's pointer tokens, so the padded copies of an object in a batch get the same satellites.
        # sat_mode = "shared" (r14 control, astra 6 of r13): one set of satellite positions per frame for all objects,
        # scored once against the pointer keys of every object together (the union of the objects' pointers in place of
        # each object's own); each window takes the K best of this shared ranking outside itself.
        assert sat_mode in ("score", "random", "shared")
        self.sat_mode = sat_mode
        self._sat_shared = None  # (frame, [G*G] shared score) for sat_mode="shared"
        # search_full_min = m > 0 (variant of the r8 recovery test, not used by the final configurations): at least m
        # absent objects per frame are searched on the full grid, in the same order as the budgeted searches, also when
        # the predicted frame time already exceeds the target. Without it a saturated video never searches the whole
        # frame. Costs up to m full-grid passes per frame while objects are absent.
        self.search_full_min = search_full_min
        # search_pool = P > 0 (with lat_target and search_budget < 0): an absent object that gets no full-grid search in
        # a frame is searched on the whole frame at 1 / P of the token resolution (P x P block means of the features
        # and memories, G / P tokens per side) in place of the lost_size window at its last position. The pooled
        # result only nominates: an object it scores present is tracked again in the same frame with the exact full
        # grid (the confirmation pass, capped by edge_retry), and only that pass can mark it found, write its output,
        # pointer and memory. Without a confirmation the object stays absent.
        # search_pool_thr = a: the pooled search nominates an object when its pooled object score exceeds -a (block
        # means lower the score of small objects, and a nomination only costs one confirmation pass)
        self.search_pool, self._psearch, self._frame_ps = search_pool, None, False
        self.search_pool_thr = search_pool_thr
        # dup_iou = a > 0 (identity check, only in frames whose window floor is below the grid): a window sees only its
        # own surroundings, so when its object leaves it can lock onto another target. Two found objects whose masks
        # reach IoU a, and whose prompt-frame boxes did not already coincide, are such a conflict. The newcomer (the
        # one whose box of the previous frame overlaps its present box less; an object that was absent in the previous
        # frame is always the newcomer; ties go to the lower object score) is marked absent in this frame, so it is
        # searched on the whole frame from the next frame on. Frames with full-grid windows only are left untouched.
        self.dup_iou, self._dup0 = dup_iou, None
        # mem_track: a window smaller than the grid reads each memory frame in a window of its own size centred where
        # the object was in that frame (the centre of its mask there; the current window if it was absent), with the
        # RoPE phases of those positions. The stored patch of a moving object stays in view however far it has moved,
        # as in the full-frame model. The prompt frame is read around the prompt position, so this replaces `anchor`.
        self.mem_track = mem_track
        # dec_ctx / mem_xctx: complete the decoder token-to-image / memory cross-attention softmax with shared
        # background keys outside each window. Independent of bg_ctx; full-grid windows never use either option.
        self.dec_ctx, self.mem_xctx = dec_ctx, mem_xctx
        # mem_xctx_frames = k > 0: the shared outside memory covers only the first k memory frames (k = 1: the prompt
        # frame), which costs k / M of the full version
        self.mem_xctx_frames = mem_xctx_frames
        # policy_v2: full-grid searches go to the absent objects whose last full-grid search is oldest (the rotation
        # by frame index does not advance when every absent object is searched with a window, search_min=0), and an
        # object that asks for both a confirmation and an edge retry gets the larger window
        self.policy_v2 = policy_v2
        # floor_fixed = F > 0 (development only, with lat_target): the window floor is F in every frame, whatever the
        # predicted frame time, which reproduces the small windows of a crowded scene with a few objects
        self.floor_fixed = floor_fixed
        # dense_mem (ablation of the factorized memory): every object's memory is encoded on the whole grid from its
        # window logits (NO_OBJ outside the window) and stored in full, so reads see the object's own memory everywhere
        # instead of B_t outside its patch. Windows, schedule and the shared context pass are unchanged.
        self.dense_mem = dense_mem
        # onestep (diagnostic, off in every reported run): for every first-pass window smaller than the grid, also run
        # the full grid on the same memory bank and record the IoU of the two masks (window vs full grid, one step,
        # same history). Tracker state is untouched; use with graphs=False
        self.onestep = onestep
        # search_min: lost objects searched per frame with a lost_size window when the target leaves no budget for
        # full-grid searches (None: SEARCH_MIN; 0: every lost object, every frame)
        self.search_min = search_min
        # confirm: an object that was absent in the previous frame and is found again by a window smaller than the
        # grid is tracked again in the same frame with the full grid, whose result replaces the first (SAM 2.1 always
        # decides re-detections on the whole frame; a small window can mistake a distractor for the object)
        self.confirm = confirm
        # calibrate: rescale the lat_target cost table online by measured frame times (adapts to another GPU, but makes
        # the policy depend on machine load; off for reproducible evaluation)
        self.calibrate = calibrate
        # anchor: every window also reads the prompt-frame memory in a window around the object's prompt-frame position,
        # with the tokens that fall inside the current read window masked (exact at full windows); an object that has
        # moved far keeps attending to its prompt-frame appearance, as in the full-frame model
        self.anchor = anchor
        # backoff = P > 0: an absent object is searched with the full grid (as SAM 2.1 does every frame) in frames where
        # (t + o) % p == 0, p = min(2^floor(log2(age)), P), age = frames since it was last found; a recently lost object
        # is searched every frame, a long-lost one every P frames. Between searches it keeps the smallest window at its
        # last position. search_cap > 0 bounds the full searches per frame (youngest first).
        self.backoff, self.search_cap = backoff, search_cap
        # adapter: a learned window adapter of the development code; SAM1K is training-free and does not use it
        self._wa = None
        if adapter:
            raise ValueError("window adapters are not part of the released training-free SAM1K")
        # bg_ctx_max: the shared background context (bg_ctx) is only given to windows of at most this size (it helps
        # small objects in crowds and is not needed by large windows, which already see most of the frame)
        self.bg_ctx_max = bg_ctx_max
        # key_pool = P > 1: windows of at least key_pool_min tokens read their spatial memory as P x P block means
        # (RoPE at block centres, log P^2 key bias), which cuts the memory cross-attention of large objects by P^2
        self.key_pool, self.key_pool_min = key_pool, key_pool_min
        # with lat_target, pooling is switched on per frame only when the smallest floor still exceeds the target
        self._pool_on = not lat_target
        # ctx_shared: global_ctx / bg_ctx > 0 use block means shared by all objects (computed once per frame); blocks
        # that intersect an object's window are masked for that object instead of having the window part subtracted
        self.ctx_shared = ctx_shared
        # lat_target = L > 0 (ms per frame): adaptive window floor. Each frame the smallest window class is the largest
        # class f whose predicted frame time fixed + sum_o cost(max(f, need_o)) stays within L, from a per-object cost
        # table (ms, RTX 4090). Few objects get full-grid windows (the official tracker), many objects small ones.
        self.lat_target = lat_target
        self._ev, self._scale, self._pred = None, 1.0, None
        self.cost_ms = cost_ms or {"fixed": 22.0, 8: 0.035, 12: 0.07, 16: 0.12, 24: 0.31, 32: 0.75, 48: 2.4, 64: 5.6}
        self.cost_ms = {int(k) if str(k).isdigit() else k: v for k, v in self.cost_ms.items()}  # JSON keys are strings
        # pool_tokens = T > 0: windows of at least pool_min tokens (below the full grid) are computed on T x T block means
        # of their features and memories (RoPE at the block centres), so the cost of an object no longer grows with its
        # size; frames whose windows all cover the grid stay exact
        self.pool_tokens, self.pool_min, self.pool_max, self._floor_cur = pool_tokens, pool_min, pool_max, G
        # pool_dec="edge": pooled windows compute tokens at full resolution only in a band of edge_width tokens around
        # the previous mask boundary (self._edge_tok [N, G, G]) and use the pooled result elsewhere
        self.edge_width, self._edge_tok, self._band_frac = edge_width, None, []
        # doubt check: an object whose score falls below min(doubt_abs, doubt_ratio x its running score) is tracked
        # again in the same frame with a full-grid window and keeps full-grid windows for doubt_hold frames, so that a
        # window locked on a nearby look-alike can recover as the full-frame tracker does (0 = off)
        self.doubt_ratio, self.doubt_abs, self.doubt_hold = doubt_ratio, doubt_abs, doubt_hold
        self.doubt_full = doubt_full  # False: the recheck and the held windows are twice the window instead of G
        # retry_shrink: the shrink delay of a retried object (edge retry, confirm, doubt) compares its next window
        # with the window it had before the retry, so a retry does not pin the enlarged window for shrink_delay frames
        self.retry_shrink = retry_shrink
        self.pool_stride = pool_stride  # > 0: fixed block size P (T = S / P) instead of a fixed token count T
        self.pool_dec = pool_dec  # "full": decoder at window resolution, "pooled": decoder on the block tokens
        # edge_retry = R > 0: up to R objects per frame whose mask touches their window border are re-tracked in the
        # same frame with a window of at least twice the size
        self.edge_retry = edge_retry
        # full_fast: frames whose windows all cover the grid keep full patches and encode B_t lazily;
        # warm_eager: the first frames of a video run unpadded without CUDA graphs (flash attention)
        self.full_fast, self.warm_eager = full_fast, warm_eager
        # shrink_delay = D > 0: a found object's window only shrinks after its mask fits a smaller class for D frames in a
        # row (an object leaving the frame or being occluded keeps its context instead of collapsing onto a neighbour)
        self.shrink_delay = shrink_delay
        self.classes = sorted(classes)
        self.rel_margin, self.abs_margin = rel_margin, abs_margin
        self.lost_size = min(lost_size, self.classes[-1]) if lost_size else self.classes[-1]
        self.lost_size_cfg = self.lost_size
        self.halo, self.tok_chunk = enc_halo, tok_chunk
        # ablations: bg_memory=False -> memory outside an object's patch is zero (no shared background memory);
        # pos_mode="local" -> naive cropping, positional encodings computed as if the window were the whole image
        self.bg_memory, self.pos_mode = bg_memory, pos_mode
        # diag = {"vclasses": [...], "restrict": subset of {"self", "cross", "out"}}: run full frame (classes must be
        # (64,)) but restrict the listed parts to the windows the policy would choose with vclasses
        self.diag = diag
        self.mem_ctx = mem_ctx
        # global_ctx = P > 0: memory outside the window enters cross-attention as P x P block means of the shared
        # background memory (window part subtracted exactly via integral images), with a log(token count) bias
        self.global_ctx = global_ctx
        # bg_ctx: self-attention context outside the window from a shared per-frame full-grid pass with background-only
        # memory; -1 = all outside tokens, P > 0 = P x P block means (log-count bias)
        self.bg_ctx = bg_ctx
        # bg_full_min > 0: windows of at least bg_full_min tokens read every outside token as self-attention context
        # (exact form of bg_ctx); smaller windows keep the block means
        self.bg_full_min = bg_full_min
        # ctx_exact (with bg_ctx != 0): every window smaller than the grid reads all outside tokens of the shared
        # context pass, computed without per-object key copies (_attn_exact_ctx)
        self.ctx_exact = ctx_exact
        self.dec_size = dec_size
        # token_budget > 0: smallest window class = largest class c with N * c^2 <= budget (more context when few
        # objects are tracked, small windows only when many are)
        # budget_cap: the budget never raises the smallest class above this (cost grows ~S^4 through the memory
        # cross-attention, so a few objects with full-frame windows cost more than a thousand small ones)
        self.token_budget, self.all_classes, self.budget_cap = token_budget, self.classes, budget_cap
        # full_tokens > 0: if N * 64^2 <= full_tokens every object gets the full grid (exactly official SAM 2.1);
        # with few objects full-frame tracking is already cheap and windows would only add approximation error
        self.full_tokens = full_tokens
        self.graphs = graphs
        # search_budget = K > 0: per frame at most K lost objects (round robin) get the lost_size search window, the
        # others keep the smallest window at their last position (bounded cost under heavy occlusion)
        self.search_budget = search_budget
        self._blk_cache = {}
        if graph_budget_gib is not None:  # cap on the static buffers of cached CUDA graphs (peak memory vs recaptures)
            _GraphFn.BUDGET = int(graph_budget_gib * (1 << 30))
        if graphs == "manual":  # one dynamic-shape compile per function, cheap per-shape graph capture
            gf = (lambda f, dynamic=True: _GraphFn(f, dynamic, core_mode))  # noqa: E731
            c = lambda f: torch.compile(f, dynamic=True)  # noqa: E731
        elif graphs:  # CUDA graphs: static shapes (padded batches), one graph per (window size, batch bucket)
            import torch._dynamo as dynamo
            dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 256)
            # graphs="dynamic": automatic dynamic shapes, one compile per function (re-recorded per size) instead
            # of one per (window size, batch bucket); long videos keep meeting new combinations
            dyn = None if graphs == "dynamic" else False
            c = lambda f: torch.compile(f, mode="reduce-overhead", dynamic=dyn)  # noqa: E731
        else:
            c = (lambda f: torch.compile(f, dynamic=True)) if compile else (lambda f: f)
        self._mem_attn, self._decode, self._mem_enc, self._mask_for_mem = \
            c(_mem_attn), c(_decode), c(_mem_enc), c(_mask_for_mem)
        self._track_core, self._enc_core = c(_track_core), c(_enc_core)
        self._pool_core, self._pool_pix = c(_pool_core), c(_pool_pix)
        self._pool_rec, self._edge_core = c(_pool_rec), c(_edge_core)
        self._backbone = torch.compile(model.forward_image, dynamic=False, mode=compile_backbone) \
            if compile_backbone else model.forward_image
        if graphs == "manual":
            self._track_core, self._enc_core = gf(_track_core), gf(_enc_core)
            self._pool_core, self._pool_pix = gf(_pool_core), gf(_pool_pix)
            self._pool_rec, self._edge_core = gf(_pool_rec), gf(_edge_core)
            self._backbone = gf(self._backbone, dynamic=None)
        self._setup_model(global_ctx)

    def _core(self, name):
        """Tracking core `name`; in the first frames of a video (fewer memory frames than the steady state) it runs
        compiled without a CUDA graph, on unpadded shapes."""
        f = getattr(self, name)
        return f.fn if getattr(self, "_warm", False) and isinstance(f, _GraphFn) else f

    def _setup_model(self, global_ctx):
        """Model-specific constants (positional encodings, prompt tokens); overridden by the SAM 3 port."""
        model = self.m
        self._local = {}
        m, dev = model, next(model.parameters()).device
        assert m.memory_attention.layers[0].self_attn.num_heads == 1
        from sam2.modeling.position_encoding import compute_axial_cis
        d = m.memory_attention.layers[0].self_attn.internal_dim
        ax = compute_axial_cis(dim=d, end_x=G, end_y=G).to(dev)  # [4096, d/2]
        self.rcos, self.rsin = ax.real.contiguous(), ax.imag.contiguous()
        self.mem_pe = m.memory_encoder.position_encoding(torch.zeros(1, m.mem_dim, G, G, device=dev)) \
            .flatten(2)[0].T.contiguous()  # [4096, 64]
        if global_ctx:
            P = global_ctx
            nb = G // P
            by, bx = torch.meshgrid(torch.arange(nb, device=dev) * P, torch.arange(nb, device=dev) * P, indexing="ij")
            self.blk = (by.flatten(), bx.flatten())
            base = 1.0 / (10000.0 ** (torch.arange(0, d, 4, device=dev)[: d // 4].float() / d))
            fx = torch.outer(bx.flatten().float() + (P - 1) / 2, base)
            fy = torch.outer(by.flatten().float() + (P - 1) / 2, base)
            self.blk_cos = torch.cat([fx.cos(), fy.cos()], -1)
            self.blk_sin = torch.cat([fx.sin(), fy.sin()], -1)
            self.mpe_ii = _integral(self.mem_pe.float())
            self.mpe_blk = _blockmean(self.mem_pe, P)
        pe = m.sam_prompt_encoder
        self.dense_pe = pe.get_dense_pe().flatten(2)[0].T.contiguous()  # [4096, 256]
        sp, _ = pe(points=(torch.zeros(1, 1, 2, device=dev), -torch.ones(1, 1, dtype=torch.int32, device=dev)),
                   boxes=None, masks=None)
        self.sparse = sp  # [1, 2, 256] "no prompt" tokens of tracking frames
        self.no_mask = pe.no_mask_embed.weight.reshape(-1)
        self.stats = dict(tokens=[], sizes=[])
        self._ev, self._pred = None, None  # the calibration scale carries over between videos

    def _local_pe(self, S):
        """Positional encodings of an S x S grid treated as a full image (naive-cropping ablation)."""
        if S not in self._local:
            from sam2.modeling.position_encoding import compute_axial_cis
            m, dev = self.m, self.rcos.device
            ax = compute_axial_cis(dim=2 * self.rcos.shape[1], end_x=S, end_y=S).to(dev)
            mpe = m.memory_encoder.position_encoding(torch.zeros(1, m.mem_dim, S, S, device=dev)).flatten(2)[0].T
            dpe = m.sam_prompt_encoder.pe_layer((S, S)).flatten(1).T
            self._local[S] = (ax.real.contiguous(), ax.imag.contiguous(), mpe.contiguous(), dpe.contiguous())
        return self._local[S]

    # ------------------------------------------------------------------ window policy
    @_scope("_window_from_logits")
    def _window_from_logits(self, lr, oy, ox, present):
        """lr: [B, h, w] low-res logits whose top-left low-res pixel is at (oy, ox) (low-res px). Returns y0, x0, S."""
        B = lr.shape[0]
        fg = lr > 0
        rows, cols = fg.any(2), fg.any(1)
        ar_h = torch.arange(lr.shape[1], device=lr.device)
        ar_w = torch.arange(lr.shape[2], device=lr.device)
        big = 1 << 20
        ymin = torch.where(rows, ar_h, big).amin(1)
        ymax = torch.where(rows, ar_h, -1).amax(1)
        xmin = torch.where(cols, ar_w, big).amin(1)
        xmax = torch.where(cols, ar_w, -1).amax(1)
        has = (ymax >= 0) & present
        # token-space box
        cy = ((ymin + ymax + 1).float() / 2 + oy) / 4
        cx = ((xmin + xmax + 1).float() / 2 + ox) / 4
        ext = torch.maximum(ymax - ymin + 1, xmax - xmin + 1).float() / 4
        need = ext * (1 + 2 * self.rel_margin) + 2 * self.abs_margin
        cls = torch.tensor(self.classes, device=lr.device)
        S = cls[torch.searchsorted(cls, need.clamp(max=float(self.classes[-1])).contiguous())]
        S = torch.where(has, S, torch.full_like(S, self.lost_size))
        return cy, cx, S, has

    def _virtual(self, lr, present):
        """Diagnostic: windows the policy would pick with diag['vclasses'] from full-frame logits lr [B, 256, 256]."""
        cls, lost = self.classes, self.lost_size
        self.classes = sorted(self.diag["vclasses"])
        self.lost_size = min(self.diag.get("lost_size", self.classes[-1]), self.classes[-1])
        cy, cx, S, has = self._window_from_logits(lr, 0, 0, present)
        self.classes, self.lost_size = cls, lost
        return cy, cx, S, has

    def _vmask(self, cy, cx, S):
        y0, x0 = self._place(cy, cx, S)
        r = torch.arange(G, device=cy.device)
        iny = (r[None] >= y0[:, None]) & (r[None] < (y0 + S)[:, None])
        inx = (r[None] >= x0[:, None]) & (r[None] < (x0 + S)[:, None])
        return (iny[:, :, None] & inx[:, None, :]).flatten(1)

    def _blocks(self, P):
        if P not in self._blk_cache:
            dev = self.rcos.device
            d = 2 * self.rcos.shape[1]
            nb = G // P
            by, bx = torch.meshgrid(torch.arange(nb, device=dev) * P, torch.arange(nb, device=dev) * P, indexing="ij")
            base = 1.0 / (10000.0 ** (torch.arange(0, d, 4, device=dev)[: d // 4].float() / d))
            fx = torch.outer(bx.flatten().float() + (P - 1) / 2, base)
            fy = torch.outer(by.flatten().float() + (P - 1) / 2, base)
            self._blk_cache[P] = (by.flatten(), bx.flatten(), torch.cat([fx.cos(), fy.cos()], -1),
                                  torch.cat([fx.sin(), fy.sin()], -1))
        return self._blk_cache[P]

    @_scope("_bg_states")
    def _bg_states(self, ft, hist):
        """Shared context pass: full-grid memory attention with background-only memory (object-agnostic)."""
        m = self.m
        curr = ft["pix_flat"][None]
        dt = curr.dtype
        mem = torch.cat([e["mbg"][None] for e, _ in hist], 1).to(dt)
        mpos = torch.cat([(self.mem_pe + m.maskmem_tpos_enc[ti].reshape(1, -1))[None] for _, ti in hist], 1).to(dt)
        cs = (self.rcos[None].to(dt), self.rsin[None].to(dt))
        out = {}
        if self.mem_xctx:
            # hist is unpadded here. Absent objects' no_obj_embed_spatial is kept in their own keys / values only;
            # the shared outside memory deliberately omits this object-dependent shift.
            nx = (self.mem_xctx_frames or len(hist)) * G * G
            out["mk"] = torch.stack([_rot(ly.cross_attn_image.k_proj((mem + mpos)[:, :nx]), cs)
                                     for ly in m.memory_attention.layers])
            out["mv"] = torch.stack([ly.cross_attn_image.v_proj(mem[:, :nx]) for ly in m.memory_attention.layers])
        if not (self.bg_ctx or self.dec_ctx):
            return out
        if self.sat_tokens or _ORACLE:
            # first-layer cross-attention queries of the shared pass and the log-sum-exp of their logits over the
            # background memory (_sat_select)
            ly = m.memory_attention.layers[0]
            x = curr + 0.1 * ft["pos_flat"][None]
            t2 = ly.norm1(x)
            x = x + _attn(ly.self_attn, t2, t2, t2, cs, t2.shape[1])
            a = ly.cross_attn_image
            q = _rot(a.q_proj(ly.norm2(x)), cs)
            ks = _rot(a.k_proj(mem + mpos), cs)
            out["sq"], out["sl"] = q[0].float(), _fa(q, ks, ks)[1][0].float()
        rec = []
        pix = _mem_attn(m.memory_attention, curr, ft["pos_flat"][None], mem, mpos, cs[0], cs[1], mem.shape[1], record=rec)
        out["states"] = [r[0] for r in rec]
        if self.ctx_exact:
            out["k"] = torch.stack([_rot(ly.self_attn.k_proj(r), cs) for ly, r in zip(m.memory_attention.layers, rec)])
            out["v"] = torch.stack([ly.self_attn.v_proj(r) for ly, r in zip(m.memory_attention.layers, rec)])
        if self.bg_ctx > 0 and self.ctx_shared:
            out["blk"] = [_blockmean(r[0], self.bg_ctx) for r in rec]
        elif self.bg_ctx > 0:
            out["ii"] = [_integral(r[0].float()) for r in rec]
        if self.dec_ctx:
            out["pix"] = pix  # final normalized memory-attention output, not the last layer's norm1 states
            d = m.sam_mask_decoder
            tok = torch.cat([d.obj_score_token.weight, d.iou_token.weight, d.mask_tokens.weight], 0)[None]
            tok = torch.cat([tok, self.sparse], 1)
            src = pix.transpose(1, 2).reshape(1, -1, G, G) + self.no_mask.reshape(1, -1, 1, 1)
            pe = self.dense_pe.T.reshape(1, -1, G, G)
            dr = []
            _dec_transformer(d.transformer, src, pe, tok, record=dr)
            out["dk"], out["dv"] = (torch.stack([r[i] for r in dr]) for i in (0, 1))
        return out

    def _mem_xctx_keys(self, bgs, kpos, apos=None, abias=None, kps=None):
        """Shared memory projections and the subset to subtract; only valid anchor keys remove prompt-frame keys.
        The cache has real history frames only, even when the compiled core's own memory is padded. kps: per-frame
        read positions (mem_track), one [B, L] per history frame, in place of kpos."""
        mk, mv = bgs["mk"], bgs["mv"]
        M = mk.shape[2] // (G * G)
        off = torch.arange(M, device=kpos.device) * (G * G)
        if kps is None:
            idx = (kpos[:, None] + off[None, :, None]).flatten(1)
        else:
            idx = torch.cat([kp + k * G * G for k, kp in enumerate(kps[len(kps) - self._n_hist:][:M])], 1)
        ib = None
        if apos is not None:
            ib = torch.cat([abias.new_zeros(idx.shape), abias], 1)
            idx = torch.cat([idx, apos], 1)  # the first real history frame is the prompt frame
        return mk, mv, mk[:, 0][:, idx], mv[:, 0][:, idx], ib

    def _nsat(self, S):
        """Satellite tokens of a window of size S: sat_tokens, and with sat_frac at most that share of its tokens."""
        K = min(self.sat_tokens, int(self.sat_frac * S * S)) if self.sat_frac else self.sat_tokens
        return max(0, min(K, G * G - S * S))

    def _sat_select(self, bgs, pos, ptok, K):
        """Satellite tokens: for each object the K tokens outside its window (pos [B, L]) whose first cross-attention
        in the shared pass would give the largest share to the object's pointers, had they been among its keys.
        ptok [B, nP * k, mem_dim]: the object's pointer tokens with their temporal encodings (the cross-attention keys
        of the step, before projection). Returns flat positions [B, K]."""
        a = self.m.memory_attention.layers[0].cross_attn_image
        q = bgs["sq"]
        kp = a.k_proj(ptok.to(a.k_proj.weight.dtype)).float()
        if self.sat_mode == "shared":
            w = self._sat_shared[1][None].expand(len(pos), -1).clone()
            w.scatter_(1, pos, float("-inf"))
            return w.topk(K, 1).indices
        w = ((kp @ q.T) * q.shape[-1] ** -0.5).logsumexp(1) - bgs["sl"][None]  # [B, G*G] log odds of the pointers
        if self.sat_mode == "random":
            w = _hash_uniform(kp, w.shape[1])
        w.scatter_(1, pos, float("-inf"))
        return w.topk(K, 1).indices

    def _blk_bias(self, by, bx, P, y0, x0, S):
        """[B, nb] key bias of shared block keys: log(P^2), or -inf for blocks that intersect the window."""
        hit = (by[None] < (y0 + S)[:, None]) & ((by[None] + P) > y0[:, None]) & \
              (bx[None] < (x0 + S)[:, None]) & ((bx[None] + P) > x0[:, None])
        return torch.full(hit.shape, math.log(P * P), device=y0.device).masked_fill(hit, float("-inf"))

    def _bg_ctx_keys(self, bgs, y0, x0, S, dt):
        """Per-object extra self-attention keys (per layer), their RoPE (cos, sin) and the key bias of the extras."""
        B = len(y0)
        if self.bg_ctx < 0 or (self.bg_full_min and S >= self.bg_full_min):
            r = torch.arange(G, device=y0.device)
            iny = (r[None] >= y0[:, None]) & (r[None] < (y0 + S)[:, None])
            inx = (r[None] >= x0[:, None]) & (r[None] < (x0 + S)[:, None])
            inside = (iny[:, :, None] & inx[:, None, :]).flatten(1)
            xs = [st[None].expand(B, -1, -1) for st in bgs["states"]]
            f = (self.rcos[None].expand(B, -1, -1).to(dt), self.rsin[None].expand(B, -1, -1).to(dt))
            bias = torch.zeros(B, G * G, device=y0.device).masked_fill(inside, float("-inf"))
            return xs, f, bias
        P = self.bg_ctx
        by, bx, bc, bs = self._blocks(P)
        if self.ctx_shared:
            xs = [b[None].expand(B, -1, -1) for b in bgs["blk"]]
            f = (bc[None].expand(B, -1, -1).to(dt), bs[None].expand(B, -1, -1).to(dt))
            return xs, f, self._blk_bias(by, bx, P, y0, x0, S)
        iy0 = torch.maximum(by[None], y0[:, None])
        iy1 = torch.maximum(torch.minimum(by[None] + P, (y0 + S)[:, None]), iy0)
        ix0 = torch.maximum(bx[None], x0[:, None])
        ix1 = torch.maximum(torch.minimum(bx[None] + P, (x0 + S)[:, None]), ix0)
        n_out = (P * P - (iy1 - iy0) * (ix1 - ix0)).float()
        Y0, X0 = by[None].expand_as(iy0), bx[None].expand_as(ix0)
        xs = [((_rect_sum(ii, Y0, X0, Y0 + P, X0 + P) - _rect_sum(ii, iy0, ix0, iy1, ix1))
               / n_out.clamp(min=1)[..., None]) for ii in bgs["ii"]]
        f = (bc[None].expand(B, -1, -1).to(dt), bs[None].expand(B, -1, -1).to(dt))
        bias = torch.where(n_out > 0, n_out.log(), float("-inf"))
        return xs, f, bias

    def _place(self, cy, cx, S):
        y0 = (cy - S / 2).round().long().clamp(min=0)
        x0 = (cx - S / 2).round().long().clamp(min=0)
        y0, x0 = torch.minimum(y0, G - S), torch.minimum(x0, G - S)
        if self.key_pool:  # pooled windows start on the block grid
            pooled = torch.as_tensor(S >= self.key_pool_min, device=y0.device)
            y0 = torch.where(pooled, y0 - y0 % self.key_pool, y0)
            x0 = torch.where(pooled, x0 - x0 % self.key_pool, x0)
        return y0, x0

    # ------------------------------------------------------------------ features
    @_scope("_frame_feats")
    def _frame_feats(self, img):
        m = self.m
        bo = self._backbone(img[None])
        f0, f1, f2 = bo["backbone_fpn"][-3:]
        pos = bo["vision_pos_enc"][-1]
        return dict(hr0=f0[0], hr1=f1[0], pix=f2[0], pix_flat=f2[0].flatten(1).T, pos_flat=pos[0].flatten(1).T)

    @_scope("_bg_memory")
    def _bg_memory(self, ft):
        me = self.m.memory_encoder
        mask = torch.full((1, 1, G * 16, G * 16), self.m.sigmoid_bias_for_mem_enc, device=ft["pix"].device)
        x = me.pix_feat_proj(ft["pix"][None]) + me.mask_downsampler(mask)
        x = me.out_proj(me.fuser(x))
        return x.flatten(2)[0].T.to(torch.bfloat16).contiguous()  # [4096, 64]

    @staticmethod
    def _crop(fmap, y0, x0, s, scale):
        """fmap [C, H, W] -> [B, C, s*scale, s*scale] crops at token offsets (y0, x0)."""
        idx = _grid(y0, x0, s, scale, G)
        C = fmap.shape[0]
        return fmap.flatten(1)[:, idx].permute(1, 0, 2).reshape(len(y0), C, s * scale, s * scale)

    # ------------------------------------------------------------------ memory
    @_scope("_gather_mem")
    def _gather_mem(self, entry, obj, pos):
        """Memory tokens of objects `obj` at flat positions pos [B, L] from one frame entry -> [B, L, 64]."""
        absent = entry["absent"][obj]
        if entry.get("full"):  # every patch covers the grid (stored in full): one gather, no background memory
            out = entry["pool"][entry["meta"][obj, 4][:, None] + pos]
            return out + absent[:, None, None].to(out.dtype) * self.m.no_obj_embed_spatial.to(out.dtype)
        y, x = pos // G, pos % G
        meta = entry["meta"][obj]  # [B, 5] = y0, x0, h, w, off
        py, px, ph, pw, off = (meta[:, k:k + 1] for k in range(5))
        ly, lx = y - py, x - px
        inside = (ly >= 0) & (ly < ph) & (lx >= 0) & (lx < pw)
        out = entry["mbg"][pos] if self.bg_memory else torch.zeros_like(entry["mbg"][pos])
        if entry["pool"].shape[0]:
            pidx = (off + ly * pw + lx).clamp(0, entry["pool"].shape[0] - 1)
            out = torch.where(inside[..., None], entry["pool"][pidx], out)
        return out + absent[:, None, None].to(out.dtype) * self.m.no_obj_embed_spatial.to(out.dtype)

    def _encode_dense(self, ft, lr_R, ry0, rx0, Rs, chunk=16):
        """dense_mem: full-grid memory [B, G*G, 64] from region logits lr_R [B, 1, 4Rs, 4Rs] placed on a NO_OBJ canvas."""
        B, out = len(lr_R), []
        gi = _grid(ry0, rx0, Rs, 4, G)
        z = torch.zeros(1, dtype=torch.long, device=lr_R.device)
        for s0 in range(0, B, chunk):
            lr = lr_R[s0:s0 + chunk]
            can = torch.full((len(lr), 16 * G * G), NO_OBJ, device=lr.device, dtype=lr.dtype)
            can.scatter_(1, gi[s0:s0 + chunk], lr.reshape(len(lr), -1))
            zz = z.expand(len(lr))
            out.append(self._encode_patches(ft, zz, zz, G, can.reshape(len(lr), 1, 4 * G, 4 * G), zz, zz, G))
        return torch.cat(out)

    @_scope("_encode_patches")
    def _encode_patches(self, ft, y0, x0, S, lr_R, ry0, rx0, Rs):
        """Memory patches for windows (y0, x0, S) of a batch, encoded on regions (ry0, rx0, Rs) with low-res logits
        lr_R [B, 1, 4Rs, 4Rs]. Returns [B, S*S, 64] (window part only)."""
        m, me = self.m, self.m.memory_encoder
        pix = self._crop(ft["pix"], ry0, rx0, Rs, 1)
        if self.graphs:
            x = self._enc_core(me, pix, lr_R, m.sigmoid_scale_for_mem_enc, m.sigmoid_bias_for_mem_enc).clone()
        else:
            mask = self._mask_for_mem(lr_R, m.sigmoid_scale_for_mem_enc, m.sigmoid_bias_for_mem_enc)
            x = self._mem_enc(me, pix, mask.to(pix.dtype))  # [B, 64, Rs, Rs]
        idx = _grid(y0 - ry0, x0 - rx0, S, 1, Rs)  # window inside region
        return torch.gather(x.flatten(2), 2, idx[:, None].expand(-1, x.shape[1], -1)).transpose(1, 2)

    # ------------------------------------------------------------------ pooled windows (pool_tokens)
    def _rope_at(self, yc, xc):
        """RoPE (cos, sin) of the memory-attention keys/queries at float token positions (same table as rcos/rsin)."""
        d = 2 * self.rcos.shape[1]
        base = 1.0 / (10000.0 ** (torch.arange(0, d, 4, device=yc.device)[: d // 4].float() / d))
        fx, fy = xc[..., None].float() * base, yc[..., None].float() * base
        return torch.cat([fx.cos(), fy.cos()], -1), torch.cat([fx.sin(), fy.sin()], -1)

    def _pool_centres(self, y0, x0, S, P):
        r = (torch.arange(S // P, device=y0.device) * P + (P - 1) / 2).float()
        yc = (y0[:, None].float() + r)[:, :, None].expand(-1, -1, len(r))
        xc = (x0[:, None].float() + r)[:, None, :].expand(-1, len(r), -1)
        return yc.flatten(1), xc.flatten(1)

    @staticmethod
    def _pool_tok(x, S, P):
        """[B, S*S, C] window tokens -> [B, (S/P)^2, C] block means."""
        B, _, C = x.shape
        xp = F.avg_pool2d(x.reshape(B, S, S, C).permute(0, 3, 1, 2).float(), P)
        return xp.flatten(2).transpose(1, 2).to(x.dtype)

    def _step_pooled(self, ft, obj, y0, x0, S, hist, ptr_hist, num_frames, bgs, psearch=0):
        """One batch of windows of S tokens computed on T x T block means (P = S / T): queries, memories and the
        decoder's features are pooled, RoPE is taken at the block centres, every pooled spatial key carries the log of
        its block size so attention mass matches the full window, and the decoded mask is upsampled to the window."""
        m = self.m
        B = len(obj)
        P = psearch or self.pool_stride or S // self.pool_tokens
        T = S // P
        lw = math.log(P * P)
        pos = _grid(y0, x0, S)
        # psearch: block tokens everywhere (decoder included); the window is the grid, so there is no outside context
        # and the prompt-frame anchor would only repeat keys that are already read
        pool_dec = "pooled" if psearch else self.pool_dec
        if psearch:
            assert S == G
            bgs = None
        kv = pool_dec == "kv"  # pool the spatial memory only; queries and decoder stay at window resolution
        yc, xc = self._pool_centres(y0, x0, S, P)
        if kv:
            curr, curr_pos = ft["pix_flat"][pos], ft["pos_flat"][pos]
            dt = curr.dtype
            fq = (self.rcos[pos].to(dt), self.rsin[pos].to(dt))
            fqk = tuple(f.to(dt) for f in self._rope_at(yc, xc))
        else:
            curr = self._pool_tok(ft["pix_flat"][pos], S, P)
            dt = curr.dtype
            curr_pos = self._pool_tok(ft["pos_flat"][pos], S, P)
            fq = fqk = tuple(f.to(dt) for f in self._rope_at(yc, xc))
        Lp = T * T
        mem, mpos = [], []
        for entry, tidx in hist:
            mem.append(self._pool_tok(self._gather_mem(entry, obj, pos), S, P))
            mpos.append(self._pool_tok(self.mem_pe[pos], S, P) + m.maskmem_tpos_enc[tidx].reshape(1, 1, -1))
        M = len(hist)
        fk = tuple(f.repeat(1, M, 1) for f in fqk)
        anc_bias = None
        if self.anchor and not psearch:
            ay0 = (self._anc[0][obj] - S / 2).round().long().clamp(0, G - S)
            ax0 = (self._anc[1][obj] - S / 2).round().long().clamp(0, G - S)
            apos = _grid(ay0, ax0, S)
            mem.append(self._pool_tok(self._gather_mem(self._cond, obj, apos), S, P))
            mpos.append(self._pool_tok(self.mem_pe[apos], S, P) + m.maskmem_tpos_enc[m.num_maskmem - 1].reshape(1, 1, -1))
            ayc, axc = self._pool_centres(ay0, ax0, S, P)
            fk = tuple(torch.cat([f, a_.to(dt)], 1) for f, a_ in zip(fk, self._rope_at(ayc, axc)))
            # anchor blocks whose centre lies in the current window are already read there
            inside = (ayc >= y0[:, None]) & (ayc < (y0 + S)[:, None]) & (axc >= x0[:, None]) & (axc < (x0 + S)[:, None])
            anc_bias = torch.where(inside, float("-inf"), lw)
        n_sp = sum(x.shape[1] for x in mem)
        if ptr_hist:
            tpos, ptrs = zip(*ptr_hist)
            Pt = torch.stack([p_[obj] for p_ in ptrs], 1)
            from sam2.modeling.sam2_utils import get_1d_sine_pe
            t_diff_max = min(num_frames, m.max_obj_ptrs_in_encoder) - 1
            op = m.obj_ptr_tpos_proj(get_1d_sine_pe(torch.tensor(tpos, device=Pt.device) / t_diff_max, dim=m.hidden_dim))
            k = m.hidden_dim // m.mem_dim
            mem.append(Pt.reshape(B, len(tpos) * k, m.mem_dim).to(dt))
            mpos.append(op.repeat_interleave(k, 0)[None].expand(B, -1, -1).to(dt))
        memory = torch.cat(mem, 1).to(dt)
        memory_pos = torch.cat(mpos, 1).to(dt)
        kb = memory.new_zeros(B, memory.shape[1], dtype=torch.float32)
        kb[:, :M * Lp] = lw
        if anc_bias is not None:
            kb[:, M * Lp:n_sp] = anc_bias
        n_pad_m, n_pad_p = self._pad if self.graphs else (0, 0)
        if n_pad_m:
            kb[:, :n_pad_m * Lp] = float("-inf")
        if n_pad_p:
            kb[:, n_sp:n_sp + n_pad_p * (m.hidden_dim // m.mem_dim)] = float("-inf")
        ek = ev = eki = evi = None
        if bgs is not None and self.ctx_exact:
            ek, ev = bgs["k"], bgs["v"]
            eki, evi = ek[:, 0][:, pos], ev[:, 0][:, pos]
        if pool_dec == "edge_sparse":  # full-grid windows only (no outside context)
            assert S == G  # no outside context: the shared states (ek) are not needed
            pix, xs = self._core("_pool_rec")(m, curr, curr_pos, memory, memory_pos, fq[0], fq[1], n_sp, T, S, kb.to(dt),
                                     fk[0], fk[1])
            band = torch.ones(B, S * S, dtype=torch.bool, device=pos.device) if self._edge_tok is None else \
                self._edge_tok[obj].view(B, -1).gather(1, pos)
            K = min(S * S, -(-max(int(band.sum(1).max()), 1) // 64) * 64)  # graph shapes in steps of 64 tokens
            idx = torch.sort((~band).to(torch.uint8), dim=1, stable=True).indices[:, :K]
            valid = band.gather(1, idx)
            nb = F.avg_pool2d((~band).float().view(B, 1, S, S), P).flatten(1) * (P * P)  # non-band tokens per block
            xbx = torch.where(nb > 0, nb.clamp(min=1).log(), float("-inf")).to(dt)
            self._band_frac.append(float(band.float().mean()))
            return "sparse", idx, valid, pix, xs, fqk[0], fqk[1], xbx
        if pool_dec == "edge":
            pix = self._core("_pool_pix")(m, curr, curr_pos, memory, memory_pos, fq[0], fq[1], n_sp, T, S, kb.to(dt), fk[0],
                                 fk[1], ek, ev, eki, evi, lw if ek is not None else 0.0)
            band = torch.ones(B, S * S, dtype=torch.bool, device=pos.device) if self._edge_tok is None else \
                self._edge_tok[obj].view(B, -1).gather(1, pos)
            return "mix", band.view(B, 1, S, S), pix
        if kv:
            pe = self.dense_pe[pos].transpose(1, 2).reshape(B, -1, S, S)
            out = self._core("_track_core")(m, curr, curr_pos, memory, memory_pos, fq[0], fq[1], n_sp, S, pe,
                                   self._crop(ft["hr1"], y0, x0, S, 2), self._crop(ft["hr0"], y0, x0, S, 4),
                                   self.sparse, self.no_mask, kb.to(dt), fk[0], fk[1], None, None, None, None,
                                   ek, ev, eki, evi, 0.0)
            return tuple(o.clone() for o in out)
        if pool_dec == "full":  # decode the upsampled tokens at window resolution
            pe = self.dense_pe[pos].transpose(1, 2).reshape(B, -1, S, S)
            out = self._core("_pool_core")(m, curr, curr_pos, memory, memory_pos, fq[0], fq[1], n_sp, T, S, pe,
                                  self._crop(ft["hr1"], y0, x0, S, 2), self._crop(ft["hr0"], y0, x0, S, 4),
                                  self.sparse, self.no_mask, kb.to(dt), fk[0], fk[1], ek, ev, eki, evi,
                                  lw if ek is not None else 0.0)
            return tuple(o.clone() for o in out)
        pe = self._pool_tok(self.dense_pe[pos], S, P).transpose(1, 2).reshape(B, -1, T, T)
        hr1 = F.avg_pool2d(self._crop(ft["hr1"], y0, x0, S, 2).float(), P).to(dt)
        hr0 = F.avg_pool2d(self._crop(ft["hr0"], y0, x0, S, 4).float(), P).to(dt)
        out = self._core("_track_core")(m, curr, curr_pos, memory, memory_pos, fq[0], fq[1], n_sp, T, pe, hr1, hr0,
                               self.sparse, self.no_mask, kb.to(dt), fk[0], fk[1], None, None, None, None,
                               ek, ev, eki, evi, lw if ek is not None else 0.0)
        lr, ptr, sc = (o.clone() for o in out)
        lr = F.interpolate(lr.float(), size=(4 * S, 4 * S), mode="bilinear", align_corners=False).to(lr.dtype)
        return lr, ptr, sc

    def _edge_map(self, groups, N, dev):
        """[N, G, G] boundary band of this frame's masks: tokens holding both foreground and background pixels,
        dilated by edge_width tokens. Objects without a boundary in their region (absent, or filling it) and tokens
        outside the tracked regions are marked as band (full resolution)."""
        E = torch.ones(N, G, G, dtype=torch.bool, device=dev)
        w = self.edge_width
        for obj, yb, xb, S, lr_R, ry0, rx0, Rs, present in groups:
            fg = (lr_R > 0).float()
            f = F.max_pool2d(fg, 4)[:, 0] > 0
            b = F.max_pool2d(1 - fg, 4)[:, 0] > 0
            mixed = f & b
            band = F.max_pool2d(mixed.float()[:, None], 2 * w + 1, stride=1, padding=w)[:, 0] > 0
            band = band | ~mixed.flatten(1).any(1)[:, None, None]
            E.view(N, -1)[obj[:, None], _grid(ry0, rx0, Rs)] = band.view(len(obj), -1)
        return E

    def _pooled(self, S):
        """Windows of S tokens run on block means (pool_tokens / pool_stride) while the floor is below the grid."""
        return bool(self.pool_tokens and self.pool_min <= S <= self.pool_max and S % (self.pool_stride or self.pool_tokens) == 0
                    and self._floor_cur < G and self.graphs and self.pos_mode == "abs"
                    and not os.environ.get("SAM1K_POOL_OFF"))

    # ------------------------------------------------------------------ one batch of same-size windows
    def _onestep_cmp(self, ft, t, obj, lr, sc, yb, xb, S, hist, ptr_hist, T, chunk=4, sel=None):
        """Diagnostic: window vs full-grid prediction of the same objects from the same bank (see onestep)."""
        lr, sc = lr.detach().clone(), sc.detach().clone()
        gi = _grid(yb, xb, S, 4, G)
        rows = []
        dbg_w = _DBG[-1] if _DBG and sel is not None else None  # the window batch's candidates (rows sel)
        for s0 in range(0, len(obj), chunk):
            o = obj[s0:s0 + chunk]
            z = torch.zeros_like(yb[s0:s0 + chunk])
            lf, _, sf = self._step_batch(ft, t, o, z, z, G, hist, ptr_hist, T, None, None)
            if dbg_w is not None:  # candidate choice: predicted IoUs of both, IoU of each window candidate with the full one
                iw, mw3 = dbg_w[0][sel[s0:s0 + chunk]], dbg_w[1][sel[s0:s0 + chunk]]
                if_, mf3 = _DBG[-1]
                can = torch.zeros(len(o), 3, 16 * G * G, dtype=torch.bool, device=lr.device)
                can.scatter_(2, gi[s0:s0 + chunk][:, None].expand(-1, 3, -1), mw3.flatten(2))
                mf3 = mf3.flatten(2)
                # cross[k, a, b]: IoU of window candidate a with full candidate b
                inter = (can[:, :, None] & mf3[:, None]).sum(-1).float()
                uni = (can[:, :, None] | mf3[:, None]).sum(-1).float()
                cross = inter / uni.clamp(min=1)
                for k in range(len(o)):
                    self.stats.setdefault("mm", []).append(
                        (t, int(o[k]), S, [round(float(x), 3) for x in iw[k]], [round(float(x), 3) for x in if_[k]],
                         [[round(float(x), 2) for x in r_] for r_ in cross[k]],
                         [int(x) for x in can[k].sum(-1)], [int(x) for x in mf3[k].sum(-1)]))
            mw = torch.full((len(o), 16 * G * G), NO_OBJ, device=lr.device)
            mw.scatter_(1, gi[s0:s0 + chunk], lr[s0:s0 + chunk].reshape(len(o), -1).float())
            a = (mw > 0) & (sc[s0:s0 + chunk, :1] > 0)
            b = (lf.reshape(len(o), -1) > 0) & (sf[:, :1] > 0)
            inter, uni = (a & b).sum(1).float(), (a | b).sum(1).float()
            iou = torch.where(uni > 0, inter / uni.clamp(min=1), torch.ones_like(uni))
            # logits inside the window: mean absolute difference (clamped) and fraction of pixels whose sign differs
            lw_ = lr[s0:s0 + chunk].reshape(len(o), -1).float()
            lf_ = lf.reshape(len(o), -1).float().gather(1, gi[s0:s0 + chunk])
            mae = (lw_.clamp(-20, 20) - lf_.clamp(-20, 20)).abs().mean(1)  # sigmoid is saturated beyond +-20
            flip = ((lw_ > 0) != (lf_ > 0)).float().mean(1)
            for k in range(len(o)):
                rows.append((t, int(o[k]), S, float(iou[k]), bool(sc[s0 + k, 0] > 0), bool(sf[k, 0] > 0),
                             int(a[k].sum()), int(b[k].sum()), float(mae[k]), float(flip[k]),
                             float(sc[s0 + k, 0] - sf[k, 0]), float(sc[s0 + k, 0])))
        self.stats.setdefault("onestep", []).extend(rows)

    def _oracle_states(self, ft, o, hist, ptr_hist, num_frames, spatial="own", ptr="own"):
        """Diagnostic: the caches of _bg_states computed for one object o [1] from its own full-grid pass (its memory
        and pointers), i.e. the outside context a window of this object would read if nothing were shared.
        spatial="bg": background memory in place of the object's; ptr="mean": mean pointers of all objects, "none"."""
        m = self.m
        curr = ft["pix_flat"][None]
        dt = curr.dtype
        pos = torch.arange(G * G, device=curr.device)[None]
        mem = [self._gather_mem(e, o, pos) if spatial == "own" else e["mbg"][None] for e, _ in hist]
        mpos = [(self.mem_pe + m.maskmem_tpos_enc[ti].reshape(1, -1))[None] for _, ti in hist]
        n_sp = len(hist) * G * G
        if ptr_hist and ptr != "none":
            tpos, ptrs = zip(*ptr_hist)
            P = torch.stack([p[o] if ptr == "own" else p.mean(0, keepdim=True) for p in ptrs], 1)
            from sam2.modeling.sam2_utils import get_1d_sine_pe
            t_diff_max = min(num_frames, m.max_obj_ptrs_in_encoder) - 1
            op = m.obj_ptr_tpos_proj(get_1d_sine_pe(torch.tensor(tpos, device=P.device) / t_diff_max, dim=m.hidden_dim))
            k = m.hidden_dim // m.mem_dim
            mem.append(P.reshape(1, len(tpos) * k, m.mem_dim))
            mpos.append(op.repeat_interleave(k, 0)[None])
        memory, memory_pos = torch.cat(mem, 1).to(dt), torch.cat(mpos, 1).to(dt)
        cs = (self.rcos[None].to(dt), self.rsin[None].to(dt))
        rec = []
        pix = _mem_attn(m.memory_attention, curr, ft["pos_flat"][None], memory, memory_pos, cs[0], cs[1], n_sp, record=rec)
        L = m.memory_attention.layers
        out = dict(k=torch.stack([_rot(ly.self_attn.k_proj(r), cs) for ly, r in zip(L, rec)]),
                   v=torch.stack([ly.self_attn.v_proj(r) for ly, r in zip(L, rec)]))
        sp, spp = memory[:, :n_sp], memory_pos[:, :n_sp]
        out["mk"] = torch.stack([_rot(ly.cross_attn_image.k_proj(sp + spp), cs) for ly in L])
        out["mv"] = torch.stack([ly.cross_attn_image.v_proj(sp) for ly in L])
        d = m.sam_mask_decoder
        tok = torch.cat([d.obj_score_token.weight, d.iou_token.weight, d.mask_tokens.weight], 0)[None]
        tok = torch.cat([tok, self.sparse], 1)
        src = pix.transpose(1, 2).reshape(1, -1, G, G) + self.no_mask.reshape(1, -1, 1, 1)
        dr = []
        _dec_transformer(d.transformer, src, self.dense_pe.T.reshape(1, -1, G, G), tok, record=dr)
        out["dk"], out["dv"] = (torch.stack([r[i] for r in dr]) for i in (0, 1))
        return out

    def _ptr_weight(self, ft, o, hist, ptr_hist, num_frames):
        """Diagnostic: share [G*G] of the first layer's cross-attention that each token of the shared pass would give to
        the pointers of object o [1] if they were among its keys (background spatial memory otherwise)."""
        m = self.m
        curr = ft["pix_flat"][None]
        dt = curr.dtype
        cs = (self.rcos[None].to(dt), self.rsin[None].to(dt))
        ly = m.memory_attention.layers[0]
        out = curr + 0.1 * ft["pos_flat"][None]
        t2 = ly.norm1(out)
        out = out + _attn(ly.self_attn, t2, t2, t2, cs, t2.shape[1])
        a = ly.cross_attn_image
        q = _rot(a.q_proj(ly.norm2(out)), cs).float()
        sp = torch.cat([e["mbg"][None] for e, _ in hist], 1).to(dt)
        spp = torch.cat([(self.mem_pe + m.maskmem_tpos_enc[ti].reshape(1, -1))[None] for _, ti in hist], 1).to(dt)
        ks = _rot(a.k_proj(sp + spp), cs).float()
        tpos, ptrs = zip(*ptr_hist)
        P = torch.stack([p[o] for p in ptrs], 1)
        from sam2.modeling.sam2_utils import get_1d_sine_pe
        t_diff_max = min(num_frames, m.max_obj_ptrs_in_encoder) - 1
        op = m.obj_ptr_tpos_proj(get_1d_sine_pe(torch.tensor(tpos, device=P.device) / t_diff_max, dim=m.hidden_dim))
        k = m.hidden_dim // m.mem_dim
        kp = a.k_proj((P.reshape(1, len(tpos) * k, m.mem_dim) + op.repeat_interleave(k, 0)[None]).to(dt)).float()
        sc_ = q.shape[-1] ** -0.5
        ls = torch.cat([(q[:, i:i + 512] @ ks.transpose(1, 2) * sc_).logsumexp(-1) for i in range(0, q.shape[1], 512)], 1)
        lp = (q @ kp.transpose(1, 2) * sc_).logsumexp(-1)
        return torch.sigmoid(lp - ls)[0]

    def _oracle_cmp(self, ft, t, obj, lr, sc, yb, xb, S, hist, ptr_hist, T, bgs):
        """Diagnostic (SAM1K_ORACLE, eager): which approximation separates a window from the full grid in one step.
        Each object's window is recomputed with the outside context of its own full-grid pass in place of the shared
        pass: A = self-attention and decoder context, B = self-attention only, C = decoder only, D = A plus the
        object's own memory outside the window in the cross-attention (every softmax complete, nothing shared).
        Rows: t, object, S, then (mask IoU with the full grid, score minus full-grid score) for shared, A, B, C, D."""
        gi = _grid(yb, xb, S, 4, G)
        for k in range(len(obj)):
            o, y, x = obj[k:k + 1], yb[k:k + 1], xb[k:k + 1]
            z = torch.zeros_like(y)
            lf, _, sf = self._step_batch_core(ft, t, o, z, z, G, hist, ptr_hist, T, None, None)
            b = (lf.reshape(1, -1) > 0) & (sf[:, :1] > 0)
            if _ORACLE == "2":
                # E as below; TK: K satellite tokens (sat_tokens); QK: a larger square window with as many tokens as
                # the window plus K satellites, shared context (the equal-cost alternative to satellites)
                var = {"E": self._oracle_states(ft, o, hist, ptr_hist, T, "bg", "own")}
                var.update({f"T{K}": K for K in (32, 64, 128, 256)})
                var.update({f"Q{K}": -K for K in (64, 128, 256)})
                stat = []
            else:
                orc = self._oracle_states(ft, o, hist, ptr_hist, T)
                var = dict(A=orc, B={**bgs, "k": orc["k"], "v": orc["v"]}, C={**bgs, "dk": orc["dk"], "dv": orc["dv"]}, D=orc)
                # E: shared background memory + this object's pointers; G: + the mean pointers of all objects;
                # H: the object's spatial memory without pointers; Z: background memory, no pointers (= the shared pass)
                var["E"] = self._oracle_states(ft, o, hist, ptr_hist, T, "bg", "own")
                var["G"] = self._oracle_states(ft, o, hist, ptr_hist, T, "bg", "mean")
                var["H"] = self._oracle_states(ft, o, hist, ptr_hist, T, "own", "none")
                var["Z"] = self._oracle_states(ft, o, hist, ptr_hist, T, "bg", "none")
                # sparse corrections: the shared states (Z) with the pointer-conditioned ones (E) at K outside tokens only,
                # chosen by the true difference (SK) or by the pointer share of the first cross-attention (WK)
                E_, Z_ = var["E"], var["Z"]
                inside = torch.zeros(G * G, dtype=torch.bool, device=lf.device)
                inside[_grid(y, x, S)[0]] = True
                diff = sum((E_[n].float() - Z_[n].float()).pow(2).sum((0, 1, 3)) / Z_[n].float().pow(2).sum((0, 1, 3)).mean()
                           for n in ("k", "v", "dk", "dv"))
                w = self._ptr_weight(ft, o, hist, ptr_hist, T)
                dz = diff.masked_fill(inside, 0)
                wz = w.masked_fill(inside, 0)
                stat = [round(float(dz.topk(K).values.sum() / dz.sum().clamp(min=1e-9)), 3) for K in (32, 128, 512)]
                stat += [round(float(dz[wz.topk(K).indices].sum() / dz.sum().clamp(min=1e-9)), 3) for K in (32, 128, 512)]
                stat += [round(float(w.mean()), 4), round(float(w.max()), 4)]
                for K in (32, 128, 512):
                    for nm, score in (("S", dz), ("W", wz)):
                        mk_ = torch.zeros(G * G, dtype=torch.bool, device=lf.device)
                        mk_[score.topk(K).indices] = True
                        var[f"{nm}{K}"] = {n: torch.where(mk_[None, None, :, None], E_[n], Z_[n]) for n in ("k", "v", "dk", "dv")}
            row = [t, int(o[0]), S]
            res = [(lr[k:k + 1], sc[k:k + 1], gi[k:k + 1])]
            for name, bg in var.items():
                keep = self.mem_xctx, self.sat_tokens
                self.mem_xctx, self.sat_tokens = name == "D", 0
                yq, xq, Sq, g = y, x, S, gi[k:k + 1]
                if isinstance(bg, int) and bg > 0:
                    self.sat_tokens, bg = bg, bgs
                elif isinstance(bg, int):
                    Sq = min(G, math.ceil(math.sqrt(S * S - bg)))
                    yq, xq = ((v - (Sq - S) // 2).clamp(0, G - Sq) for v in (y, x))
                    g, bg = _grid(yq, xq, Sq, 4, G), bgs
                try:
                    lw, _, sw = self._step_batch_core(ft, t, o, yq, xq, Sq, hist, ptr_hist, T, None, bg)
                finally:
                    self.mem_xctx, self.sat_tokens = keep
                res.append((lw, sw, g))
            self.stats["oracle_names"] = ["cfg"] + list(var)
            for lw, sw, g in res:
                mw = torch.full((1, 16 * G * G), NO_OBJ, device=lf.device)
                mw.scatter_(1, g, lw.reshape(1, -1).float())
                a = (mw > 0) & (sw[:, :1] > 0)
                inter, uni = (a & b).sum().float(), (a | b).sum().float()
                row += [round(float(inter / uni) if uni > 0 else 1.0, 3), round(float(sw[0, 0] - sf[0, 0]), 3)]
            row.append(round(float(sf[0, 0]), 3))
            self.stats.setdefault("oracle", []).append(row)
            self.stats.setdefault("oracle_conc", []).append(stat)

    @_scope("_step_batch")
    def _step_batch(self, ft, t, obj, y0, x0, S, hist, ptr_hist, num_frames, vmask=None, bgs=None, psearch=0):
        if psearch:  # pooled search of the whole frame (search_pool): block tokens through memory attention and decoder
            return self._step_pooled(ft, obj, y0, x0, S, hist, ptr_hist, num_frames, bgs, psearch)
        if self._wa is None:
            return self._step_batch_core(ft, t, obj, y0, x0, S, hist, ptr_hist, num_frames, vmask, bgs)
        # adapter gate on for windows smaller than the full grid (a function of S, which is part of every graph key)
        self._wa.set_gate(S < G or self._pooled(S))
        try:
            return self._step_batch_core(ft, t, obj, y0, x0, S, hist, ptr_hist, num_frames, vmask, bgs)
        finally:
            self._wa.set_gate(False)

    def _step_batch_core(self, ft, t, obj, y0, x0, S, hist, ptr_hist, num_frames, vmask=None, bgs=None):
        mix = (None, None)
        if S < G and (self.dec_ctx or self.mem_xctx):
            if self._pooled(S):
                raise ValueError("dec_ctx / mem_xctx require dense window tokens (disable pool_tokens)")
            if self.mem_xctx and self.global_ctx:
                raise ValueError("mem_xctx replaces global_ctx; disable the pooled outside memory")
            if self.mem_xctx and self.pos_mode != "abs":
                raise ValueError("mem_xctx requires absolute memory positions")
            if bgs is None:
                raise ValueError("dec_ctx / mem_xctx require this frame's _bg_states cache")
        if self._pooled(S) and vmask is None:
            r = self._step_pooled(ft, obj, y0, x0, S, hist, ptr_hist, num_frames, bgs)
            if not isinstance(r[0], str):
                return r
            mix = r[1:]
            if r[0] == "sparse":
                assert vmask is None and self.graphs
        m = self.m
        B = len(obj)
        pos = _grid(y0, x0, S)  # [B, L]
        L = S * S
        # object pointers, each split into hidden_dim / mem_dim tokens, and their temporal encodings
        ptok = ppos = None
        if ptr_hist:
            tpos, ptrs = zip(*ptr_hist)
            P = torch.stack([p[obj] for p in ptrs], 1)  # [B, nP, C]
            from sam2.modeling.sam2_utils import get_1d_sine_pe
            t_diff_max = min(num_frames, m.max_obj_ptrs_in_encoder) - 1
            op = get_1d_sine_pe(torch.tensor(tpos, device=P.device) / t_diff_max, dim=m.hidden_dim)
            op = m.obj_ptr_tpos_proj(op)  # [nP, mem_dim]
            k = m.hidden_dim // m.mem_dim
            ptok = P.reshape(B, len(tpos) * k, m.mem_dim)
            ppos = op.repeat_interleave(k, 0)[None].expand(B, -1, -1)
        sat = None
        if self.sat_tokens and S < G and vmask is None and bgs is not None and "sq" in bgs and ptr_hist:
            assert self.pos_mode == "abs" and self.ctx_exact and mix[0] is None and len(mix) == 2 and not (
                self.mem_ctx or self.key_pool or self.global_ctx or self.mem_track or self.mem_xctx or self.dec_size)
            n0 = (self._pad[1] if self.graphs else 0) * (m.hidden_dim // m.mem_dim)  # padded pointers repeat the first
            if self.sat_mode == "shared" and (self._sat_shared is None or self._sat_shared[0] != int(t)):
                a_ = m.memory_attention.layers[0].cross_attn_image
                q_ = bgs["sq"]
                Pa = torch.stack(list(ptrs), 1)  # [N, nP, C]: pointers of every object of the frame
                ta = (Pa.reshape(Pa.shape[0], len(tpos) * k, m.mem_dim) + op.repeat_interleave(k, 0)[None])[:, n0:]
                ka = a_.k_proj(ta.reshape(-1, m.mem_dim).to(a_.k_proj.weight.dtype)).float()
                sc = torch.cat([((c @ q_.T) * q_.shape[-1] ** -0.5).logsumexp(0, keepdim=True)
                                for c in ka.split(4096)]).logsumexp(0)  # [G*G] union of all pointer keys
                self._sat_shared = (int(t), sc - bgs["sl"])
            sat = self._sat_select(bgs, pos, (ptok + ppos)[:, n0:], self._nsat(S))
            if getattr(self, "sat_trace", None) is not None:  # figures: satellite positions (flat grid index) per object
                self.sat_trace.append(dict(t=int(t), S=int(S), obj=obj.tolist(), sat=sat.tolist()))
            pos = torch.cat([pos, sat], 1)  # satellites follow the window tokens in every per-token tensor below
        curr = ft["pix_flat"][pos]
        curr_dtype = curr.dtype
        if self.pos_mode == "local":
            rc, rs, mpe_l, dpe_l = self._local_pe(S)
            fq = (rc[None].expand(B, -1, -1).to(curr_dtype), rs[None].expand(B, -1, -1).to(curr_dtype))
        else:
            fq = (self.rcos[pos].to(curr_dtype), self.rsin[pos].to(curr_dtype))
        curr_pos = ft["pos_flat"][pos]
        # memory read region: the query window, or (mem_ctx > 0) a window enlarged by mem_ctx tokens per side
        fk, kpos, Lk = None, pos, pos.shape[1]
        if self.mem_ctx:
            Sk = min(S + 2 * self.mem_ctx, G)
            ky0 = (y0 - (Sk - S) // 2).clamp(0, G - Sk)
            kx0 = (x0 - (Sk - S) // 2).clamp(0, G - Sk)
            kpos, Lk = _grid(ky0, kx0, Sk), Sk * Sk
            fk = (self.rcos[kpos].to(curr_dtype), self.rsin[kpos].to(curr_dtype))
        # spatial memories: cond frame 0 + previous num_maskmem-1 frames
        mem, mpos = [], []
        mtrack = bool(self.mem_track and S < G and vmask is None)
        if mtrack:
            assert not (self.mem_ctx or self.key_pool or self.global_ctx) and self.pos_mode == "abs"
            kps = []
        for entry, tidx in hist:
            kp = kpos
            if mtrack:
                cy_k, cx_k, ok = entry["ctr"]
                ky0 = torch.where(ok[obj], (cy_k[obj] - S / 2).round().long().clamp(0, G - S), y0)
                kx0 = torch.where(ok[obj], (cx_k[obj] - S / 2).round().long().clamp(0, G - S), x0)
                kp = _grid(ky0, kx0, S)
                kps.append(kp)
            mem.append(self._gather_mem(entry, obj, kp))
            mpe = mpe_l[None].expand(B, -1, -1) if self.pos_mode == "local" else self.mem_pe[kp]
            mpos.append(mpe + m.maskmem_tpos_enc[tidx].reshape(1, 1, -1))
        if mtrack:
            kpa = torch.cat(kps, 1)
            fk = (self.rcos[kpa].to(curr_dtype), self.rsin[kpa].to(curr_dtype))
        anc_bias, apos = None, None
        if self.anchor and not mtrack and S < G and vmask is None:
            assert not (self.mem_ctx or self.key_pool or self.global_ctx) and self.pos_mode == "abs"
            ay0 = (self._anc[0][obj] - S / 2).round().long().clamp(0, G - S)
            ax0 = (self._anc[1][obj] - S / 2).round().long().clamp(0, G - S)
            apos = _grid(ay0, ax0, S)
            mem.append(self._gather_mem(self._cond, obj, apos))
            mpos.append(self.mem_pe[apos] + m.maskmem_tpos_enc[m.num_maskmem - 1].reshape(1, 1, -1))
            M = len(hist)
            fk = tuple(torch.cat([f.repeat(1, M, 1), a_.to(curr_dtype)], 1)
                       for f, a_ in zip(fq, (self.rcos[apos], self.rsin[apos])))
            ar = torch.arange(S, device=apos.device)
            yy = (ay0[:, None] + ar[None]) - y0[:, None]
            xx = (ax0[:, None] + ar[None]) - x0[:, None]
            iny, inx = (yy >= 0) & (yy < S), (xx >= 0) & (xx < S)
            inside = (iny[:, :, None] & inx[:, None, :]).reshape(B, L)
            if sat is not None:  # prompt-frame keys at satellite positions are read with the memory frames already
                inside = inside | (apos[:, :, None] == sat[:, None, :]).any(-1)
            anc_bias = (torch.where(inside, float("-inf"), 0.0), M * Lk)
        kp_bias = 0.0
        if self.key_pool and self._pool_on and S >= self.key_pool_min and fk is None:
            Pk, Sp = self.key_pool, S // self.key_pool
            def _pool(x):  # [B, S*S, C] -> [B, Sp*Sp, C]
                C = x.shape[-1]
                xp = F.avg_pool2d(x.reshape(B, S, S, C).permute(0, 3, 1, 2).float(), Pk)
                return xp.flatten(2).transpose(1, 2).to(x.dtype)
            mem, mpos = [_pool(x) for x in mem], [_pool(x) for x in mpos]
            _, _, bc, bs = self._blocks(Pk)
            kidx = _grid(y0 // Pk, x0 // Pk, Sp, 1, G // Pk)
            fk, Lk, kp_bias = (bc[kidx].to(curr_dtype), bs[kidx].to(curr_dtype)), Sp * Sp, math.log(Pk * Pk)
        n_sp = n_sp_mem = sum(x.shape[1] for x in mem)
        kbias = None
        if self.global_ctx and self.ctx_shared:
            P = self.global_ctx
            by, bx = self.blk
            gm, gp = [], []
            for entry, tidx in hist:
                gmem = entry["mbg_blk"][None] + entry["absent"][obj][:, None, None] * self.m.no_obj_embed_spatial.float()
                gm.append(gmem)
                gp.append((self.mpe_blk + m.maskmem_tpos_enc[tidx].reshape(1, -1).float())[None].expand(B, -1, -1))
            mem.extend(x.to(curr.dtype) for x in gm)
            mpos.extend(x.to(curr.dtype) for x in gp)
            M = len(hist)
            fkk = fk if fk is not None else fq
            fk = tuple(torch.cat([f.repeat(1, M, 1), bf[None].expand(B, -1, -1).repeat(1, M, 1).to(curr_dtype)], 1)
                       for f, bf in zip(fkk, (self.blk_cos, self.blk_sin)))
            kbias = (self._blk_bias(by, bx, P, y0, x0, S).repeat(1, M), n_sp)
            n_sp = n_sp + M * by.shape[0]
        elif self.global_ctx:
            P = self.global_ctx
            by, bx = self.blk
            wy0, wx0 = (y0, x0) if not self.mem_ctx else (ky0, kx0)
            Sw = S if not self.mem_ctx else Sk
            iy0 = torch.maximum(by[None], wy0[:, None])
            iy1 = torch.minimum(by[None] + P, (wy0 + Sw)[:, None]).clamp(min=0)
            ix0 = torch.maximum(bx[None], wx0[:, None])
            ix1 = torch.minimum(bx[None] + P, (wx0 + Sw)[:, None]).clamp(min=0)
            iy1, ix1 = torch.maximum(iy1, iy0), torch.maximum(ix1, ix0)
            n_out = (P * P - (iy1 - iy0) * (ix1 - ix0)).float()  # [B, nb]
            Y0, X0 = by[None].expand_as(iy0), bx[None].expand_as(ix0)
            def out_mean(ii):
                tot = _rect_sum(ii, Y0, X0, Y0 + P, X0 + P) - _rect_sum(ii, iy0, ix0, iy1, ix1)
                return tot / n_out.clamp(min=1)[..., None]
            gpos = out_mean(self.mpe_ii)
            gm, gp = [], []
            for entry, tidx in hist:
                gmem = out_mean(entry["mbg_ii"])
                gmem = gmem + entry["absent"][obj][:, None, None] * self.m.no_obj_embed_spatial.float()
                gm.append(gmem)
                gp.append(gpos + m.maskmem_tpos_enc[tidx].reshape(1, 1, -1).float())
            mem.extend(x.to(curr.dtype) for x in gm)
            mpos.extend(x.to(curr.dtype) for x in gp)
            M = len(hist)
            fkk = fk if fk is not None else fq
            fk = tuple(torch.cat([f.repeat(1, M, 1), bf[None].expand(B, -1, -1).repeat(1, M, 1).to(curr_dtype)], 1)
                       for f, bf in zip(fkk, (self.blk_cos, self.blk_sin)))
            lb = torch.where(n_out > 0, n_out.log(), float("-inf")).repeat(1, M)
            kbias = (lb, n_sp)
            n_sp = n_sp + M * n_out.shape[1]
        if ptok is not None:  # object pointers
            mem.append(ptok.to(curr.dtype))
            mpos.append(ppos.to(curr.dtype))
        memory = torch.cat(mem, 1).to(curr.dtype)
        memory_pos = torch.cat(mpos, 1).to(curr.dtype)
        mxc, dc = (None,) * 5, (None,) * 4
        if self.mem_xctx and S < G:
            mxc = self._mem_xctx_keys(bgs, kpos, apos, None if anc_bias is None else anc_bias[0],
                                      kps if mtrack else None)
        if self.dec_ctx and S < G:
            dk, dv = bgs["dk"], bgs["dv"]
            dc = (dk, dv, dk[:, 0][:, pos], dv[:, 0][:, pos])
        if self.graphs:  # windows, global_ctx and bg_ctx (no diagnostics / pos_mode="local" / mem_ctx)
            dpe = self.dense_pe[pos]
            pe = dpe[:, :L].transpose(1, 2).reshape(B, -1, S, S)
            xpe = None if sat is None else dpe[:, L:]
            n_pad_m, n_pad_p = self._pad  # no padding and no block keys (steady state) -> no bias, flash attention
            kb = memory.new_zeros(B, memory.shape[1], dtype=torch.float32)
            if kp_bias:
                kb[:, :n_sp_mem] = kp_bias
            if kbias is not None:  # log block sizes of the global context keys, per memory frame
                lb, ns0 = kbias
                kb[:, ns0:ns0 + lb.shape[1]] = lb
                if n_pad_m:
                    kb[:, ns0:ns0 + n_pad_m * (lb.shape[1] // len(hist))] = float("-inf")
            if n_pad_m:  # padded memory frames are the first n_pad_m frames
                kb[:, :n_pad_m * Lk] = float("-inf")
            if n_pad_p:  # padded pointers are the first n_pad_p pointers
                kb[:, n_sp:n_sp + n_pad_p * (m.hidden_dim // m.mem_dim)] = float("-inf")
            if anc_bias is not None:
                kb[:, anc_bias[1]:anc_bias[1] + L] = anc_bias[0]
            use_kb = bool(n_pad_m or n_pad_p or kbias is not None or kp_bias or anc_bias is not None)
            fkk = (None, None) if fk is None else fk
            xs = xc = xsn = xb = None
            ek = ev = eki = evi = None
            if bgs is not None and self.bg_ctx and self.ctx_exact and S < G:
                ek, ev = bgs["k"], bgs["v"]
                eki, evi = ek[:, 0][:, pos], ev[:, 0][:, pos]
            elif bgs is not None and self.bg_ctx and S <= self.bg_ctx_max and S < G:  # full windows see every key already
                xl, (xc, xsn), xbb = self._bg_ctx_keys(bgs, y0, x0, S, curr_dtype)
                xs = torch.stack([x.to(curr_dtype) for x in xl])
                xb = torch.cat([xbb.new_zeros(B, L), xbb], 1).to(curr_dtype)
            if len(mix) > 2:  # boundary band at full resolution, pooled elsewhere
                assert xs is None and ek is None
                out = self._core("_edge_core")(m, curr, curr_pos, memory, memory_pos, fq[0], fq[1], n_sp, S, pe,
                                      self._crop(ft["hr1"], y0, x0, S, 2), self._crop(ft["hr0"], y0, x0, S, 4),
                                      self.sparse, self.no_mask, kb.to(curr_dtype), fkk[0], fkk[1], *mix)
                return tuple(o.clone() for o in out)
            out = self._core("_track_core")(m, curr, curr_pos, memory, memory_pos, fq[0], fq[1], n_sp, S, pe,
                                   self._crop(ft["hr1"], y0, x0, S, 2), self._crop(ft["hr0"], y0, x0, S, 4),
                                   self.sparse, self.no_mask, kb.to(curr_dtype) if use_kb else None,
                                   fkk[0], fkk[1], xs, xc, xsn, xb, ek, ev, eki, evi, 0.0, mix[0], mix[1], *mxc, *dc, xpe)
            return tuple(o.clone() for o in out)
        # memory attention (windowed, absolute positions)
        with record_function("mem_attn"):
            kms = kmc = None
            if kbias is not None:
                lb, ns0 = kbias
                kmc = torch.cat([lb.new_zeros(B, ns0), lb, lb.new_zeros(B, memory.shape[1] - ns0 - lb.shape[1])], 1)
                kmc = kmc.to(curr_dtype)
            if anc_bias is not None:
                ab = memory.new_zeros(B, memory.shape[1], dtype=torch.float32)
                ab[:, anc_bias[1]:anc_bias[1] + L] = anc_bias[0]
                kmc = ab.to(curr_dtype) if kmc is None else kmc + ab.to(curr_dtype)
            if vmask is not None:  # diagnostic: full-frame compute, attention restricted to virtual windows
                R = self.diag["restrict"]
                kms = vmask if "self" in R else None
                if "cross" in R:
                    kmc = torch.cat([vmask.repeat(1, n_sp // L),
                                     vmask.new_ones(B, memory.shape[1] - n_sp)], 1)
            ctx = None
            if bgs is not None and self.bg_ctx and self.ctx_exact and S < G:
                ctx = (bgs["k"], bgs["v"], bgs["k"][:, 0][:, pos], bgs["v"][:, 0][:, pos])
            elif bgs is not None and self.bg_ctx and S < G:
                xs, xf, xb = self._bg_ctx_keys(bgs, y0, x0, S, curr_dtype)
                ctx = (xs, xf, torch.cat([xb.new_zeros(B, L), xb], 1))
            pix = self._mem_attn(m.memory_attention, curr, curr_pos, memory, memory_pos, fq[0], fq[1], n_sp,
                                 kms, kmc, fk, ctx, xctx=None if mxc[0] is None else mxc)
            xpix = None if sat is None else pix[:, L:]
            pix = pix[:, :L].transpose(1, 2).reshape(B, -1, S, S)
        # mask decoder (multimask on tracking frames, best predicted IoU)
        dpe = dpe_l[None].expand(B, -1, -1) if self.pos_mode == "local" else self.dense_pe[pos]
        pe = dpe[:, :L].transpose(1, 2).reshape(B, -1, S, S)
        xd = (None, None) if sat is None else (xpix, dpe[:, L:])
        if self.dec_size and S > self.dec_size:  # diagnostic: decoder on the central dec_size window only
            Dd, o = self.dec_size, (S - self.dec_size) // 2
            if dc[0] is not None:
                dp = _grid(y0 + o, x0 + o, Dd)
                dc = (dk, dv, dk[:, 0][:, dp], dv[:, 0][:, dp])
            lr, ptr, sc = self._decode(m, pix[:, :, o:o + Dd, o:o + Dd].contiguous(), pe[:, :, o:o + Dd, o:o + Dd].contiguous(),
                                       self._crop(ft["hr1"], y0 + o, x0 + o, Dd, 2),
                                       self._crop(ft["hr0"], y0 + o, x0 + o, Dd, 4), self.sparse, self.no_mask, *dc)
            full = torch.full((B, 1, 4 * S, 4 * S), NO_OBJ, device=lr.device)
            full[:, :, 4 * o:4 * (o + Dd), 4 * o:4 * (o + Dd)] = lr
            return full, ptr, sc
        with record_function("decoder"):
            out = self._decode(m, pix, pe, self._crop(ft["hr1"], y0, x0, S, 2), self._crop(ft["hr0"], y0, x0, S, 4),
                               self.sparse, self.no_mask, *dc, *xd)
            return tuple(o.clone() for o in out) if self.graphs else out

    # ------------------------------------------------------------------ frame 0 (prompts, full frame = exact SAM 2)
    def _init_frame(self, ft, video_hw, points=None, masks=None, chunk=32):
        m = self.m
        H, W = video_hw
        N = len(points) if points is not None else len(masks)
        lrs, ptrs, scores = [], [], []
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            b = e - s
            pix = ft["pix"][None].expand(b, -1, -1, -1)
            hrf = [ft["hr0"][None].expand(b, -1, -1, -1), ft["hr1"][None].expand(b, -1, -1, -1)]
            if points is not None:
                pc = torch.stack([torch.as_tensor(p, dtype=torch.float32) for p in points[s:e]]).to(pix.device)
                pc = pc / torch.tensor([W, H], device=pix.device) * m.image_size
                pl = torch.ones(pc.shape[:2], dtype=torch.int32, device=pix.device)
                pin = dict(point_coords=pc, point_labels=pl)
                pixm = (ft["pix_flat"] + m.no_mem_embed.reshape(1, -1)).T.reshape(1, -1, G, G).expand(b, -1, -1, -1)
                out = m._forward_sam_heads(backbone_features=pixm, point_inputs=pin, high_res_features=hrf,
                                           multimask_output=m._use_multimask(True, pin))
            else:
                mk = masks[s:e].float()[:, None]
                mk = F.interpolate(mk, size=(m.image_size, m.image_size), mode="bilinear", align_corners=False,
                                   antialias=True) >= 0.5
                out = m._use_mask_as_output(pix, hrf, mk)
            _, _, _, lr, _, ptr, sc = out
            lrs.append(lr.float())
            ptrs.append(ptr.float())
            scores.append(sc.float())
        # the predictor encodes the prompt-frame memory from these low-res logits upsampled (propagate_in_video_preflight)
        return torch.cat(lrs), torch.cat(ptrs), torch.cat(scores)

    # ------------------------------------------------------------------ main loop
    @_scope("_encode_frame_memory")
    def _encode_frame_memory(self, ft, groups, N, cond=False):
        """groups: list of (obj, y0, x0, S, lr_R, ry0, rx0, Rs, present). Builds the frame's memory entry.
        Tracking frames whose windows all cover the grid keep every patch in full, absent objects included (their
        logits are NO_OBJ, so their patch is the all-background memory B_t, as in SAM 2.1), and encode B_t lazily."""
        full = self.full_fast and not cond and bool(groups) and all(g[3] == G for g in groups) and not self.global_ctx
        full = full and not self._frame_ps  # objects of a pooled search have no group (absent, no patch)
        dev = ft["pix"].device
        meta = torch.zeros(N, 5, dtype=torch.long, device=dev)
        absent = torch.ones(N, device=dev)
        pool, off = [], 0
        for obj, y0, x0, S, lr_R, ry0, rx0, Rs, present in groups:
            absent[obj] = (~present).float()
            o = obj
            if self.dense_mem and S < G and not full:
                patch, S = self._encode_dense(ft, lr_R, ry0, rx0, Rs), G
                y0, x0 = torch.zeros_like(y0), torch.zeros_like(x0)
            else:
                patch = self._encode_patches(ft, y0, x0, S, lr_R, ry0, rx0, Rs)
            n = len(o)
            meta[o, 0], meta[o, 1] = y0, x0
            meta[o, 2] = meta[o, 3] = S if full else present.long() * S
            meta[o, 4] = off + torch.arange(n, device=dev) * S * S
            off += n * S * S
            pool.append(patch.reshape(-1, patch.shape[-1]).to(torch.bfloat16))
        pool = torch.cat(pool) if pool else torch.zeros(0, self.m.mem_dim, device=dev, dtype=torch.bfloat16)
        if full:
            pix = dict(pix=ft["pix"])
            return _MemEntry(pool=pool, meta=meta, absent=absent, full=True, _mk_bg=lambda: self._bg_memory(pix))
        mbg = self._bg_memory(ft)
        e = _MemEntry(mbg=mbg, pool=pool, meta=meta, absent=absent)
        if self.global_ctx and self.ctx_shared:
            e["mbg_blk"] = _blockmean(mbg, self.global_ctx)
        elif self.global_ctx:
            e["mbg_ii"] = _integral(mbg.float())
        return e

    def _region(self, y0, x0, S):
        Rs = min(S + 2 * self.halo, G)
        ry0 = (y0 - (Rs - S) // 2).clamp(0, G - Rs)
        rx0 = (x0 - (Rs - S) // 2).clamp(0, G - Rs)
        return ry0, rx0, Rs

    @staticmethod
    def _boxes(lr, oy, ox):
        """Boxes [B, 4] (y0, x0, y1, x1; low-res pixels of the frame) of the positive part of logits lr [B, h, w] whose
        top-left pixel is at (oy, ox). Empty masks give an empty box at the origin."""
        fg = lr > 0
        rows, cols = fg.any(2), fg.any(1)
        ar_h = torch.arange(lr.shape[1], device=lr.device)
        ar_w = torch.arange(lr.shape[2], device=lr.device)
        big = 1 << 20
        y0, y1 = torch.where(rows, ar_h, big).amin(1), torch.where(rows, ar_h, -1).amax(1) + 1
        x0, x1 = torch.where(cols, ar_w, big).amin(1), torch.where(cols, ar_w, -1).amax(1) + 1
        b = torch.stack([y0 + oy, x0 + ox, y1 + oy, x1 + ox], 1).float()
        return torch.where((y1 > 0)[:, None], b, torch.zeros_like(b))

    @staticmethod
    def _box_iou(a, b):
        """Pairwise IoU [n, m] of boxes a [n, 4], b [m, 4] (y0, x0, y1, x1)."""
        ih = (torch.minimum(a[:, None, 2], b[None, :, 2]) - torch.maximum(a[:, None, 0], b[None, :, 0])).clamp(min=0)
        iw = (torch.minimum(a[:, None, 3], b[None, :, 3]) - torch.maximum(a[:, None, 1], b[None, :, 1])).clamp(min=0)
        inter = ih * iw
        ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
        return inter / (ar(a)[:, None] + ar(b)[None] - inter).clamp(min=1e-6)

    DUP_BOX, DUP_CAP = 0.5, 32

    def _dup_check(self, found, box, box_prev, found_prev, sc, grp_of, row_of, groups):
        """Identity check (dup_iou): object indices to mark absent in this frame. Candidates are pairs of found objects
        with box IoU >= DUP_BOX that did not coincide in the prompt frame (one host sync); their masks are compared."""
        ok = found[:, None] & found[None, :] & ~self._dup0
        pairs = torch.triu(ok & (self._box_iou(box, box) >= self.DUP_BOX), 1).nonzero().tolist()
        self.stats["dup_cand"] = self.stats.get("dup_cand", 0) + len(pairs)
        if not pairs:
            return []

        def mask_of(o):  # positive part of the region logits and its low-res origin
            g = groups[int(grp_of[o])]
            r = int(row_of[o])
            return g[4][r, 0] > 0, 4 * int(g[5][r]), 4 * int(g[6][r])

        ih = (torch.minimum(box_prev[:, 2], box[:, 2]) - torch.maximum(box_prev[:, 0], box[:, 0])).clamp(min=0)
        iw = (torch.minimum(box_prev[:, 3], box[:, 3]) - torch.maximum(box_prev[:, 1], box[:, 1])).clamp(min=0)
        ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
        own = ih * iw / (ar(box_prev) + ar(box) - ih * iw).clamp(min=1e-6)  # box of the previous frame vs present box
        own = torch.where(found_prev, own, torch.zeros_like(own)).tolist()
        scl, kill = sc.tolist(), set()
        for i, j in pairs[: self.DUP_CAP]:
            if i in kill or j in kill:
                continue
            (mi, yi, xi), (mj, yj, xj) = mask_of(i), mask_of(j)
            ya, yb = max(yi, yj), min(yi + mi.shape[0], yj + mj.shape[0])
            xa, xb = max(xi, xj), min(xi + mi.shape[1], xj + mj.shape[1])
            if ya >= yb or xa >= xb:
                continue
            inter = (mi[ya - yi:yb - yi, xa - xi:xb - xi] & mj[ya - yj:yb - yj, xa - xj:xb - xj]).sum()
            iou = float(inter / (mi.sum() + mj.sum() - inter).clamp(min=1))
            if iou < self.dup_iou:
                continue
            if abs(own[i] - own[j]) >= 0.1:
                kill.add(i if own[i] < own[j] else j)
            else:
                kill.add(i if scl[i] < scl[j] else j)
        return sorted(kill)

    SEARCH_MIN = 4

    def _win_cost(self, S):
        """Cost table entry (ms per object) of a window of class S. With satellite tokens a window smaller than the
        grid has S * S + K tokens: cost_ms["sat"][S] if measured, else the table interpolated at that token count
        (log-log between the window classes below the grid)."""
        c = self.cost_ms
        if not self.sat_tokens or S >= G:
            return c[S]
        if "sat" in c:
            return c["sat"][str(S)]
        ks = [k for k in self.all_classes if k < G]
        n = S * S + self._nsat(S)
        i = min(max(sum(k * k <= n for k in ks) - 1, 0), len(ks) - 2)
        a, b = ks[i], ks[i + 1]
        e = math.log(c[b] / c[a]) / math.log(b * b / (a * a))
        return c[a] * (n / (a * a)) ** e

    def _adapt_floor(self, S_all):
        """lat_target policy: raise every window to the largest class floor that fits the frame-time target."""
        cnt = torch.bincount(S_all, minlength=G + 1).tolist()
        cnt = {k: cnt[k] for k in self.all_classes if cnt[k]}
        c = self.cost_ms
        wc = self._win_cost
        # online calibration: scale the table by the measured / predicted frame time of earlier frames (CUDA events
        # read one frame late, so no extra sync), which adapts the policy to other GPUs and to retries and searches
        ev = self._ev
        if ev is not None and ev[1].query():
            r = ev[0].elapsed_time(ev[1]) / ev[2]
            self.stats.setdefault("calib", []).append((ev[0].elapsed_time(ev[1]), ev[3]))  # measured, predicted
            r = min(max(r, self._scale / 1.5), self._scale * 1.5)  # damp compile / graph-capture spikes
            self._scale = min(3.0, max(0.3, 0.8 * self._scale + 0.2 * r))
            self._ev = None
        f, pred, fits = self.all_classes[0], None, False
        best = None
        pool = self.pool_tokens
        self._psearch = None

        def cw(k, cand):  # cost per object of a window of class k under floor cand
            s_ = max(cand, k)
            if pool and cand < G and s_ >= self.pool_min:
                return c["pooled"] if "pooled" in c else 1.5 * c[pool]
            return wc(s_)
        # with pooling, floors stop below pool_min (small objects keep full resolution) or cover the whole grid
        cands = [k for k in self.all_classes if not pool or k < self.pool_min or k >= G]
        for cand in sorted(cands, reverse=True):
            # frames whose windows all cover the grid skip the shared pass (cost table key "fixed_full")
            full = cand >= G or all(k >= G for k in cnt)
            pred = c["fixed_full" if full and "fixed_full" in c else "fixed"] + sum(n * cw(k, cand) for k, n in cnt.items())
            if best is None or pred < best[1]:
                best = (cand, pred)
            if self._scale * pred <= self.lat_target:
                f, fits = cand, True
                break
        if not fits and "fixed_full" in c:  # no floor meets the target: take the fastest predicted floor
            f, pred = best
        if self.floor_fixed:
            f = self.floor_fixed
            pred = c["fixed"] + sum(n * cw(k, f) for k, n in cnt.items())
        if self.key_pool:  # last resort: pooled memory keys for large windows (cost of those windows ~ / 2.5)
            self._pool_on = not fits
            if self._pool_on:
                pred = c["fixed"] + sum(n * c[max(f, k)] / (2.5 if max(f, k) >= self.key_pool_min else 1)
                                        for k, n in cnt.items())
        S_all = S_all.clamp(min=f)
        lost = getattr(self, "_lost", None)
        if self.search_budget < 0 and lost is not None and len(lost) and f < G:
            # lost objects: as many full-grid searches as the remaining budget allows (round robin), at least
            # SEARCH_MIN searches with a window of at least lost_size
            n = len(lost)
            spare = self.lat_target / self._scale - pred
            k_full = min(n, max(self.search_full_min, int(spare // max(c[G] - wc(f), 1e-6))))
            smin = self.SEARCH_MIN if self.search_min is None else (self.search_min or n)
            order = (torch.arange(n, device=lost.device) + self._lost_t * max(k_full, smin)) % n
            if self.policy_v2:
                lf = getattr(self, "_last_full", None)
                if lf is None or len(lf) != len(S_all):
                    lf = self._last_full = torch.full((len(S_all),), -1, dtype=torch.long, device=lost.device)
                order = torch.argsort(lf[lost], stable=True)
                lf[lost[order[:k_full]]] = self._lost_t
            self.stats["search_full"] = self.stats.get("search_full", 0) + k_full
            self.stats["lost"] = self.stats.get("lost", 0) + n
            if k_full:
                S_all[lost[order[:k_full]]] = G
                pred = pred + k_full * (c[G] - wc(f))
            k_min = min(n, smin) - k_full
            if self.search_pool:  # every other absent object: pooled search of the whole frame
                rest = lost[order[k_full:]]
                self._psearch = torch.zeros(len(S_all), dtype=torch.bool, device=S_all.device)
                self._psearch[rest] = True
                pred = pred + len(rest) * (c[G // self.search_pool] - c[f])
            elif k_min > 0 and self.lost_size_cfg > f:
                S_all[lost[order[k_full:k_full + k_min]]] = self.lost_size_cfg
                pred = pred + k_min * (wc(self.lost_size_cfg) - wc(f))
            self._lost = None
        self._pred = pred
        self._pred_sc = float(self._scale * pred)
        self.stats.setdefault("pred_ms", []).append(self._pred_sc)
        self._floor_cur = f
        self.stats.setdefault("floor", []).append(f)
        return S_all

    def _retry_work(self, retry, canvas, where_out):
        """Batches for objects whose mask touched their window border: window of at least twice the size, centred on
        the mask. At most edge_retry objects per frame. Their output canvas is cleared first."""
        obj = torch.cat([o[t] for o, t, _, _, _ in retry])
        if len(obj) == 0:  # one host sync per frame
            return []
        cy = torch.cat([a[t] for _, t, a, _, _ in retry])
        cx = torch.cat([b[t] for _, t, _, b, _ in retry])
        S0 = torch.cat([torch.full((int(t.sum()),), S, device=obj.device) for _, t, _, _, S in retry])
        ol = obj.tolist()
        # padding repeats objects; the cap applies only when edge retries are on (confirmation and recheck use this too)
        if self.policy_v2:  # one entry per object: the largest requested window (confirmation over edge retry)
            best = {}
            for k, (o, s0) in enumerate(zip(ol, S0.tolist())):
                if o not in best or s0 > best[o][0]:
                    best[o] = (s0, k)
            keep = sorted(k for _, k in best.values())[: self.edge_retry or None]
        else:
            keep = sorted({o: k for k, o in enumerate(ol)}.values())[: self.edge_retry or None]
        keep_t = torch.tensor(keep, device=obj.device, dtype=torch.long)
        obj, cy, cx, S0 = obj[keep_t], cy[keep_t], cx[keep_t], S0[keep_t]
        cls = torch.tensor(self.all_classes, device=obj.device)
        S2 = cls[torch.searchsorted(cls, (2 * S0).clamp(max=G).contiguous())]
        y0, x0 = self._place(cy, cx, S2)
        ol = obj.tolist()
        outs = [k for k, o in enumerate(ol) if o in where_out]
        if outs:
            canvas[torch.tensor([where_out[ol[k]] for k in outs], device=obj.device)] = NO_OBJ
        self.stats["retries"] = self.stats.get("retries", 0) + len(ol)
        return [(S, obj[idx], [ol[i] for i in lst], y0[idx], x0[idx]) for S, idx, lst in self._batches(S2)]

    # attention kernels (flash and memory-efficient scaled-dot-product attention, RTX 4090): the time of a call is linear
    # in its queries up to Q_LIN and then grows in steps of 8192 queries (profiling: runs/dev_dense/prof_attn2.py)
    Q_LIN = 16384

    def _buckets(self, S):
        """Batch sizes (objects) of windows with satellite tokens, ascending: the powers of two and the largest count
        whose queries stay in the linear range of the attention kernels. Batches are padded to one of these sizes by
        repeating their last object."""
        L = S * S + self._nsat(S)
        top = max(1, self.Q_LIN // L)
        return sorted({1 << i for i in range(20) if (1 << i) <= top} | {top})

    Q_BATCH = 4096  # fixed cost of a batch in queries (gathers, kernel launches and graph replay; runs/dev_dense/prof_sat.py)

    def _sat_split(self, n, S):
        """Sizes (all from _buckets) of the batches that hold n same-size windows with satellite tokens, padding
        included: full largest batches, then the cheaper of padding the rest to the next size and splitting off the
        largest size that it fills, with a batch of b objects counted as Q_BATCH + b * tokens queries."""
        bk = self._buckets(S)
        L = S * S + self._nsat(S)

        def best(r):
            if r <= 0:
                return 0, []
            dn = max(b for b in bk if b <= r)
            c, rest = best(r - dn)
            c, out = self.Q_BATCH + dn * L + c, [dn] + rest
            up = next((b for b in bk if b >= r), None)
            return (self.Q_BATCH + up * L, [up]) if up is not None and self.Q_BATCH + up * L < c else (c, out)

        return [bk[-1]] * (n // bk[-1]) + best(n % bk[-1])[1]

    def _batches(self, S_all):
        """Groups of same-size windows (one host sync per frame). Yields (S, obj idx on device, obj idx list)."""
        Sl = S_all.tolist()
        by = {}
        for i, S in enumerate(Sl):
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
                if self.graphs:  # pad to a power-of-two bucket by repeating the last object (identical results)
                    b = 1 << (len(lst) - 1).bit_length()
                    lst = lst + [lst[-1]] * (min(b, max(cb, len(lst))) - len(lst))
                yield S, torch.tensor(lst, device=S_all.device), lst

    def track(self, images, video_hw, points=None, masks=None, out_idx=None):
        """images: [T, 3, 1024, 1024] (any device). points: list (per object) of [[x, y], ...] in video pixels, or
        masks: [N, H, W] bool. out_idx: indices of objects whose logits are yielded (default all).
        Yields (t, logits [n_out, 1, 256, 256])."""
        m = self.m
        dev = m.no_mem_embed.device
        # CUDA graphs captured on an earlier video are dropped: replaying them on a new video drifts from the
        # one-video-per-process results of the paper (MOSE1K 006 after 000: J&F 45.6 instead of 72.7). Graphs are
        # recaptured within the first frames, which costs milliseconds per input signature.
        _GraphFn.clear_all()
        T = len(images)
        N = len(points) if points is not None else len(masks)
        out_idx = torch.arange(N, device=dev) if out_idx is None else torch.as_tensor(out_idx, device=dev)
        n_mem = m.num_maskmem
        where_out = {int(o): k for k, o in enumerate(out_idx.tolist())}
        n_ptr = min(T, m.max_obj_ptrs_in_encoder)
        self.stats = dict(tokens=[], sizes=[])
        self.classes, self.lost_size = self.all_classes, self.lost_size_cfg
        if self.policy_v2:  # absent objects of the previous video must not reach this video's first window choice
            self._lost, self._last_full = None, None
        if self.full_tokens and N * G * G <= self.full_tokens:
            self.classes, self.lost_size = [G], G
            self.stats["min_class"] = G
        elif self.token_budget:
            ok = [c for c in self.all_classes if N * c * c <= self.token_budget]
            smin = max(ok) if ok else self.all_classes[0]
            smin = max([c for c in self.all_classes if c <= min(smin, self.budget_cap)] or [self.all_classes[0]])
            self.classes = [c for c in self.all_classes if c >= smin]
            self.stats["min_class"] = smin

        ft = self._frame_feats(images[0].to(dev).float())
        lr0, ptr0, sc0 = self._init_frame(ft, video_hw, points, masks)  # [N,1,256,256]
        # presence is the object score alone, as in SAM 2.1; an object scored present whose low-res mask is empty (a
        # few-pixel target) is placed at its largest logit
        present = sc0[:, 0] > 0
        lrw = lr0[:, 0]
        emp = ~(lrw > 0).flatten(1).any(1)
        lrw = torch.where(emp[:, None, None], lrw - lrw.amax((1, 2), keepdim=True) + 1e-3, lrw)
        cy, cx, S_all, _ = self._window_from_logits(lrw, 0, 0, present)
        ctr = (torch.where(present, cy, G / 2), torch.where(present, cx, G / 2))
        S_all = torch.where(present, S_all, torch.full_like(S_all, self.lost_size))
        if self.lat_target:
            S_all = self._adapt_floor(S_all)
        y0, x0 = self._place(ctr[0], ctr[1], S_all)
        if self.diag:
            vcy, vcx, vS, _ = self._virtual(lr0[:, 0], present)
            vctr = (torch.where(present, vcy, G / 2), torch.where(present, vcx, G / 2))
        groups = []
        for S, obj, _ in self._batches(S_all):
            ry0, rx0, Rs = self._region(y0[obj], x0[obj], S)
            lr_R = torch.stack([lr0[o, :, 4 * a:4 * (a + Rs), 4 * b:4 * (b + Rs)]
                                for o, a, b in zip(obj.tolist(), ry0.tolist(), rx0.tolist())])
            groups.append((obj, y0[obj], x0[obj], S, lr_R, ry0, rx0, Rs, present[obj]))
        cond = self._encode_frame_memory(ft, groups, N, cond=True)
        self._cond, self._anc = cond, (ctr[0].clone(), ctr[1].clone())
        cond["ctr"] = (ctr[0].clone(), ctr[1].clone(), present.clone())  # where each object is in this frame (mem_track)
        self._edge_tok = None
        if self._band_frac:  # mean share of band tokens in boundary-band windows of the previous video
            print(f"[edge] band_frac={sum(self._band_frac) / len(self._band_frac):.3f} calls={len(self._band_frac)}",
                  file=sys.stderr, flush=True)
            self._band_frac = []
        mems = {}  # frame -> entry (non-cond)
        ptrs = {0: ptr0}
        yield 0, lr0[out_idx]
        del lr0

        shrink_cnt = torch.zeros(N, dtype=torch.long, device=dev)
        sc_ema = torch.full((N,), float("nan"), device=dev)
        doubt_cnt = torch.zeros(N, dtype=torch.long, device=dev)
        doubt_S = torch.full((N,), G, dtype=torch.long, device=dev)
        # objects that trigger each rule per frame (confirm, edge retry, recheck), summed on the device
        trig_n = torch.zeros(3, dtype=torch.long, device=dev)
        self.stats["trig"] = trig_n
        self._lost = None
        self._last_full = None
        self._frame_ps = False
        if self.dup_iou:  # pairs whose boxes already coincide in the prompt frame (nested or repeated prompts) are exempt
            box_prev = torch.where(present[:, None], self._boxes(lrw, 0, 0), torch.zeros(N, 4, device=dev))
            self._dup0 = self._box_iou(box_prev, box_prev) >= self.DUP_BOX
            grp_of = torch.zeros(N, dtype=torch.long, device=dev)
            row_of = torch.zeros(N, dtype=torch.long, device=dev)
        lost_prev = ~present
        age = torch.where(present, 0, 1).to(dev)  # frames since an object was last found
        oid = torch.arange(N, device=dev)
        pf = _Prefetcher(images, dev)
        pf.request(1)
        for t in range(1, T):
            img = pf.get(t)
            if self.lat_target and self.calibrate and self._ev is None and self._pred:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev0.record()
            else:
                ev0 = None
            if self.graphs:
                torch.compiler.cudagraph_mark_step_begin()
            if t + 1 < T:
                pf.request(t + 1)
            ft = self._frame_feats(img)
            hist = [(cond, n_mem - 1)] + [(mems[t - r], r - 1) for r in range(n_mem - 1, 0, -1) if t - r >= 1]
            ptr_hist = [(t, ptrs[0])] + [(d, ptrs[t - d]) for d in range(1, n_ptr) if t - d >= 1]
            # shared context only serves windows smaller than the grid (retries only enlarge windows)
            bgs = self._bg_states(ft, hist) if (self.bg_ctx or self.dec_ctx or self.mem_xctx) and int(S_all.min()) < G else None
            self._n_hist = len(hist)
            if self.graphs:
                # the first frames have fewer memory frames and pointers than the steady state. Padding them to a
                # fixed shape needs a -inf key mask, which moves attention off the flash kernel; instead these frames
                # run the compiled cores without CUDA graphs on their own (unpadded) shapes
                self._warm = self.warm_eager and (len(hist) < n_mem or len(ptr_hist) < n_ptr)
                self._pad = (0, 0) if self.warm_eager else (n_mem - len(hist), n_ptr - len(ptr_hist))
                hist = [hist[0]] * self._pad[0] + hist
                ptr_hist = [ptr_hist[0]] * self._pad[1] + ptr_hist
            canvas = torch.full((len(out_idx), 1, 4 * G, 4 * G), NO_OBJ, device=dev)
            ptr_t = torch.empty(N, m.hidden_dim, device=dev)
            groups = []
            new_cy, new_cx = ctr[0].clone(), ctr[1].clone()
            new_S = S_all.clone()
            found = torch.ones(N, dtype=torch.bool, device=dev)
            if self.dup_iou:
                box_t, sc_all = box_prev.clone(), torch.zeros(N, device=dev)
            if getattr(self, "trace", None) is not None:
                sc_t, win_t = torch.zeros(N, device=dev), torch.zeros(N, dtype=torch.long, device=dev)
            tokens = 0
            # pooled searches (search_pool) are batched under the pseudo-size -(G / P), their token count per side
            ps = self._psearch if self.search_pool else None
            self._frame_ps = ps is not None
            S_b = S_all if ps is None else torch.where(ps, -(G // self.search_pool), S_all)
            work = [(S, obj, olist, y0[obj], x0[obj]) for S, obj, olist in self._batches(S_b)]
            n_first, retry = len(work), []
            trig = torch.zeros(3, N, dtype=torch.long, device=dev)
            if self.shrink_delay and self.retry_shrink:
                shrink_prev = shrink_cnt.clone()
            wi = 0
            while wi < len(work):
                S, obj, olist, yb, xb = work[wi]
                wi += 1
                if S < 0:  # pooled search: nominates objects for the full-grid confirmation, writes nothing itself
                    Tp, S = -S, G
                    z = torch.zeros_like(yb)
                    lr, ptr, sc = self._step_batch(ft, t, obj, z, z, G, hist, ptr_hist, T, None, None, self.search_pool)
                    if self.onestep:
                        self._onestep_cmp(ft, t, obj, lr, sc, z, z, G, hist, ptr_hist, T)
                    tokens += len(obj) * Tp * Tp
                    cyb, cxb, _, _ = self._window_from_logits(lr[:, 0], 0, 0, sc[:, 0] > 0)
                    has = sc[:, 0] > -self.search_pool_thr  # the confirmation covers the grid: no position needed
                    ptr_t[obj] = m.no_obj_ptr.float().expand(len(obj), -1)
                    found[obj] = False
                    if getattr(self, "trace", None) is not None:
                        sc_t[obj] = sc[:, 0].float()
                        win_t[obj] = -Tp
                    retry.append((obj, has, cyb, cxb, G))
                    trig[0].scatter_reduce_(0, obj, has.long(), "amax")
                    self.stats["psearch"] = self.stats.get("psearch", 0) + len(set(olist))
                    if wi == n_first and retry:
                        work += self._retry_work(retry, canvas, where_out)
                    continue
                vm = self._vmask(vctr[0][obj], vctr[1][obj], vS[obj]) if self.diag else None
                lr, ptr, sc = self._step_batch(ft, t, obj, yb, xb, S, hist, ptr_hist, T, vm, bgs)
                if self.onestep == "out" and wi <= n_first and S < G:  # diagnostic on the output objects only
                    sel = [k for k, o in enumerate(olist) if o in where_out]
                    if sel:
                        sel = torch.tensor(sel, device=dev)
                        self._onestep_cmp(ft, t, obj[sel], lr[sel], sc[sel], yb[sel], xb[sel], S, hist, ptr_hist, T,
                                          sel=sel)
                        if _ORACLE and bgs is not None:
                            self._oracle_cmp(ft, t, obj[sel], lr[sel], sc[sel], yb[sel], xb[sel], S, hist, ptr_hist, T, bgs)
                elif self.onestep and wi <= n_first and S < G:
                    self._onestep_cmp(ft, t, obj, lr, sc, yb, xb, S, hist, ptr_hist, T)
                if self.diag:
                    if "out" in self.diag["restrict"]:
                        vm4 = vm.view(-1, G, G).repeat_interleave(4, 1).repeat_interleave(4, 2)[:, None]
                        lr = torch.where(vm4, lr, NO_OBJ)
                    pv = sc[:, 0] > 0
                    a, b_, c_, h_ = self._virtual(lr[:, 0], pv)
                    vctr[0][obj] = torch.where(h_, a, vctr[0][obj])
                    vctr[1][obj] = torch.where(h_, b_, vctr[1][obj])
                    vS[obj] = c_
                tokens += len(obj) * (S * S + (self._nsat(S) if S < G and bgs is not None else 0))
                ptr_t[obj] = ptr
                present = (sc[:, 0] > 0)
                # memory region logits: window logits pasted on a background canvas
                ry0, rx0, Rs = self._region(yb, xb, S)
                lr_R = torch.full((len(obj), 1, 4 * Rs, 4 * Rs), NO_OBJ, device=dev)
                if Rs == S:
                    lr_R = lr
                else:
                    li = _grid(yb - ry0, xb - rx0, S, 4, Rs)
                    lr_R.view(len(obj), -1).scatter_(1, li, lr.view(len(obj), -1))
                groups.append((obj, yb, xb, S, lr_R, ry0, rx0, Rs, present))
                # outputs
                sel = [k for k, o in enumerate(olist) if o in where_out]
                if sel:
                    wo = torch.tensor([where_out[olist[k]] for k in sel], device=dev)
                    sel = torch.tensor(sel, device=dev)
                    gi = _grid(yb[sel], xb[sel], S, 4, G)
                    canvas.view(len(out_idx), -1)[wo[:, None], gi] = lr[sel].view(len(sel), -1)
                # next window
                cyb, cxb, Sb, has = self._window_from_logits(lr[:, 0], 4 * yb, 4 * xb, present)
                if self.shrink_delay:
                    # retry_shrink="full": only full-grid retries (doubt, confirm); edge retries keep their hold
                    rs = self.retry_shrink and wi > n_first and (self.retry_shrink is True or S >= G)
                    Sr = S_all[obj] if rs else torch.full_like(Sb, S)
                    if rs:  # undo the first pass's update of the shrink counter
                        shrink_cnt[obj] = shrink_prev[obj]
                    smaller = has & (Sb < Sr)
                    shrink_cnt[obj] = torch.where(smaller, shrink_cnt[obj] + 1, 0)
                    hold = smaller & (shrink_cnt[obj] < self.shrink_delay)
                    Sb = torch.where(hold, Sr, Sb)
                    shrink_cnt[obj] = torch.where(hold, shrink_cnt[obj], 0)
                new_cy[obj] = torch.where(has, cyb, ctr[0][obj])
                new_cx[obj] = torch.where(has, cxb, ctr[1][obj])
                new_S[obj] = Sb
                found[obj] = has
                if self.dup_iou:
                    box_t[obj] = self._boxes(lr[:, 0], 4 * yb, 4 * xb)
                    sc_all[obj] = sc[:, 0].float()
                    grp_of[obj] = len(groups) - 1
                    row_of[obj] = torch.arange(len(obj), device=dev)
                if getattr(self, "trace", None) is not None:  # debugging: object score (retries overwrite)
                    sc_t[obj] = sc[:, 0].float()
                    win_t[obj] = S
                if self.confirm and not self.diag and wi <= n_first and S < G:
                    retry.append((obj, has & lost_prev[obj], cyb, cxb, G))
                    trig[0].scatter_reduce_(0, obj, (has & lost_prev[obj]).long(), "amax")
                if self.doubt_ratio and not self.diag and wi <= n_first:
                    s_, e_ = sc[:, 0].float(), sc_ema[obj]
                    doubt = (s_ > 0) & ~torch.isnan(e_) & (s_ < torch.clamp(self.doubt_ratio * e_, max=self.doubt_abs))
                    sc_ema[obj] = torch.where(torch.isnan(e_), s_, torch.where(doubt | (s_ <= 0), e_, 0.7 * e_ + 0.3 * s_))
                    doubt_cnt[obj] = torch.where(doubt, self.doubt_hold, doubt_cnt[obj])
                    if not self.doubt_full:
                        cls_ = torch.tensor(self.all_classes, device=dev)
                        S2_ = cls_[torch.searchsorted(cls_, torch.full_like(obj, min(2 * S, G)))]
                        doubt_S[obj] = torch.where(doubt, S2_, doubt_S[obj])
                if self.edge_retry and not self.diag and wi <= n_first and S < G:
                    # mask touches a window side that is not the image border: the object may extend or have moved
                    # beyond the window, so it is tracked again in this frame with a larger window (results override)
                    fg = lr[:, 0] > 0
                    touch = ((fg[:, :2].flatten(1).any(1) & (yb > 0)) | (fg[:, -2:].flatten(1).any(1) & (yb + S < G))
                             | (fg[:, :, :2].flatten(1).any(1) & (xb > 0))
                             | (fg[:, :, -2:].flatten(1).any(1) & (xb + S < G))) & has
                    retry.append((obj, touch, cyb, cxb, S))
                    trig[1].scatter_reduce_(0, obj, touch.long(), "amax")
                if self.doubt_ratio and not self.diag and wi <= n_first and S < G:  # after edge retries: G wins
                    retry.append((obj, doubt, cyb, cxb, G if self.doubt_full else S))
                    trig[2].scatter_reduce_(0, obj, doubt.long(), "amax")
                if wi == n_first and retry:
                    work += self._retry_work(retry, canvas, where_out)
            trig_n += trig.sum(1)
            if self.dup_iou:
                kill = self._dup_check(found, box_t, box_prev, ~lost_prev, sc_all, grp_of, row_of, groups) \
                    if self._floor_cur < G else []
                for o in kill:  # the newcomer of a conflict is absent in this frame: output, pointer and memory
                    g = groups[int(grp_of[o])]
                    rows = g[0] == o
                    g[8][rows] = False
                    g[4][rows] = NO_OBJ
                    if o in where_out:
                        canvas[where_out[o]] = NO_OBJ
                if kill:
                    k = torch.tensor(kill, device=dev)
                    found[k] = False
                    ptr_t[k] = m.no_obj_ptr.float().expand(len(kill), -1)
                    new_cy[k], new_cx[k] = ctr[0][k], ctr[1][k]
                    self.stats["dup"] = self.stats.get("dup", 0) + len(kill)
                box_prev = torch.where(found[:, None], box_t, box_prev)
            mems[t] = self._encode_frame_memory(ft, groups, N)
            mems[t]["ctr"] = (new_cy, new_cx, found)
            if self.pool_dec in ("edge", "edge_sparse"):
                self._edge_tok = self._edge_map(groups, N, dev)
            ptrs[t] = ptr_t
            lost_prev = ~found
            mems.pop(t - (n_mem - 1), None)
            if t - (n_ptr - 1) >= 1:
                ptrs.pop(t - (n_ptr - 1), None)
            # bytes of the stored memory (prompt frame + recent frames), metadata only (no sync)
            self.stats.setdefault("mem_bytes", []).append(sum(
                v.numel() * v.element_size() for e in [cond, *mems.values()] for v in e.values() if torch.is_tensor(v)))
            if self.backoff:
                age = torch.where(found, 0, age + 1)
                lost = ~found
                per = torch.pow(2, torch.floor(torch.log2(age.clamp(min=1).float()))).long().clamp(max=self.backoff)
                srch = lost & ((t + 1 + oid) % per == 0)
                if self.search_cap and int(srch.sum()) > self.search_cap:
                    cand = srch.nonzero()[:, 0]
                    keep = cand[torch.argsort(age[cand])[:self.search_cap]]
                    srch = torch.zeros_like(srch)
                    srch[keep] = True
                new_S = torch.where(srch, G, torch.where(lost, self.classes[0], new_S))
            elif self.search_budget < 0:  # adaptive: _adapt_floor gives lost objects full-grid searches the budget allows
                self._lost = (~found).nonzero()[:, 0]
                self._lost_t = t
                new_S[self._lost] = self.classes[0]
            elif self.search_budget:
                lost = (~found).nonzero()[:, 0]
                if len(lost) > self.search_budget:
                    k = self.search_budget
                    st = (t * k) % len(lost)
                    keep = torch.ones(len(lost), dtype=torch.bool, device=dev)
                    keep[(torch.arange(k, device=dev) + st) % len(lost)] = False
                    new_S[lost[keep]] = self.classes[0]
            ctr, S_all = (new_cy, new_cx), new_S
            if ev0 is not None:
                ev1 = torch.cuda.Event(enable_timing=True)
                ev1.record()
                self._ev = (ev0, ev1, self._pred, getattr(self, "_pred_sc", None))
            if self.lat_target:
                S_all = self._adapt_floor(S_all)
            if self.doubt_ratio:  # doubted objects keep full-grid windows for doubt_hold frames
                S_all = torch.where(doubt_cnt > 0, torch.maximum(S_all, doubt_S), S_all)
                doubt_cnt = (doubt_cnt - 1).clamp(min=0)
            y0, x0 = self._place(ctr[0], ctr[1], S_all)
            if getattr(self, "trace", None) is not None:  # debugging: per-frame window of every object
                self.trace.append(dict(t=t, S=S_all.cpu(), cy=ctr[0].cpu(), cx=ctr[1].cpu(), found=found.cpu(),
                                       score=sc_t.cpu(), S_run=win_t.cpu()))
            self.stats["tokens"].append(tokens)
            self.stats["sizes"].append(torch.bincount(S_all, minlength=G + 1)[self.classes].tolist())
            yield t, canvas
