"""ExactAttention vs FlashInfer / FlashAttention at serving shapes, on one NVIDIA GPU.

Workloads (bf16, d = d_v = 128, GQA like Qwen3-0.6B: 16 query heads over 8 KV heads):

  decode   B sequences, 1 new token each, n cached keys per sequence
  verify   B sequences, T draft tokens each (chain), causal among the drafts, n keys in total

Backends, each in its natural layout, all from the same random data:

  flashinfer   BatchDecodeWithPagedKVCacheWrapper (decode) / BatchPrefillWithPagedKVCacheWrapper
               (verify, causal), page size 16, NHD
  fa2-sdpa     torch SDPA forced to the FLASH_ATTENTION backend (FlashAttention-2 inside PyTorch);
               decode only (SDPA's is_causal is top-left aligned, wrong for verify)
  flash_attn   flash_attn_with_kvcache, if the flash-attn package is installed
  exact-*      ExactAttention Triton kernels, one segment per (sequence, KV head), the GQA
               group's query heads (x T drafts) as rows. int64 = windowed CUDA-core path;
               tc = int8 tensor-core scores; tcpv = tensor-core scores and P·V. q is sliced
               inside the kernel; K/V slicing is done once, as at cache write. Each exact mode
               is timed over several tile configs (channel block x warps); the table shows the
               best, its config and the split kernel's registers/spills. The spec makes the
               output independent of the tiling, so every config must give the same bits, and
               the benchmark checks that. Uncertified rows are counted, not recomputed (they
               would go to the exact path).

Timing: each backend's step is captured in a CUDA graph when possible (as serving engines run
decode) and replayed; otherwise eager. Mean of up to --iters runs after warmup (fewer for slow
steps, about half a second's worth, at least 3), CUDA events, warm L2.
`GB/s` counts only the bf16 K and V bytes every backend must read.

    python scripts/bench_vs_flashinfer.py --out results/bench_vs_flashinfer_<gpu>.md
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import traceback

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from exactattn import default_alpha  # noqa: E402
from exactattn.triton_kernels import _LAST_DEBUG, default_splits, launch, tc_slices_device, tc_v_slices_device  # noqa: E402

HQ, HKV, D = 16, 8, 128
DEV = os.environ.get("EA_BENCH_DEVICE", "cuda")   # "cpu" + TRITON_INTERPRET=1 for a smoke test
PAGE = 16
# (block_dv, num_warps, block_m, exp2, block_n, sq, regs) per exact mode. block_dv = 128 computes
# each score once per row block instead of once per channel block, at the price of larger P·V
# accumulators. block_m None is launch's default (the segment's rows, at most 16: digit-packed
# MMAs, DESIGN D14); 16 is the old padded layout. exp2 "int" is integer exp2 (DESIGN D15), "f64"
# the old float64 one. block_n is the key tile: tensor-core P·V takes 64 (DESIGN D18), 32 is the
# old one. sq is q's digit count: 4 (D18), 3 the old one. regs 128 caps the split kernel's
# registers (with pipelining depth 1, so two 8-warp programs fit an SM; DESIGN D21); None is
# Triton's choice (255); "s1" is pipelining depth 1 at 255 registers (half the shared memory, so
# more L1 for spills), all diagnostics (DESIGN D25, D26). The KV split count is launch's default,
# balanced splits (D40); "old" is the count before D40 (about four programs per SM), "h" half of
# that and "x2" twice it;
# "d" defers the windowed score recompute to tier 2 (which reruns the whole row), "ds" defers it
# with tier 2 rerunning only the deferred splits, and "dsx2" is "ds" at twice the splits (D28);
# "w" recomputes every uncertified tile whole instead of by key column (D30).
# An "l0" suffix runs 16-row blocks with the key loop before DESIGN D41 (launch(lean=False)).
# A "ps" suffix skips all-zero digit planes in 16-row blocks too (launch(plane_skip=True), D35;
# DESIGN D42). An "f0" suffix runs the lean loop with per-tile anchors, before DESIGN D43
# (launch(fixed_anchor=False)): depth 2 without plane skipping, run 1141's 16-row default. Since
# D43, 16-row blocks default to depth 1 with plane skipping; "s2" runs them at depth 2.
# Dropped as settled: r128, q3, 32-key tiles, padded 32/4 rows, s1l0, p3, pn, old and 16 warps
# per program (D42).
# A "p0" suffix turns tier 1's L2 prefetch off, "pm" keeps only its per-key words, "pn" leaves out
# the program-start hints, "p3" forces them all (D38, D39), and "pd1"/"pd3" use distance 1 or 3.
# An "x0" suffix redoes a whole tile in float64 exp2 when integer exp2 leaves a weight risky,
# as before DESIGN D45 (launch(exp2_cols=0)); the default redoes just the risky key columns in
# 16-row blocks (verify) and whole tiles in decode blocks (run 1145).
# The last configs are A/Bs, and cross-checks that none of these choices can change bits.
CONFIGS = {"int64": [(32, 4, None, "int", 16, 4, None), (32, 4, None, "f64", 16, 4, None)],
           "tc": [(32, 4, None, "int", 16, 4, None), (64, 8, None, "int", 16, 4, None),
                  (64, 8, None, "int", 16, 3, None), (32, 4, 16, "int", 16, 4, None),
                  (32, 4, None, "f64", 16, 4, None)],
           "tcpv": [(64, 8, None, "int", 64, 4, None), (128, 8, None, "int", 64, 4, None),
                    (128, 8, None, "int", 64, 4, "s1"), (128, 8, None, "int", 64, 4, "x2"),
                    (128, 8, None, "int", 64, 4, "s2"),
                    (128, 8, None, "int", 64, 4, "f0"), (128, 8, None, "int", 64, 4, "s1f0"),
                    (128, 8, None, "int", 64, 4, "w"), (128, 8, None, "int", 64, 4, "p0"),
                    (128, 8, None, "int", 64, 4, "l0"), (128, 8, None, "int", 64, 4, "x0")]}


def time_step(fn, iters: int, warmup: int = 3):
    """Mean ms per call; tries a CUDA graph first. Returns (ms, 'graph' | 'eager')."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    mode = "eager"
    run = fn
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        g.replay()
        torch.cuda.synchronize()
        run, mode = g.replay, "graph"
    except Exception:  # noqa: BLE001 - any capture failure means eager timing
        torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    run()
    en.record()
    torch.cuda.synchronize()
    iters = int(max(3, min(iters, 500.0 / max(st.elapsed_time(en), 1e-3))))
    st.record()
    for _ in range(iters):
        run()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters, mode


class Case:
    def __init__(self, B: int, n: int, T: int, seed: int = 0):
        self.B, self.n, self.T = B, n, T
        g = torch.Generator(device=DEV).manual_seed(seed)
        dev = DEV
        # Canonical data: K/V (B, HKV, n, D), new-token queries (B, T, HQ, D).
        self.k = torch.randn((B, HKV, n, D), generator=g, device=dev).to(torch.bfloat16)
        self.v = torch.randn((B, HKV, n, D), generator=g, device=dev).to(torch.bfloat16)
        self.q = torch.randn((B, T, HQ, D), generator=g, device=dev).to(torch.bfloat16)
        self.kv_bytes = 2 * B * HKV * n * D * 2

    # ---------------- FlashInfer ----------------
    def flashinfer(self):
        import flashinfer

        B, n, T = self.B, self.n, self.T
        npg = -(-n // PAGE)
        # NHD paged cache: (pages, 2, PAGE, HKV, D), each sequence's pages contiguous.
        kv = torch.zeros((B * npg, 2, PAGE, HKV, D), dtype=torch.bfloat16, device=DEV)
        kk = torch.zeros((B, npg * PAGE, HKV, D), dtype=torch.bfloat16, device=DEV)
        vv = torch.zeros_like(kk)
        kk[:, :n] = self.k.transpose(1, 2)
        vv[:, :n] = self.v.transpose(1, 2)
        kv[:, 0] = kk.reshape(B * npg, PAGE, HKV, D)
        kv[:, 1] = vv.reshape(B * npg, PAGE, HKV, D)
        i32 = dict(dtype=torch.int32, device=DEV)
        indptr = torch.arange(0, B + 1, **i32) * npg
        indices = torch.arange(0, B * npg, **i32)
        last = torch.full((B,), n - (npg - 1) * PAGE, **i32)
        ws = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=DEV)
        if T == 1:
            w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
            w.plan(indptr, indices, last, HQ, HKV, D, PAGE, pos_encoding_mode="NONE",
                   q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
            q = self.q[:, 0].contiguous()                                  # (B, HQ, D)
        else:
            w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD")
            qo = torch.arange(0, B + 1, **i32) * T
            w.plan(qo, indptr, indices, last, HQ, HKV, D, PAGE, causal=True,
                   q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
            q = self.q.reshape(B * T, HQ, D).contiguous()
        out = w.run(q, kv)
        return (lambda: w.run(q, kv, out=out)), out

    # ---------------- FlashAttention-2 via SDPA ----------------
    def fa2_sdpa(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        if self.T != 1:
            raise RuntimeError("decode only")
        q = self.q.permute(0, 2, 1, 3).contiguous()                         # (B, HQ, 1, D)
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                F.scaled_dot_product_attention(q, self.k, self.v, enable_gqa=True)
            k, v, note = self.k, self.v, ""
        except Exception:  # noqa: BLE001 - older flash backends lack GQA
            k = self.k.repeat_interleave(HQ // HKV, dim=1)
            v = self.v.repeat_interleave(HQ // HKV, dim=1)
            note = " (KV heads expanded)"

        def fn():
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v, enable_gqa=(k is self.k))
        return fn, note

    # ---------------- flash-attn package ----------------
    def flash_attn(self):
        from flash_attn import flash_attn_with_kvcache

        kc = self.k.transpose(1, 2).contiguous()                            # (B, n, HKV, D)
        vc = self.v.transpose(1, 2).contiguous()
        q = self.q.contiguous()                                             # (B, T, HQ, D)
        seqlens = torch.full((self.B,), self.n, dtype=torch.int32, device=DEV)
        return lambda: flash_attn_with_kvcache(q, kc, vc, cache_seqlens=seqlens, causal=True)

    # ---------------- fp32 reference, for the correctness gate ----------------
    def reference(self):
        """fp32 attention in ExactAttention's (B, HKV, T*grp, D) row layout."""
        if getattr(self, "_ref", None) is None:
            B, n, T, grp = self.B, self.n, self.T, HQ // HKV
            q = self.q.float().view(B, T, HKV, grp, D).permute(0, 2, 1, 3, 4).reshape(B, HKV, T * grp, D)
            # Weights are 2^(alpha*s) with alpha = log2(e)/sqrt(d): softmax of alpha*s*ln 2.
            s = (q @ self.k.float().transpose(-1, -2)) * (float(default_alpha(D)) * 0.6931471805599453)
            t = torch.arange(T, device=DEV).repeat_interleave(grp)
            allowed = torch.arange(n, device=DEV)[None, :] < (n - T + 1 + t)[:, None]
            s = s.masked_fill(~allowed, float("-inf"))
            self._ref = torch.softmax(s, dim=-1) @ self.v.float()
        return self._ref

    # ---------------- ExactAttention ----------------
    def exact(self, mode: str, sms: int, block_dv: int = 32, num_warps: int = 4, block_m=None, exp2="int",
              block_n: int = 16, sq: int = 4, regs=None, timers: bool = False):
        B, n, T = self.B, self.n, self.T
        pf, pd = None, 2                                                    # DESIGN D38, D39 A/Bs
        lean = None                                                         # DESIGN D41 A/B
        pskip = None                                                        # DESIGN D42 A/B
        fixa = None                                                         # DESIGN D43 A/B
        xcol = None                                                         # DESIGN D45 A/B
        if isinstance(regs, str) and regs.endswith("x0"):
            xcol, regs = 0, regs[:-2] or None
        if isinstance(regs, str) and regs.endswith("f0"):
            fixa, regs = False, regs[:-2] or None
        if isinstance(regs, str) and regs.endswith("ps"):
            pskip, regs = True, regs[:-2] or None
        if isinstance(regs, str) and regs.endswith("l0"):
            lean, regs = False, regs[:-2] or None
        mt = re.search(r"(p0|pm|pn|p3|pd1|pd3)$", regs) if isinstance(regs, str) else None
        if mt:
            tok = mt.group(1)
            pf = {"p0": 0, "pm": 1, "pn": 2}.get(tok, 3)
            pd = int(tok[2:]) if tok.startswith("pd") else 2
            regs = regs[:mt.start()] or None
        defer = {"d": "row", "ds": "split", "dsx2": "split"}.get(regs, False)
        if defer:
            regs = "x2" if regs == "dsx2" else None
        colf = 0 if regs == "w" else 4
        if regs == "w":
            regs = None
        grp = HQ // HKV
        G, r_seg = B * HKV, T * grp
        # Rows of segment (b, h): draft t, query head h*grp + j  ->  row t*grp + j.
        qv = self.q.view(torch.int16).view(B, T, HKV, grp, D)
        Qbuf = torch.empty((B, HKV, T, grp, D), dtype=torch.int16, device=DEV)
        Qt = Qbuf.view(G, r_seg, D)
        Kt = self.k.view(torch.int16).reshape(G, n, D)
        Vt = self.v.view(torch.int16).reshape(G, n, D)
        t = torch.arange(T, device=DEV).repeat_interleave(grp)
        KL = (n - T + 1 + t).to(torch.int32).expand(G, r_seg).contiguous()
        alpha = default_alpha(D)
        bm = block_m or min(16, 1 << max(0, (r_seg - 1).bit_length()))
        ncb = D // block_dv
        progs = G * -(-r_seg // bm) * ncb
        splits = None                                                       # launch's default (D40)
        old = default_splits(progs, n, sms, block_n, False)                 # the count before D40
        if regs == "old":
            splits = old
        elif regs == "h":
            splits = max(1, old // 2)
        elif regs == "x2":
            splits = min(max(1, n // 128), 2 * old)
        kw = dict(splits=splits, block_m=block_m, block_n=block_n, block_dv=block_dv,
                  num_warps=num_warps, exp2=exp2, timers=timers, defer_scores=defer, col_fallback=colf,
                  prefetch=pf, prefetch_dist=pd, lean=lean, plane_skip=pskip,
                  fixed_anchor=fixa, exp2_cols=xcol)
        if regs == "s1":
            kw.update(num_stages=1)
        elif regs == "s2":
            kw.update(num_stages=2)
        elif isinstance(regs, int):
            kw.update(maxnreg=regs, num_stages=1)
        if mode != "int64":
            if getattr(self, "_k_tc", None) is None:
                self._k_tc = tc_slices_device(Kt.reshape(G * n, D), 4)      # once, at cache write
            kw["k_tc"], kw["sq"] = self._k_tc, sq                           # q is sliced in the kernel
        if mode == "tcpv":
            if getattr(self, "_v_tc", None) is None:
                self._v_tc = tc_v_slices_device(Vt.reshape(G * n, D), 3)
            kw["v_tc"] = self._v_tc

        def fn():
            Qbuf.copy_(qv.permute(0, 2, 1, 3, 4))                          # layout change, timed
            return launch(Qt, Kt, Vt, KL, n, alpha, **kw)

        OUT, FL, OF = fn()
        if DEV == "cuda":
            torch.cuda.synchronize()
        # Tier 2's work items (row x 32-channel pairs), the cost deferral moves there (DESIGN D28).
        t2 = int(_LAST_DEBUG["tier2_cnt"].cpu()[0]) if mode == "tcpv" else None
        regs = (_LAST_DEBUG.get("n_regs"), _LAST_DEBUG.get("n_spills"), _LAST_DEBUG.get("block_m"), t2)
        flagged = (FL.amax(dim=(0, 2)) > 0) | (OF.amax(dim=1) > 0)
        unc = int(flagged.sum())
        # Correctness gate: certified rows are correctly rounded bf16, so they lie within half a
        # bf16 ulp of the true value; fp32 reference noise is far below 2^-8 relative.
        got = (OUT.to(torch.int32) << 16).view(torch.float32).view(B, HKV, r_seg, D)
        ref = self.reference()
        off = (got - ref).abs() > (ref.abs() * 2.0 ** -8 + 1e-6)
        off = off.reshape(G * r_seg, D).any(dim=1) & ~flagged
        return fn, unc, int(off.sum()), OUT.clone(), flagged, regs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", default="1,8,32")
    ap.add_argument("--keys", default="1024,4096,16384")
    ap.add_argument("--drafts", default="1,8", help="T: 1 = decode, >1 = verify T draft tokens")
    ap.add_argument("--modes", default="int64,tc,tcpv")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    name = torch.cuda.get_device_name(0)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    vers = [f"torch {torch.__version__}"]
    for mod in ("triton", "flashinfer", "flash_attn"):
        try:
            vers.append(f"{mod} {__import__(mod).__version__}")
        except Exception:  # noqa: BLE001
            vers.append(f"{mod} n/a")
    modes = args.modes.split(",")
    cols = ["flashinfer", "fa2-sdpa", "flash_attn"] + [f"exact-{m}" for m in modes]
    lines = [f"# ExactAttention vs FlashInfer / FlashAttention on {name}", "",
             f"{', '.join(vers)}. {HQ} query heads, {HKV} KV heads, d = 128, bf16. ms per step "
             f"(mean of {args.iters}); `g` = CUDA graph, `e` = eager. Generated by `scripts/bench_vs_flashinfer.py`.", "",
             "| T | B | n | " + " | ".join(cols) + " | best exact / flashinfer | flashinfer GB/s | exact uncertified rows (of B*16*T) |",
             "|---|---|---|" + "---|" * len(cols) + "---|---|---|"]
    errors, all_cfg = [], []
    for T in [int(x) for x in args.drafts.split(",")]:
        for B in [int(x) for x in args.batch.split(",")]:
            for n in [int(x) for x in args.keys.split(",")]:
                case = Case(B, n, T)
                res, unc = {}, []

                def record(col, thunk):
                    try:
                        fn, note = thunk()
                        ms, mode = time_step(fn, args.iters)
                        res[col] = (ms, f"{ms:.3f} {mode[0]}{note}")
                    except Exception as ex:  # noqa: BLE001 - a missing backend is a table cell
                        res[col] = (None, "n/a")
                        errors.append((col, f"{type(ex).__name__}: {ex} (T={T} B={B} n={n})"))
                        if os.environ.get("EA_BENCH_TRACE"):
                            traceback.print_exc()

                record("flashinfer", lambda: (case.flashinfer()[0], ""))
                record("fa2-sdpa", case.fa2_sdpa)
                record("flash_attn", lambda: (case.flash_attn(), ""))
                for m in modes:
                    best, first, note_u = None, None, ""
                    for bdv, nw, bm, x2, bn, sq, rg in CONFIGS[m]:
                        rt = f"/{rg}" if isinstance(rg, str) else f"/r{rg}" if rg else ""
                        try:
                            fn, u, bad, out, flg, (nr, ns, bmr, t2) = case.exact(m, sms, bdv, nw, bm, x2, bn, sq, rg)
                            ms, gmode = time_step(fn, args.iters)
                        except Exception as ex:  # noqa: BLE001
                            errors.append((f"exact-{m}", f"{type(ex).__name__}: {ex} (T={T} B={B} n={n} cfg={bdv}/{nw}/{bm}/{x2}/n{bn}/q{sq}{rt})"))
                            if os.environ.get("EA_BENCH_TRACE"):
                                traceback.print_exc()
                            continue
                        if first is None:
                            first = (out, flg)
                            note_u = f"{m}:{u}" + (f" **{bad} rows WRONG**" if bad else "")
                        else:
                            both = ~(first[1] | flg)                     # rows certified by both
                            o1 = first[0].reshape(-1, D)[both]
                            if not torch.equal(o1, out.reshape(-1, D)[both]):
                                note_u += f" **{m} config {bdv}/{nw}/m{bmr}/{x2}/n{bn}/q{sq}{rt} changed bits**"
                        if best is None or ms < best[0]:
                            sp = f" r{nr}" + (f" spill{ns}" if ns else "") if nr is not None else ""
                            best = (ms, f"{ms:.3f} {gmode[0]} [{bdv}/{nw}/m{bmr}/{x2}/n{bn}/q{sq}{rt}{sp}]")
                        all_cfg.append(f"T={T} B={B} n={n} {m} {bdv}/{nw}/m{bmr}/{x2}/n{bn}/q{sq}{rt}: {ms:.3f} ms, {u} uncertified"
                                       + (f", {t2} tier-2 pairs" if t2 is not None else ""))
                        del fn, out, flg
                    res[f"exact-{m}"] = best if best else (None, "n/a")
                    if note_u:
                        unc.append(note_u)
                fi = res["flashinfer"][0]
                ex_best = min((res[f"exact-{m}"][0] for m in modes if res[f"exact-{m}"][0]), default=None)
                ratio = f"{ex_best / fi:.1f}x" if fi and ex_best else "n/a"
                gbs = f"{case.kv_bytes / (fi * 1e-3) / 1e9:.0f}" if fi else "n/a"
                lines.append(f"| {T} | {B} | {n} | " + " | ".join(res[c][1] for c in cols)
                             + f" | {ratio} | {gbs} | {' '.join(unc)} |")
                print(lines[-1], flush=True)
                del case
                torch.cuda.empty_cache()
    lines.insert(4, "Exact cells: `ms mode [block_dv/num_warps/mBLOCK_M/exp2/nBLOCK_N/qSQ rREGS spillBYTES]` for the fastest tile config.")
    lines.insert(5, "")
    if all_cfg:
        lines += ["", "All exact configs (the A/Bs: m16 = padded rows, f64 = float64 exp2, q3 = 3 q digits, the second number = warps per program (16 = four per scheduler, DESIGN D42), s1 = pipelining depth 1, s2 = depth 2, x2 = twice the KV split count before DESIGN D40, l0 = the 16-row key loop before DESIGN D41, f0 = the lean loop with per-tile anchors (before D43), ps = all-zero digit planes skipped in 16-row blocks too (D35, D42), w = uncertified tiles recomputed whole instead of by key column, p0 = L2 prefetch off, x0 = whole tiles redone in float64 exp2 instead of the risky key columns, before D45):", ""]
        lines += [f"- {c}" for c in all_cfg]
    if errors:
        lines += ["", "Backend errors (first per backend and error type):", ""]
        seen = set()
        for col, e in errors:
            key = (col, e.split(":")[0])
            if key not in seen:
                seen.add(key)
                lines.append(f"- {col}: {e[:300]}")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
