<div align="center">

# ExactAttention

**Attention whose output bits cannot depend on reduction order, running on tensor cores.**

Same query, same keys and values → the same bf16 output, bit for bit, for any batch, KV split,
draft tree or GPU.

[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Triton](https://img.shields.io/badge/Triton-3.9-f47230)
![NVIDIA](https://img.shields.io/badge/NVIDIA-Blackwell%20sm__120-76B900?logo=nvidia&logoColor=white)
![Tests](https://img.shields.io/badge/tests-226%20passing-0aac23)
![Output](https://img.shields.io/badge/output-bit--exact-6a4ce2)

[The problem](#the-problem) · [The idea](#the-idea) · [The GPU kernel](#the-gpu-kernel) ·
[Speed](#speed) · [Correctness](#correctness) · [Design log](docs/DESIGN.md)

</div>

## At a glance

| | |
|---|---|
| 🎯 **Bit-exact by definition** | Exact sums and one final rounding, so reduction order cannot change the answer ([spec](docs/SPEC.md)) |
| ⚡ **1.7–1.9× FlashInfer's step time on large-cache decode** | int8 tensor-core kernels for an RTX PRO 6000 Blackwell, every row certified exact |
| 🔁 **Speculative decoding without drift** | Qwen3-0.6B with 4-token drafts emits the same tokens as sequential decoding; standard attention diverges at token 4 |
| 🧪 **0 fallbacks on 917,504 real rows** | Every causal row of Qwen3-0.6B on WikiText-2 certified with int64 windows |
| 🖥️ **Same SHA-256 on every device** | C++ on x86, PyTorch on an Intel Arc GPU, Triton on NVIDIA Blackwell |

## The problem

Floating-point addition is not associative. A GPU attention kernel sums thousands of terms, and
the order it sums them in depends on the batch, the KV split count, the page size and the GPU.
Change any of them and the output bits change. Today's engines get reproducibility by **fixing
the reduction order**, which has to be re-engineered for every kernel shape and breaks as soon as
a draft tree, a new page size or a new GPU appears.

```mermaid
flowchart LR
    SRC["Same query<br/>same keys and values"]:::input
    subgraph STD ["Standard attention"]
        direction TB
        A["1 KV split<br/>sequential merge"]:::std --> OA["output bits A"]:::bad
        B["8 KV splits<br/>tree merge"]:::std --> OB["output bits B ≠ A"]:::bad
    end
    subgraph EX ["ExactAttention"]
        direction TB
        E1["any split, batch,<br/>draft tree or GPU"]:::ex --> OE["one answer:<br/>the exact result, rounded once"]:::good
    end
    SRC --> A
    SRC --> B
    SRC --> E1
    style STD fill:transparent,stroke:#9c9c9c,stroke-dasharray:5 4
    style EX fill:transparent,stroke:#9c9c9c,stroke-dasharray:5 4
    classDef input fill:#257de0,stroke:#1757ac,color:#ffffff
    classDef std fill:#efefef,stroke:#c2c2c2,color:#191919
    classDef bad fill:#ec4647,stroke:#b52f30,color:#ffffff
    classDef ex fill:#6a4ce2,stroke:#4b33b0,color:#ffffff
    classDef good fill:#0aac23,stroke:#077a19,color:#ffffff
```

## The idea

ExactAttention **defines** attention with exact sums and a single final rounding
([docs/SPEC.md](docs/SPEC.md)). The result then depends only on the query and the *set* of keys
and values it attends to. One theorem (SPEC §5.3) gives all of the following:

- invariance to batch composition, KV split count and page layout;
- prefill producing the same bits as decode;
- speculative and tree verification producing the same bits as sequential decoding, for any
  draft tree;
- bit-identical results across CPUs and GPUs from any vendor.

The fast kernels never do big-integer arithmetic. They accumulate in narrow fixed-point windows
with rigorous error bounds, and **certify** that the bounds decide the final rounding (Ziv's
strategy). A certified result equals the spec's by definition; a row that cannot be certified is
recomputed exactly.

## The GPU kernel

```mermaid
flowchart TB
    subgraph T1 ["① Tier 1: one fused Triton kernel per KV split"]
        direction LR
        IN["Query rows +<br/>KV cache<br/>(int8 digit planes)"]:::input --> S
        S["<b>Scores</b><br/>int8 tensor cores,<br/>exact int32 sums"]:::tc --> W
        W["<b>Weights 2^t</b><br/>integer exp2,<br/>proven bound"]:::int --> P
        P["<b>P·V</b><br/>int8 tensor cores,<br/>anchored per split"]:::tc
        S -.->|"rare"| R["windowed recompute<br/>of that key column"]:::rare -.-> W
        W -.->|"≈ 2⁻¹⁴"| F["float64 exp2<br/>of that key column"]:::rare -.-> P
    end
    subgraph T2G ["② Certify and combine"]
        direction LR
        C{"bounds decide<br/>the rounding?"}:::check
        C -->|"yes: almost all"| M["<b>Combine splits</b><br/>one final rounding"]:::int --> O["bf16 output<br/>= the exact spec"]:::good
        C -->|"no: a few pairs"| T2["<b>Tier 2</b><br/>int64 recompute<br/>on the GPU"]:::rare --> M
    end
    T1 ==> T2G
    style T1 fill:transparent,stroke:#9c9c9c,stroke-dasharray:5 4
    style T2G fill:transparent,stroke:#9c9c9c,stroke-dasharray:5 4
    classDef input fill:#257de0,stroke:#1757ac,color:#ffffff
    classDef tc fill:#76b900,stroke:#4f7c00,color:#ffffff
    classDef int fill:#6a4ce2,stroke:#4b33b0,color:#ffffff
    classDef check fill:#f2a600,stroke:#b57c00,color:#0b0b0b
    classDef rare fill:#f47230,stroke:#b9531f,color:#ffffff
    classDef good fill:#0aac23,stroke:#077a19,color:#ffffff
```

Green steps run on tensor cores, purple in exact integer arithmetic, orange only on the rare
inputs the fast path cannot certify. The main techniques, each with its measurements in the
design log:

- **Exact scores on int8 tensor cores.** Each q and K row is block fixed point: one exponent and
  7-bit digit slices. Every slice pair is one int8 MMA with exact int32 sums, combined in int64
  (3×4 slices; [D8](docs/DESIGN.md#d8-scores-on-tensor-cores-via-int8-slices-q2-answered)).
  K's slices are written once, with the cache.
- **Exact P·V on int8 tensor cores** with per-element error bounds (5×3 slices,
  [D10](docs/DESIGN.md#d10-pv-on-tensor-cores-implemented-53-row-layout-with-per-element-bounds)).
  The rare (row, channel) pairs it cannot certify are rerun on the GPU in int64 (tier 2,
  [D12](docs/DESIGN.md#d12-tier-2-on-the-device-int64-pv-for-the-pairs-tensor-cores-cannot-certify),
  [D37](docs/DESIGN.md#d37-tier-2-reruns-as-sub-splits)).
- **Weights without float64.** 2^t in integer arithmetic with a proven error bound
  ([D15](docs/DESIGN.md#d15-weights-without-float64-integer-exp2-with-a-proven-bound-q4)). The
  Blackwell card runs float64 at 1/64 rate, so only weights too close to a rounding boundary
  (about 2⁻¹⁴) are redone in float64; verify redoes only their key columns
  ([D45](docs/DESIGN.md#d45-float64-exp2-by-key-column),
  [D47](docs/DESIGN.md#d47-the-first-column-in-the-branch-the-rest-beside-it)).
- **Fixed anchors per KV split.** Each row's weights are anchored once per split, so P·V's digit
  sums stay in the MMA accumulators across tiles instead of being re-anchored and merged per tile
  ([D43](docs/DESIGN.md#d43-fixed-anchors-per-kv-split)).
- **Fewer bytes per key.** All-zero digit planes and lost-V rows are skipped per key
  ([D33](docs/DESIGN.md#d33-read-a-keys-lost-v-row-only-if-it-has-a-lost-element),
  [D35](docs/DESIGN.md#d35-skip-k-and-v-digit-planes-that-are-all-zero)), and KV splits are
  balanced across the 188 SMs ([D40](docs/DESIGN.md#d40-balanced-splits-are-the-default)).

## Speed

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-dark.svg">
    <img alt="Step time of exact attention divided by FlashInfer's, per shape: decode 1.7-1.9x against a 2x goal, verify 3.9-12.4x against a 5x goal" src="docs/img/speed-light.svg" width="820">
  </picture>
</p>

Measured on an NVIDIA RTX PRO 6000 Blackwell (sm_120, 188 SMs) on Georgia Tech's free PACE tier,
against FlashInfer 0.7.4 with `scripts/bench_vs_flashinfer.py`: bf16, d = 128, 16 query heads over
8 KV heads, CUDA graphs. A shape counts only if every row is certified, so every exact time is
for bit-exact output. The two goals:

1. **Decode within 2×** on one-token steps whose KV cache comes from DRAM (268 MB or more).
2. **Verify within 5×** on every verify shape with n ≥ 4K. Verify scores 8 draft tokens per
   sequence: the step speculative decoding adds.

| goal | shape | FlashInfer (ms) | exact (ms) | ratio | met |
|---|---|---|---|---|---|
| decode | B=1, 64K | 0.187 | 0.324 | **1.7×** | ✅ |
| decode | B=8, 16K | 0.359 | 0.634 | **1.8×** | ✅ |
| decode | B=32, 4K | 0.359 | 0.688 | **1.9×** | ✅ |
| decode | B=32, 16K | 1.405 | 2.449 | **1.7×** | ✅ |
| verify | B=1, 4K | 0.012 | 0.060 | **4.8×** | ✅ |
| verify | B=1, 16K | 0.021 | 0.226 | **10.9×** | ❌ |
| verify | B=8, 4K | 0.034 | 0.426 | **12.4×** | ❌ |
| verify | B=8, 16K | 0.363 | 1.425 | **3.9×** | ✅ |

**Decode: met on all four shapes. Verify: met on two of four.** The
[design log](docs/DESIGN.md) records the 47 design decisions behind these numbers (D1–D47), each
with its measurements, including the ones that made things slower.

Times are from run 1148 at the default settings. Shapes outside the two goals, with bf16
caches of 134 MB or less, cost more: one-token decode runs at 3.0–8.2× FlashInfer there, and verify at n = 1K at
4.0–6.4×.

### Why two verify shapes miss

- **Verify B=8 4K is bound by bytes.** The exact cache holds about 925 B per key and head (K's four
  int8 planes, V's three, and per-key words) against bf16's 512. At B=8 4K that is 242 MB, more
  than the 128 MB L2, while FlashInfer's 134 MB cache is read mostly from L2 at 4 TB/s. Reading
  242 MB from DRAM at the 1.5 TB/s FlashInfer reaches takes 0.16 ms, against a 5× bar of 0.17 ms
  ([D41](docs/DESIGN.md#d41-goal-2-the-verify-budget-and-a-leaner-16-row-loop)). No loop
  improvement closes that; it needs a smaller cache encoding.
- **Verify B=1 16K is bound by latency.** The cache fits in L2, but each SM runs one 255-register
  program whose 16-row tile is a chain of short phases, each closed by a reduction across its 8
  warps. In the run 1148 profile, tier 1's launch takes 0.161 ms, 7.8× FlashInfer on its own, and
  tier 2 another 0.045 ms. Meeting 5× (0.10 ms) needs tiles about twice as cheap and tier 2 nearly
  free, or two programs per SM; forcing that at 128 registers spilled 2.4 KB per thread and ran
  1.5× slower (run 1139).

### What would close the gap

- A narrower exact K/V encoding (fewer digit planes per key where the data allows it, as D34's
  study measured) to bring B=8 4K's cache back under L2 or its DRAM time under the bar.
- A tile with fewer cross-warp reductions per key, so that a second program fits per SM.

## Correctness

| | result |
|---|---|
| Full model, every causal row: 917,504 rows, 940M query-key pairs | **0** rows need a fallback with int64 accumulators |
| Same rows, two schedules (1 split, 64-key tiles, int64 vs 8 splits, 37-key tiles, shuffled merges, int128) | **0** rows differ |
| Intel Arc 140V GPU vs x86 C++ kernel, 6,144 real rows | **0** rows differ ([details](results/cross_device_qwen3-0.6b.md)) |
| Standard `scaled_dot_product_attention`, same rows, CPU vs Intel GPU | **98.7%** of rows differ in bf16, 9.7% in fp32 |
| Elements off float64 attention by at least 1 ulp, vs standard fp32 attention | **3× fewer** |
| Narrowest window with zero fallbacks on sampled real rows | 44 bits (cliff at 40: 8/150 rows) |
| **Speculative decoding** (Qwen3-0.6B, 48 greedy tokens, 4-token drafts) vs sequential decoding | standard: tokens diverge at position 4, 47/48 logit rows differ. Row-invariant linears with SDPA: still 47/48. **ExactAttention: identical tokens, 0/48 rows differ** ([details](results/spec_decode_qwen3-0.6b.md)) |
| Portable fixture: 2 real heads, 4,096 rows | same SHA-256 from the C++ kernel, torch on CPU and torch on the Intel GPU; standard SDPA hashes differ per device |
| Same fixture on an **NVIDIA RTX PRO 6000 Blackwell** (PACE free tier) | **same SHA-256** from torch:cuda, the fused Triton kernel, and Triton with int8 tensor-core scores, 0 fallback rows |

**Check it on any machine:** `python scripts/fixture.py check --backend cpp` (or `torch:cuda`,
`torch:xpu`, `triton:cuda`). It prints `ALL MATCH` when the output bits equal the hash recorded in
`fixtures/expected_sha256.json`. For NVIDIA runs on Georgia Tech's free PACE tier, see
[scripts/pace/README.md](scripts/pace/README.md).

Reports: [validation](results/validation_qwen3-0.6b.md), [window widths](results/width_study_qwen3-0.6b.md),
[cross-device](results/cross_device_qwen3-0.6b.md), [speculative decoding](results/spec_decode_qwen3-0.6b.md).

## What this project demonstrates

| area | what was done |
|---|---|
| **GPU kernels** | Fused split-KV attention in Triton for Blackwell (sm_120): int8 tensor-core MMAs for exact scores and P·V, a 255-register budget, CUDA-graph benchmarking against FlashInfer |
| **Numerical analysis** | A spec with a no-ties proof for exp2, error bounds that certify each rounding (Ziv's strategy), an integer exp2 with a proven bound |
| **Performance engineering** | SASS-level static profiles, Nsight Compute, in-kernel phase clocks, and controlled A/B runs; regressions kept in the log next to the wins |
| **Verification** | A big-integer reference, a bit-accurate Python model, 226 tests run through Triton's CPU interpreter, and SHA-256 fixtures across three device families |
| **Constrained infrastructure** | All NVIDIA work on a free, preemptible HPC tier: 55-minute staged jobs that resume after cancellation, and a pinned, self-rebuilding environment |

## Repository layout

| path | what |
|---|---|
| `docs/SPEC.md` | the definition, a no-ties proof for exp2, and the invariance theorem |
| `src/exactattn/reference.py` | exact big-integer reference (ground truth) |
| `src/exactattn/exp2.py` | rigorous interval oracle for `RN24(2^t)`, plus a certified fast path |
| `src/exactattn/certified.py` | bit-accurate model of the windowed split-KV algorithm |
| `csrc/exact_attention_cpu.cpp` | C++ certified kernel: int64/int128, threads, CSR masks |
| `src/exactattn/torch_impl.py` | the same algorithm as int64 tensor ops (Intel XPU / CUDA / CPU) |
| `src/exactattn/triton_kernels.py` | fused split-KV Triton kernels: int64 path, int8 tensor-core scores (3×4 slices) and int8 tensor-core P·V (5×3 slices), all certified |
| `fixtures/` | two real Qwen3-0.6B heads and the SHA-256 of their exact outputs |
| `scripts/` | activation capture, width study, full-model validation, cross-device check |

## Running

Python reference and model (any OS):

```bash
python -m venv .venv && .venv/bin/pip install -e .[test] && .venv/bin/pytest
```

C++ kernel (Linux/WSL, gcc): `make -C csrc`, then the same `pytest` picks up
`tests/test_cpu_kernel.py`.

Intel GPU: `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/xpu`.
Newer XPU wheels need a newer Intel GPU driver than this laptop has. Then `pytest
tests/test_torch_impl.py` runs on both `cpu` and `xpu`.

```python
import numpy as np
from exactattn import attention, default_alpha, float_to_bf16_bits

rng = np.random.default_rng(0)
q = float_to_bf16_bits(rng.standard_normal((2, 64)))
k = float_to_bf16_bits(rng.standard_normal((100, 64)))
v = float_to_bf16_bits(rng.standard_normal((100, 64)))
out_bits = attention(q, k, v, default_alpha(64))   # bf16 bit patterns, shape (2, 64)
```

## Status and future work

1. ~~Run the fused Triton kernel on NVIDIA~~: bit-identical on Blackwell
   ([D11](docs/DESIGN.md#d11-first-nvidia-run-segments-and-serving-shape-benchmarks)). Intel iGPU
   Triton still needs a newer driver for `triton-xpu`.
2. ~~Exact scores and P·V on tensor cores~~: implemented and bit-identical on NVIDIA; the speed
   goals above are where this project stops.
3. Draft-tree verification end to end inside a serving engine. The laptop demo above shows the
   bit-identical tokens; the GPU kernels have not been wired into an engine.
4. Spec v1: optionally a higher-precision logit, which removes the remaining amplification on
   heavily cancelling outputs ([D5](docs/DESIGN.md#d5-accuracy-the-fp32-logit-is-the-remaining-weak-point)).

## License

Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).

`fixtures/qwen3_0.6b_heads.npz` holds activations from two heads of
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0), computed on text from
WikiText-2 (CC BY-SA).
