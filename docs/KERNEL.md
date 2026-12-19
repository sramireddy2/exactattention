# How the GPU kernel works, and where its time goes

This page is for readers who want the engineering detail. The [README](../README.md) has the short
version, [SPEC.md](SPEC.md) the exact definition, and [DESIGN.md](DESIGN.md) every decision with its
measurements, including the ones that made things slower.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/kernel-dark.svg">
    <img alt="Tier 1, per KV split: int8 tensor-core scores, integer exp2 weights, int8 tensor-core P·V, with rare recomputes. Then certify: certified pairs are combined with one final rounding into bf16; the rest go through tier 2, an int64 recompute" src="img/kernel-light.svg" width="820">
  </picture>
</p>

Green steps run on tensor cores, purple in exact integer arithmetic, orange only on the rare
inputs the fast path cannot certify. The main techniques, each with its measurements in the
[design log](DESIGN.md):

- **Exact scores on int8 tensor cores.** Each q and K row is block fixed point: one exponent and
  7-bit digit slices. Every slice pair is one int8 MMA with exact int32 sums, combined in int64
  (3×4 slices; [D8](DESIGN.md#d8-scores-on-tensor-cores-via-int8-slices-q2-answered)).
  K's slices are written once, with the cache.
- **Exact P·V on int8 tensor cores** with per-element error bounds (5×3 slices,
  [D10](DESIGN.md#d10-pv-on-tensor-cores-implemented-53-row-layout-with-per-element-bounds)).
  The rare (row, channel) pairs it cannot certify are rerun on the GPU in int64 (tier 2,
  [D12](DESIGN.md#d12-tier-2-on-the-device-int64-pv-for-the-pairs-tensor-cores-cannot-certify),
  [D37](DESIGN.md#d37-tier-2-reruns-as-sub-splits)).
- **Weights without float64.** 2^t in integer arithmetic with a proven error bound
  ([D15](DESIGN.md#d15-weights-without-float64-integer-exp2-with-a-proven-bound-q4)). The
  Blackwell card runs float64 at 1/64 rate, so only weights too close to a rounding boundary
  (about 2⁻¹⁴) are redone in float64; verify redoes only their key columns
  ([D45](DESIGN.md#d45-float64-exp2-by-key-column)).
- **Fixed anchors per KV split.** Each row's weights are anchored once per split, so P·V's digit
  sums stay in the MMA accumulators across tiles instead of being re-anchored and merged per tile
  ([D43](DESIGN.md#d43-fixed-anchors-per-kv-split)).
- **Fewer bytes per key.** All-zero digit planes and lost-V rows are skipped per key
  ([D33](DESIGN.md#d33-read-a-keys-lost-v-row-only-if-it-has-a-lost-element),
  [D35](DESIGN.md#d35-skip-k-and-v-digit-planes-that-are-all-zero)), and KV splits are
  balanced across the 188 SMs ([D40](DESIGN.md#d40-balanced-splits-are-the-default)).

## What limits the speed

All numbers are from run 1146, on the same setup as the README's speed table.

### Why two verify shapes miss

- **Verify B=8 4K is bound by bytes.** The exact cache holds about 925 B per key and head (K's four
  int8 planes, V's three, and per-key words) against bf16's 512. At B=8 4K that is 242 MB, more
  than the 128 MB L2, while FlashInfer's 134 MB cache is read mostly from L2 at 4 TB/s. Reading
  242 MB from DRAM at the 1.5 TB/s FlashInfer reaches takes 0.16 ms, against a 5× bar of 0.17 ms
  ([D41](DESIGN.md#d41-goal-2-the-verify-budget-and-a-leaner-16-row-loop)). No loop
  improvement closes that; it needs a smaller cache encoding.
- **Verify B=1 16K is bound by latency.** The cache fits in L2, but each SM runs one 255-register
  program whose 16-row tile is a chain of short phases, each closed by a reduction across its 8
  warps. In the run 1146 profile, tier 1's launch takes 0.156 ms, 7.4× FlashInfer on its own, and
  tier 2 another 0.040 ms. Meeting 5× (0.11 ms) needs tiles about twice as cheap and tier 2 nearly
  free, or two programs per SM; forcing that at 128 registers spilled 2.4 KB per thread and ran
  1.5× slower (run 1139).

### What would close the gap

- A narrower exact K/V encoding (fewer digit planes per key where the data allows it, as D34's
  study measured) to bring B=8 4K's cache back under L2 or its DRAM time under the bar.
- A tile with fewer cross-warp reductions per key, so that a second program fits per SM.
