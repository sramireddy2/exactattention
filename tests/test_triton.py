"""Fused Triton kernel vs the exact reference.

Without a GPU this runs under TRITON_INTERPRET=1, Triton's CPU interpreter. Set EA_TRITON_DEVICE
(for example "cuda" or "xpu") to run the same tests on hardware.
"""

import os

DEVICE = os.environ.get("EA_TRITON_DEVICE", "cpu")
if DEVICE == "cpu":
    os.environ["TRITON_INTERPRET"] = "1"

import zlib

import numpy as np  # noqa: E402
import pytest  # noqa: E402

triton = pytest.importorskip("triton")

from exactattn import attention_row, default_alpha  # noqa: E402
import triton.language as tl  # noqa: E402

from exactattn.triton_kernels import _bitlen, _exp2_cols, _exp2_fix, _exp2_weight, _f32_bits, _ratio_round, _rescale, attention_triton  # noqa: E402
from exactattn.triton_kernels import _decode_bf16, _slice_q  # noqa: E402
from gen import KINDS, bf16  # noqa: E402


@pytest.mark.parametrize("use_tc", [False, True])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("vkind", ["normal", "wide", "dupes"])
def test_matches_reference(kind, vkind, use_tc):
    rng = np.random.default_rng(zlib.crc32(f"{kind}/{vkind}".encode()))
    d, dv, R, n = 64, 32, 5, 90
    Q, K, V = bf16(rng, (R, d), kind), bf16(rng, (n, d), kind), bf16(rng, (n, dv), vkind)
    kv_len = rng.integers(1, n + 1, size=R)
    alpha = default_alpha(d)
    got, flags = attention_triton(Q, K, V, alpha, kv_len, splits=3, block_m=16, block_n=16, block_dv=16,
                                  merge_order=[2, 0, 1], device=DEVICE, fallback=False, use_tc=use_tc)
    assert (flags == 0).sum() >= R - 1, flags
    for r in range(R):
        if flags[r] == 0:
            L = int(kv_len[r])
            assert np.array_equal(got[r], attention_row(Q[r], K[:L], V[:L], alpha)), r


def test_split_counts_and_merge_orders_identical():
    rng = np.random.default_rng(42)
    d, dv, R, n = 128, 32, 4, 200
    Q, K, V = bf16(rng, (R, d), "outlier"), bf16(rng, (n, d), "outlier"), bf16(rng, (n, dv))
    kv_len = np.array([200, 150, 77, 1])
    alpha = default_alpha(d)
    base, f0 = attention_triton(Q, K, V, alpha, kv_len, splits=1, block_m=4, block_n=32, device=DEVICE,
                                fallback=False)
    assert not f0.any()
    for splits, order in ((2, [1, 0]), (5, [4, 2, 0, 3, 1]), (7, None)):
        got, f = attention_triton(Q, K, V, alpha, kv_len, splits=splits, block_m=2, block_n=16,
                                  merge_order=order, device=DEVICE, fallback=False)
        assert not f.any() and np.array_equal(got, base), splits
    for r in range(R):
        L = int(kv_len[r])
        assert np.array_equal(base[r], attention_row(Q[r], K[:L], V[:L], alpha))


def test_fp32_output():
    rng = np.random.default_rng(9)
    d, dv, R, n = 32, 16, 3, 50
    Q, K, V = bf16(rng, (R, d)), bf16(rng, (n, d)), bf16(rng, (n, dv), "wide")
    kv_len = np.array([50, 20, 3])
    alpha = default_alpha(d)
    got, flags = attention_triton(Q, K, V, alpha, kv_len, out="fp32", splits=2, block_m=4, block_n=16,
                                  block_dv=16, device=DEVICE, fallback=False)
    assert not flags.any()
    for r in range(R):
        L = int(kv_len[r])
        ref = attention_row(Q[r], K[:L], V[:L], alpha, "fp32")
        assert np.array_equal(got[r].view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize("kind", ["normal", "wide", "outlier"])
def test_tensor_core_fallback_path(kind):
    """1x1 slices certify almost nothing, so most tiles take the windowed recompute. The bits
    must still match the reference exactly."""
    rng = np.random.default_rng(zlib.crc32(kind.encode()))
    d, dv, R, n = 64, 16, 4, 70
    Q, K, V = bf16(rng, (R, d), kind), bf16(rng, (n, d), kind), bf16(rng, (n, dv))
    kv_len = np.array([70, 33, 16, 1])
    alpha = default_alpha(d)
    got, flags = attention_triton(Q, K, V, alpha, kv_len, splits=2, block_m=16, block_n=16, block_dv=16,
                                  device=DEVICE, fallback=False, use_tc=True, sq=1, sk=1)
    assert not flags.any()
    for r in range(R):
        L = int(kv_len[r])
        assert np.array_equal(got[r], attention_row(Q[r], K[:L], V[:L], alpha))

def test_tensor_core_path_alone_is_exact():
    """With the windowed recompute disabled, every certified row comes purely from int8 tensor-core
    products. Inputs have a compact exponent range (as real q/K rows mostly do, per
    results/slice_study), so 3x4 slices hold them exactly. Every row must certify and match
    the reference."""
    from exactattn.formats import float_to_bf16_bits

    rng = np.random.default_rng(77)

    def compact(shape):
        return float_to_bf16_bits(rng.choice([-1.0, 1.0], size=shape) * np.exp2(rng.uniform(-6, 1, size=shape)))

    d, dv, R, n = 128, 16, 16, 120
    Q, K, V = compact((R, d)), compact((n, d)), bf16(rng, (n, dv))
    kv_len = rng.integers(1, n + 1, size=R)
    alpha = default_alpha(d)
    got, flags = attention_triton(Q, K, V, alpha, kv_len, splits=2, block_m=16, block_n=16, block_dv=16,
                                  device=DEVICE, fallback=False, use_tc=True, sq=3, sk=4, tc_fallback=False)
    assert not flags.any(), flags
    for r in range(R):
        L = int(kv_len[r])
        assert np.array_equal(got[r], attention_row(Q[r], K[:L], V[:L], alpha))

@pytest.mark.parametrize("kind", ["normal", "outlier", "dupes"])
@pytest.mark.parametrize("vkind", ["normal", "wide", "dupes"])
def test_tensor_core_pv_matches_reference(kind, vkind):
    """P·V on int8 tensor cores (5x3 slices, per-element bounds). Every row the kernel certifies must
    equal the exact reference; rows it cannot certify are flagged, never wrong."""
    rng = np.random.default_rng(zlib.crc32(f"pv/{kind}/{vkind}".encode()))
    d, dv, R, n = 64, 32, 16, 100
    Q, K, V = bf16(rng, (R, d), kind), bf16(rng, (n, d), kind), bf16(rng, (n, dv), vkind)
    kv_len = rng.integers(1, n + 1, size=R)
    alpha = default_alpha(d)
    got, flags = attention_triton(Q, K, V, alpha, kv_len, splits=2, block_m=16, block_n=16, block_dv=16,
                                  device=DEVICE, fallback=False, use_tc=True, use_tc_pv=True)
    # Synthetic outlier/dupes data is harder than real activations (wide weight spreads, exact
    # ties), so only require that the test is not vacuous. The real-data bar is in the next test.
    # "wide" V spans ~48 bits of exponent per row (real V rows: <= 25), far beyond 3 digits, so
    # most of those rows are legitimately uncertified: only correctness is required there.
    if vkind != "wide":
        assert (flags == 0).sum() >= R // 2, flags
    for r in np.flatnonzero(flags == 0):
        L = int(kv_len[r])
        assert np.array_equal(got[r], attention_row(Q[r], K[:L], V[:L], alpha)), r


def test_tensor_core_scores_and_pv_alone_are_exact():
    """Both int8 paths on, the windowed score fallback off, compact-range inputs: every row must
    certify, and match the reference bit for bit."""
    from exactattn.formats import float_to_bf16_bits

    rng = np.random.default_rng(91)

    def compact(shape):
        return float_to_bf16_bits(rng.choice([-1.0, 1.0], size=shape) * np.exp2(rng.uniform(-6, 1, size=shape)))

    d, dv, R, n = 128, 32, 16, 90
    Q, K, V = compact((R, d)), compact((n, d)), compact((n, dv))
    kv_len = rng.integers(1, n + 1, size=R)
    alpha = default_alpha(d)
    got, flags = attention_triton(Q, K, V, alpha, kv_len, splits=3, block_m=16, block_n=16, block_dv=32,
                                  device=DEVICE, fallback=False, use_tc=True, tc_fallback=False, use_tc_pv=True)
    assert not flags.any(), flags
    for r in range(R):
        L = int(kv_len[r])
        assert np.array_equal(got[r], attention_row(Q[r], K[:L], V[:L], alpha))

def test_tensor_core_pv_on_real_activations():
    """Real Qwen3-0.6B rows (fixtures/): both int8 paths, tensor-core certification must hold on
    nearly every row, bit-exact. (DESIGN D10: 5x3 P·V slices left 0 of 3,072 real outputs uncertified.)"""
    import os

    z = np.load(os.path.join(os.path.dirname(__file__), "..", "fixtures", "qwen3_0.6b_heads.npz"))
    q, k, v, alpha = z["q_27_11"], z["k_27_11"], z["v_27_11"], np.float32(z["alpha_27_11"])
    rows = np.arange(300, 332)
    kv_len = rows + 1
    n = int(kv_len.max())
    got, flags = attention_triton(q[rows], k[:n], v[:n, :32], alpha, kv_len, splits=2, block_m=16, block_n=16,
                                  block_dv=32, device=DEVICE, fallback=False, use_tc=True, use_tc_pv=True)
    assert (flags == 0).sum() >= len(rows) - 1, flags
    for i in np.flatnonzero(flags == 0):
        r = int(rows[i])
        assert np.array_equal(got[i], attention_row(q[r], k[: r + 1], v[: r + 1, :32], alpha)), r

@pytest.mark.parametrize("block_m", [16, 4, 2])
def test_lost_v_rows_read_only_for_flagged_keys(block_m):
    """DESIGN D33: tensor-core P·V reads a key's lost-V mask row only when bit 1 of its V flag
    word is set; every other key's row is all zero. Forcing bit 1 on for every key (read every
    row) must give the same bits, flags and partials. Clearing it everywhere hides the lost
    elements, so the P·V error widths must change: the rows really are read through the bit.
    block_m 16, 4 and 2 cover the kernel's three P·V layouts (PACK 1, several groups, one group)."""
    import torch

    from exactattn.triton_kernels import _LAST_DEBUG, launch, tc_slices, tc_v_slices

    rng = np.random.default_rng(zlib.crc32(f"vlost/{block_m}".encode()))
    d, dv, R, n = 64, 32, 8, 96
    Q, K, V = bf16(rng, (R, d)), bf16(rng, (n, d)), bf16(rng, (n, dv))
    V[::5, 3] = V[::5, 3] + (20 << 7)          # 2^20 x one element: the key's small elements lose bits
    kv_len = rng.integers(n // 2, n + 1, size=R).astype(np.int32)
    alpha = default_alpha(d)
    dev = torch.device(DEVICE)

    def t16(x):
        return torch.from_numpy(np.ascontiguousarray(x).view(np.int16)).to(dev)

    v_tc = tc_v_slices(V, 3, dev)
    lost_keys = v_tc[2].cpu().numpy().any(axis=1)
    assert 0 < lost_keys.sum() < n, lost_keys.sum()
    assert np.array_equal((v_tc[3].cpu().numpy() >> 1) & 1, lost_keys.astype(np.int8))
    k_tc = tc_slices(K, 4, dev)

    def run(w):
        vt = list(v_tc)
        vt[3] = w
        OUT, FL, OF = launch(t16(Q), t16(K), t16(V), torch.from_numpy(kv_len).to(dev), n, alpha, splits=2,
                             block_m=block_m, block_n=32, block_dv=32, k_tc=k_tc, v_tc=vt, pv_tier2=False)
        return [OUT.cpu(), FL.cpu(), OF.cpu(), _LAST_DEBUG["PN"].cpu().clone(), _LAST_DEBUG["PNE"].cpu().clone()]

    base = run(v_tc[3])
    every = run(v_tc[3] | 2)
    for a_, b_ in zip(base, every):
        assert torch.equal(a_, b_)
    hidden = run(v_tc[3] & 1)
    assert not torch.equal(base[4], hidden[4])
    flags = np.maximum(base[1].amax(dim=(0, 2)).numpy(), base[2].amax(dim=1).numpy())
    got = (base[0].numpy() & 0xFFFF).astype(np.uint16)
    for r in np.flatnonzero(flags == 0):
        L = int(kv_len[r])
        assert np.array_equal(got[r], attention_row(Q[r], K[:L], V[:L], alpha)), r


@pytest.mark.parametrize("block_m", [16, 4, 2])
def test_zero_digit_planes_skipped_without_changing_bits(block_m):
    """DESIGN D35: with plane_skip, tier 1 does not load a key's K digit plane 0 (KLOST bit 3),
    planes 0 and 1 (bit 4) or V digit plane 0 (V flag bit 2) when its flags say they are all zero.
    The stored bits must say exactly that. Skipping must give the same bits, flags and P·V
    partials as loading every plane. Setting the bits on every key must change the partials:
    the planes really are skipped through the bits."""
    import torch

    from exactattn.triton_kernels import _LAST_DEBUG, launch, tc_slices, tc_v_slices

    rng = np.random.default_rng(zlib.crc32(f"planes/{block_m}".encode()))
    d, dv, R, n = 64, 32, 8, 96
    Q, K, V = bf16(rng, (R, d)), bf16(rng, (n, d)), bf16(rng, (n, dv))
    K[::7, 5] = K[::7, 5] + (8 << 7)           # 2^8 x one element: the key's small elements reach plane 0
    short = np.array([0x3F80, 0x3FC0, 0x4000, 0x3F40], dtype=np.uint16)   # 1, 1.5, 2, 0.75
    sign = (rng.integers(0, 2, size=(n, d)) << 15).astype(np.uint16)
    K[3::6] = (short[rng.integers(0, 4, size=(n, d))] | sign)[3::6]       # these use only the top planes
    V[3::6] = (short[rng.integers(0, 4, size=(n, dv))] | sign[:, :dv])[3::6]
    kv_len = rng.integers(n // 2, n + 1, size=R).astype(np.int32)
    alpha = default_alpha(d)
    dev = torch.device(DEVICE)

    def t16(x):
        return torch.from_numpy(np.ascontiguousarray(x).view(np.int16)).to(dev)

    k_tc, v_tc = tc_slices(K, 4, dev), tc_v_slices(V, 3, dev)
    kx, vx = k_tc[0].cpu().numpy(), v_tc[0].cpu().numpy()
    kz0, kz1 = ~(kx[0] != 0).any(axis=1), ~(kx[:2] != 0).any(axis=(0, 2))
    vz0 = ~(vx[0] != 0).any(axis=1)
    kw, vw = k_tc[3].cpu().numpy(), v_tc[3].cpu().numpy()
    assert np.array_equal((kw >> 3) & 1, kz0.astype(np.int32))
    assert np.array_equal((kw >> 4) & 1, kz1.astype(np.int32))
    assert np.array_equal((vw >> 2) & 1, vz0.astype(np.int8))
    assert 0 < kz0.sum() < n and 0 < kz1.sum() < kz0.sum() and 0 < vz0.sum() < n, (kz0.sum(), kz1.sum(), vz0.sum())

    def run(skip, kflags=None, vflags=None):
        kt, vt = list(k_tc), list(v_tc)
        if kflags is not None:
            kt[3] = kflags
        if vflags is not None:
            vt[3] = vflags
        OUT, FL, OF = launch(t16(Q), t16(K), t16(V), torch.from_numpy(kv_len).to(dev), n, alpha, splits=2,
                             block_m=block_m, block_n=32, block_dv=32, k_tc=kt, v_tc=vt, pv_tier2=False,
                             plane_skip=skip)
        return [OUT.cpu(), FL.cpu(), OF.cpu(), _LAST_DEBUG["PN"].cpu().clone(), _LAST_DEBUG["PNE"].cpu().clone()]

    base = run(False)
    skip = run(True)
    for a_, b_ in zip(base, skip):
        assert torch.equal(a_, b_)
    assert not torch.equal(base[3], run(True, kflags=k_tc[3] | 24)[3])    # K planes 0 and 1 dropped
    assert not torch.equal(base[3], run(True, vflags=v_tc[3] | 4)[3])     # V plane 0 dropped
    flags = np.maximum(base[1].amax(dim=(0, 2)).numpy(), base[2].amax(dim=1).numpy())
    got = (base[0].numpy() & 0xFFFF).astype(np.uint16)
    assert (flags == 0).any()
    for r in np.flatnonzero(flags == 0):
        L = int(kv_len[r])
        assert np.array_equal(got[r], attention_row(Q[r], K[:L], V[:L], alpha)), r


@pytest.mark.parametrize("block_m", [2, 16])
def test_l2_prefetch_keeps_pv_bits(block_m):
    """DESIGN D38: tier 1's L2 prefetch of the tiles ahead is a hint, so every mode of it (off,
    per-key words, words and digit rows, plus program-start hints (D39)) must give the same bits, flags and P·V partials. The keys
    mix skippable planes (D35) and lost V elements (D33), so the prefetch masks matter, and each
    KV split spans several 32-key tiles, so the prefetch distance does. On NVIDIA the default must
    be mode 3 for row blocks under 16 rows and off for 16 (D39); the CPU interpreter turns it off."""
    import torch

    from exactattn.triton_kernels import _LAST_DEBUG, launch, tc_slices, tc_v_slices

    rng = np.random.default_rng(zlib.crc32(f"prefetch/{block_m}".encode()))
    d, dv, R, n = 64, 32, 8, 300
    Q, K, V = bf16(rng, (R, d)), bf16(rng, (n, d)), bf16(rng, (n, dv), "wide")
    short = np.array([0x3F80, 0x3FC0, 0x4000, 0x3F40], dtype=np.uint16)   # 1, 1.5, 2, 0.75
    sign = (rng.integers(0, 2, size=(n, d)) << 15).astype(np.uint16)
    K[3::5] = (short[rng.integers(0, 4, size=(n, d))] | sign)[3::5]       # top K planes only
    V[2::5] = (short[rng.integers(0, 4, size=(n, dv))] | sign[:, :dv])[2::5]
    kv_len = rng.integers(n // 2, n + 1, size=R).astype(np.int32)
    kv_len[0] = n
    alpha = default_alpha(d)
    dev = torch.device(DEVICE)

    def t16(x):
        return torch.from_numpy(np.ascontiguousarray(x).view(np.int16)).to(dev)

    k_tc, v_tc = tc_slices(K, 4, dev), tc_v_slices(V, 3, dev)
    vw = v_tc[3].cpu().numpy()
    assert ((vw & 2) != 0).any() and ((vw & 4) != 0).any()

    def run(pf, dist=2):
        OUT, FL, OF = launch(t16(Q), t16(K), t16(V), torch.from_numpy(kv_len).to(dev), n, alpha, splits=2,
                             block_m=block_m, block_n=32, block_dv=32, k_tc=k_tc, v_tc=v_tc, pv_tier2=False,
                             prefetch=pf, prefetch_dist=dist)
        got = _LAST_DEBUG["prefetch"]
        return got, [OUT.cpu(), FL.cpu(), OF.cpu(), _LAST_DEBUG["PN"].cpu().clone(),
                     _LAST_DEBUG["PNE"].cpu().clone()]

    nvidia = dev.type == "cuda" and torch.version.hip is None
    mode, base = run(0)
    assert mode == 0
    mode, dflt = run(None)
    assert mode == (3 if nvidia and block_m < 16 else 0)
    for pf, dist in ((1, 2), (2, 2), (2, 1), (2, 3), (3, 1), (3, 2), (3, 3), (3, 4)):
        mode, got = run(pf, dist)
        assert mode == (pf if nvidia else 0)
        for a_, b_ in zip(base, got):
            assert torch.equal(a_, b_), (pf, dist)
    for a_, b_ in zip(base, dflt):
        assert torch.equal(a_, b_)
    flags = np.maximum(base[1].amax(dim=(0, 2)).numpy(), base[2].amax(dim=1).numpy())
    out = (base[0].numpy() & 0xFFFF).astype(np.uint16)
    assert (flags == 0).any()
    for r in np.flatnonzero(flags == 0):
        L = int(kv_len[r])
        assert np.array_equal(out[r], attention_row(Q[r], K[:L], V[:L], alpha)), r


@pytest.mark.parametrize("pv", [True, False])
@pytest.mark.parametrize("block_m", [4, 1])
def test_zero_digit_plane_tiles_skip_mmas_without_changing_bits(block_m, pv):
    """DESIGN D36: with tile_skip, a K digit plane that no key of a 32-key tile uses also skips
    its MMAs. The data has tiles where every key leaves plane 0 unused, tiles where every key
    leaves planes 0 and 1 unused, and mixed tiles. Bits, flags and partials must equal both the
    per-key skip alone and loading every plane, and certified rows must equal the reference."""
    import torch

    from exactattn.triton_kernels import _LAST_DEBUG, launch, tc_slices, tc_v_slices

    rng = np.random.default_rng(zlib.crc32(f"tiles/{block_m}/{pv}".encode()))
    d, dv, R, n, bn = 64, 32, 8, 192, 32
    Q, K, V = bf16(rng, (R, d)), bf16(rng, (n, d)), bf16(rng, (n, dv))
    short = np.array([0x3F80, 0x3FC0, 0x4000, 0x3F40], dtype=np.uint16)   # 1, 1.5, 2, 0.75
    sign = (rng.integers(0, 2, size=(n, d)) << 15).astype(np.uint16)
    K[32:64] = (short[rng.integers(0, 4, size=(32, d))] | sign[32:64])   # tile 1: planes 0 and 1 unused
    K[0:32:5, 5] = K[0:32:5, 5] + (8 << 7)                              # tile 0: some keys use plane 0
    K[128:160:9, 7] = K[128:160:9, 7] + (8 << 7)                        # tile 4 too
    kv_len = rng.integers(n - 40, n + 1, size=R).astype(np.int32)
    kv_len[0] = n
    alpha = default_alpha(d)
    dev = torch.device(DEVICE)

    def t16(x):
        return torch.from_numpy(np.ascontiguousarray(x).view(np.int16)).to(dev)

    k_tc = tc_slices(K, 4, dev)
    v_tc = tc_v_slices(V, 3, dev) if pv else None
    kw = k_tc[3].cpu().numpy().reshape(-1, bn)
    t0 = ((kw >> 3) & 1).all(axis=1)          # tiles where no key uses plane 0
    t01 = ((kw >> 4) & 1).all(axis=1)         # ... nor plane 1
    assert t01[1] and not t0[0] and not t0[4], (t0, t01)
    assert (t0 & ~t01).any(), (t0, t01)       # a randn tile with plane 0 unused but plane 1 used

    def run(skip, tile):
        OUT, FL, OF = launch(t16(Q), t16(K), t16(V), torch.from_numpy(kv_len).to(dev), n, alpha, splits=2,
                             block_m=block_m, block_n=bn, block_dv=32, k_tc=k_tc, v_tc=v_tc, pv_tier2=False,
                             plane_skip=skip, tile_skip=tile)
        return [OUT.cpu(), FL.cpu(), OF.cpu()] + ([_LAST_DEBUG["PN"].cpu().clone()] if pv else [])

    base = run(False, False)
    for got_ in (run(True, False), run(True, True)):
        for a_, b_ in zip(base, got_):
            assert torch.equal(a_, b_)
    flags = np.maximum(base[1].amax(dim=(0, 2)).numpy(), base[2].amax(dim=1).numpy())
    got = (base[0].numpy() & 0xFFFF).astype(np.uint16)
    assert (flags == 0).any()
    for r in np.flatnonzero(flags == 0):
        L = int(kv_len[r])
        assert np.array_equal(got[r], attention_row(Q[r], K[:L], V[:L], alpha)), r


@pytest.mark.parametrize("mode", ["row", "split"])
@pytest.mark.parametrize("case", ["all", "mixed"])
@pytest.mark.parametrize("block_m", [16, 2])
def test_deferred_score_recompute_changes_no_bits(case, block_m, mode):
    """DESIGN D28: tier 1 skips the windowed score recompute and tier 2 reruns those rows whole.
    Outputs and flags must equal the non-deferred launch's and certified rows the reference.
    Real Qwen3 rows: at 2 q digits every row has an uncertified score ("all"); at 3 digits none
    does, so "mixed" scales one q element of every other row by 2^12, which costs those rows
    their low bits. The rows deferred must be exactly those. "row" reruns a deferred row over
    every split, "split" only over the splits it was deferred in."""
    import os

    from exactattn.triton_kernels import _LAST_DEBUG

    z = np.load(os.path.join(os.path.dirname(__file__), "..", "fixtures", "qwen3_0.6b_heads.npz"))
    q, k, v, alpha = z["q_27_11"], z["k_27_11"], z["v_27_11"][:, :32], np.float32(z["alpha_27_11"])
    rows = np.arange(300, 316)
    Q, kv_len = q[rows].copy(), rows + 1
    K, V = k[: int(kv_len.max())], v[: int(kv_len.max())]
    if case == "all":
        sq, expect = 2, np.ones(len(rows), bool)
    else:
        sq, expect = 3, np.arange(len(rows)) % 2 == 0
        e = (Q[::2, 0] >> 7) & 0xFF
        assert ((e > 0) & (e + 12 < 255)).all()
        Q[::2, 0] += np.uint16(12 << 7)
    kw = dict(splits=2, block_m=block_m, block_n=32, block_dv=32, device=DEVICE, fallback=False, use_tc=True,
              use_tc_pv=True, sq=sq)
    ref_out, ref_flags = attention_triton(Q, K, V, alpha, kv_len, **kw)
    got, flags = attention_triton(Q, K, V, alpha, kv_len, defer_scores=mode, **kw)
    deferred = _LAST_DEBUG["defer_flags"].amax(dim=0).cpu().numpy() > 0
    assert np.array_equal(deferred, expect), deferred
    assert np.array_equal(flags, ref_flags)
    ok = flags == 0
    assert np.array_equal(got[ok], ref_out[ok])   # flagged rows' outputs are not defined
    assert (flags == 0).sum() >= len(flags) // 2, flags
    for i in np.flatnonzero(flags == 0):
        L = int(kv_len[i])
        assert np.array_equal(got[i], attention_row(Q[i], K[:L], V[:L], alpha)), i


@pytest.mark.parametrize("case", ["few", "many"])
@pytest.mark.parametrize("block_m", [16, 2])
def test_column_score_recompute_changes_no_bits(case, block_m):
    """DESIGN D30: a tile whose uncertified tensor-core scores sit in at most col_fallback key
    columns recomputes just those keys. Outputs and flags must equal the whole-tile recompute's
    (col_fallback=0) and certified rows the reference. "few": 4 keys made to lose bits when sliced
    (one element 2^-40, far below the key's largest), two of them in one 32-key tile, so the
    column path runs for one and for two columns. Without any recompute their rows are flagged.
    "many": at 2 q digits every row loses bits, so tiles have more than 4 such columns and take
    the whole-tile path."""
    import os

    from exactattn.formats import float_to_bf16_bits

    z = np.load(os.path.join(os.path.dirname(__file__), "..", "fixtures", "qwen3_0.6b_heads.npz"))
    q, k, v, alpha = z["q_27_11"], z["k_27_11"], z["v_27_11"][:, :32], np.float32(z["alpha_27_11"])
    rows = np.arange(300, 316)
    Q, kv_len = q[rows].copy(), rows + 1
    K, V = k[: int(kv_len.max())].copy(), v[: int(kv_len.max())]
    sq = 4 if case == "few" else 2
    if case == "few":
        K[[40, 64, 70, 200], 5] = float_to_bf16_bits(np.full(4, 2.0 ** -40))
    kw = dict(splits=2, block_m=block_m, block_n=32, block_dv=32, device=DEVICE, fallback=False, use_tc=True,
              use_tc_pv=True, sq=sq)
    whole, wflags = attention_triton(Q, K, V, alpha, kv_len, col_fallback=0, **kw)
    got, flags = attention_triton(Q, K, V, alpha, kv_len, **kw)
    assert np.array_equal(flags, wflags)
    ok = flags == 0
    assert np.array_equal(got[ok], whole[ok])     # flagged rows' outputs are not defined
    if case == "few":
        _, nf = attention_triton(Q, K, V, alpha, kv_len, tc_fallback=False, **kw)
        assert nf.all(), nf                       # every row sees the lossy keys
        assert ok.all(), flags
    for i in np.flatnonzero(ok):
        L = int(kv_len[i])
        assert np.array_equal(got[i], attention_row(Q[i], K[:L], V[:L], alpha)), i


@pytest.mark.parametrize("case", ["lossy", "qlost", "many", "risky", "bad"])
def test_lean_verify_loop_changes_no_bits(case):
    """DESIGN D41: the lean 16-row loop (one rounding per score, paired row reductions, flags and
    overflow checks reduced once per program) must give the same outputs,
    flags and tier-1 partials as the loop before it. "lossy": keys that lose bits when sliced (the
    column recompute). "qlost": rows of q that lose bits at 3 digits (their scores have a nonzero
    bound). "many": 2 q digits, so tiles take the whole-tile recompute. "risky": seed 1 has one
    weight integer exp2 cannot certify (row 1, key 210), so a tile takes the float64 fallback.
    "bad": a NaN key and an inf value, flagged from the loop's per-key flags."""
    from exactattn.triton_kernels import _LAST_DEBUG

    Q, K, V, alpha, kv_len, sq = _lean_case(case)
    kw = dict(splits=2, block_m=16, block_n=64, block_dv=32, device=DEVICE, fallback=False, use_tc=True,
              use_tc_pv=True, sq=sq)
    names = ("PR", "PZ", "PZE", "PNR", "PN", "PNE", "split_flags")
    res = {}
    for lean in (False, True):
        # Per-tile anchors: fixed anchors (DESIGN D43) give other partials, tested below.
        out, flags = attention_triton(Q, K, V, alpha, kv_len, lean=lean, fixed_anchor=False, **kw)
        assert _LAST_DEBUG["lean"] == lean
        res[lean] = (out, flags, [_LAST_DEBUG[x].cpu().numpy().copy() for x in names])
    assert np.array_equal(res[True][1], res[False][1])
    ok = res[True][1] == 0
    assert np.array_equal(res[True][0][ok], res[False][0][ok])
    for x, a, b in zip(names, res[False][2], res[True][2]):
        assert np.array_equal(a, b), x
    if case == "bad":
        assert ok.sum() == (kv_len <= 100).sum(), res[True][1]
    else:
        assert ok.all(), res[True][1]
    for i in np.flatnonzero(ok)[:4]:
        L = int(kv_len[i])
        assert np.array_equal(res[True][0][i], attention_row(Q[i], K[:L], V[:L], alpha)), i


def _lean_case(case):
    """Inputs of test_lean_verify_loop_changes_no_bits: (Q, K, V, alpha, kv_len, sq)."""
    import os

    from exactattn.formats import float_to_bf16_bits

    sq = 4
    if case in ("lossy", "qlost", "many"):
        z = np.load(os.path.join(os.path.dirname(__file__), "..", "fixtures", "qwen3_0.6b_heads.npz"))
        q, k, v, alpha = z["q_27_11"], z["k_27_11"], z["v_27_11"][:, :32], np.float32(z["alpha_27_11"])
        rows = np.arange(300, 316)
        Q, kv_len = q[rows].copy(), rows + 1
        K, V = k[: int(kv_len.max())].copy(), v[: int(kv_len.max())]
        if case == "lossy":
            K[[40, 64, 70, 200], 5] = float_to_bf16_bits(np.full(4, 2.0 ** -40))
        elif case == "qlost":
            sq = 3
            Q[::2, 0] += np.uint16(12 << 7)
        else:
            sq = 2
    else:
        d, n = 64, 512
        rng = np.random.default_rng(1)
        Q, K = bf16(rng, (16, d), "normal", 2.0), bf16(rng, (n, d), "normal", 2.0)
        V = bf16(rng, (n, 32), "normal")
        alpha = default_alpha(d)
        kv_len = np.full(16, n) if case == "risky" else np.arange(16) * 30 + 40
        if case == "bad":
            K[100, 7] = 0x7FC0                                  # NaN in key 100
            V[300, 3] = 0x7F80                                  # +inf in value 300
        if case == "ramp":
            # Scores that rise along the keys, so later tiles exceed the anchors set by earlier
            # ones (DESIGN D43): q and every key share a direction whose weight grows with the key.
            K[:, 0] = float_to_bf16_bits(np.linspace(-6.0, 6.0, n).astype(np.float32))
            Q[:, 0] = float_to_bf16_bits(np.full(16, 4.0, np.float32))
    return Q, K, V, alpha, kv_len, sq


def _overlap(lo1, w1, e1, lo2, w2, e2):
    """Whether [lo1, lo1 + w1] 2^e1 and [lo2, lo2 + w2] 2^e2 (Python ints) meet."""
    m = min(e1, e2)
    a1, b1 = lo1 << (e1 - m), (lo1 + w1) << (e1 - m)
    a2, b2 = lo2 << (e2 - m), (lo2 + w2) << (e2 - m)
    return a1 <= b2 and a2 <= b1


@pytest.mark.parametrize("case", ["lossy", "qlost", "many", "risky", "bad", "ramp"])
@pytest.mark.parametrize("headroom", [4, 0])
def test_fixed_anchor_partials_enclose_the_same_sums(case, headroom):
    """DESIGN D43: tier 1 with anchors fixed per split must certify the same rows with the same
    outputs (the reference's) as the per-tile anchors of D41, and its partials must be valid
    enclosures of the same exact Z and N: every Z and N interval must meet the per-tile loop's, and
    an empty channel (exactly zero) must be one in both. "ramp" makes later tiles exceed the
    anchors, so they move mid-split; headroom 0 makes that happen on most tiles."""
    from exactattn.triton_kernels import _LAST_DEBUG

    Q, K, V, alpha, kv_len, sq = _lean_case(case)
    kw = dict(splits=2, block_m=16, block_n=64, block_dv=32, device=DEVICE, fallback=False, use_tc=True,
              use_tc_pv=True, sq=sq)
    names = ("PR", "PZ", "PZE", "PNR", "PN", "PNE")
    res = {}
    for fa in (False, True):
        out, flags = attention_triton(Q, K, V, alpha, kv_len, fixed_anchor=fa, anchor_headroom=headroom, **kw)
        assert _LAST_DEBUG["fixed_anchor"] == fa
        res[fa] = (out, flags, [_LAST_DEBUG[x].cpu().numpy().copy() for x in names])
    assert np.array_equal(res[True][1], res[False][1])
    ok = res[True][1] == 0
    assert np.array_equal(res[True][0][ok], res[False][0][ok])
    if case == "bad":
        assert ok.sum() == (kv_len <= 100).sum(), res[True][1]
    else:
        assert ok.all(), res[True][1]
    for i in np.flatnonzero(ok)[:4]:
        L = int(kv_len[i])
        assert np.array_equal(res[True][0][i], attention_row(Q[i], K[:L], V[:L], alpha)), i
    NEG = -(1 << 60)
    (R0, Z0, ZE0, NR0, N0, NE0), (R1, Z1, ZE1, NR1, N1, NE1) = res[False][2], res[True][2]
    fz, fn = int(_LAST_DEBUG["fz"]), int(_LAST_DEBUG["fn"])
    # Splits that see a NaN or inf have no defined partial; compare the others.
    bad = res[False][1] != 0
    for s in range(R0.shape[0]):
        for r in range(R0.shape[1]):
            if bad[r]:
                continue
            assert (R0[s, r] > NEG // 2) == (R1[s, r] > NEG // 2), (s, r)
            if R0[s, r] <= NEG // 2:
                continue
            assert ZE1[s, r] >= 0 and Z1[s, r] > 0, (s, r)
            assert _overlap(int(Z0[s, r]), int(ZE0[s, r]), int(R0[s, r]) - fz,
                            int(Z1[s, r]), int(ZE1[s, r]), int(R1[s, r]) - fz), (s, r)
            for c in range(N0.shape[2]):
                e0, e1 = NR0[s, r, c] > NEG // 2, NR1[s, r, c] > NEG // 2
                if not e0 or not e1:
                    # An empty channel is exactly zero: the other loop must enclose zero.
                    if e0:
                        assert N0[s, r, c] <= 0 <= N0[s, r, c] + NE0[s, r, c], (s, r, c)
                    if e1:
                        assert N1[s, r, c] <= 0 <= N1[s, r, c] + NE1[s, r, c], (s, r, c)
                    continue
                assert NE1[s, r, c] >= 0
                assert _overlap(int(N0[s, r, c]), int(NE0[s, r, c]), int(NR0[s, r, c]) - fn,
                                int(N1[s, r, c]), int(NE1[s, r, c]), int(NR1[s, r, c]) - fn), (s, r, c)


@pytest.mark.parametrize("block_m", [16, 4, 2])
def test_pv_fully_lost_v_channel_is_not_dropped(block_m):
    """A V element far below its row's largest one loses every bit in block fixed point: all its
    digits are 0 and only the lost mask says it is there. A channel made only of such elements must
    count as having terms (DESIGN D24): before, tensor-core P·V returned it as an exact 0 and
    certified a wrong output. Tier 1 must flag it, and tier 2 must recover the exact bits. block_m
    16, 4 and 2 cover _tc_pv's three packings (one slot per MMA, several groups, one group)."""
    from exactattn.formats import float_to_bf16_bits

    rng = np.random.default_rng(5)
    d, dv, R, n = 64, 32, 16, 40
    Q = float_to_bf16_bits(rng.standard_normal((R, d)))
    K = float_to_bf16_bits(rng.standard_normal((n, d)))
    v = rng.standard_normal((n, dv))
    v[:, 0], v[:, 1] = 1.0, 2.0 ** -40            # channel 1 is 2^-40 of channel 0 on every key
    V = float_to_bf16_bits(v)
    kv_len = rng.integers(1, n + 1, size=R)
    alpha = default_alpha(d)
    kw = dict(splits=2, block_m=block_m, block_n=32, block_dv=32, device=DEVICE, fallback=False,
              use_tc=True, use_tc_pv=True)
    got1, f1 = attention_triton(Q, K, V, alpha, kv_len, pv_tier2=False, **kw)
    got2, f2 = attention_triton(Q, K, V, alpha, kv_len, **kw)
    assert f1.all(), f1                           # tier 1 cannot certify channel 1
    assert not f2.any(), f2                       # tier 2's int64 P·V can
    for r in range(R):
        L = int(kv_len[r])
        ref = attention_row(Q[r], K[:L], V[:L], alpha)
        assert ref[1] != 0
        assert np.array_equal(got2[r], ref), r


@pytest.mark.parametrize("kind,block_dv", [("normal", 32), ("outlier", 32), ("normal", 64)])
def test_pv_tier2_recovers_uncertified_pairs(kind, block_dv):
    """Tier 2 (DESIGN D12): pairs that tensor-core P·V cannot certify are recomputed on the device
    with int64 P·V. "wide" V (48-bit exponent spread per row) defeats 3 V digits on most rows, so
    tier 1 alone flags many; with tier 2 the flags fall to what the int64 path alone leaves, and
    every certified row is still bit-exact. block_dv 64 makes tier 2 rerun 32-channel blocks inside
    the tier-1 blocks (DESIGN D19), and under the interpreter each tier-2 program strides over
    several work items (DESIGN D23)."""
    rng = np.random.default_rng(zlib.crc32(f"tier2/{kind}".encode()))
    d, dv, R, n = 64, 64, 16, 100
    Q, K, V = bf16(rng, (R, d), kind), bf16(rng, (n, d), kind), bf16(rng, (n, dv), "wide")
    kv_len = rng.integers(1, n + 1, size=R)
    alpha = default_alpha(d)
    kw = dict(splits=2, block_m=16, block_n=16, block_dv=block_dv, device=DEVICE, fallback=False, use_tc=True)
    _, f1 = attention_triton(Q, K, V, alpha, kv_len, use_tc_pv=True, pv_tier2=False, **kw)
    got, f2 = attention_triton(Q, K, V, alpha, kv_len, use_tc_pv=True, **kw)
    _, f64 = attention_triton(Q, K, V, alpha, kv_len, **kw)
    assert f1.sum() >= R // 4, f1            # not vacuous: tier 1 really leaves work for tier 2
    assert not (f2 & ~f1).any()               # tier 2 never flags a row tier 1 certified
    assert f2.sum() <= f64.sum() < f1.sum(), (f1, f2, f64)
    for r in np.flatnonzero(f2 == 0):
        L = int(kv_len[r])
        assert np.array_equal(got[r], attention_row(Q[r], K[:L], V[:L], alpha)), r


@pytest.mark.parametrize("mode", ["int64", "tc", "tcpv"])
def test_segments_equal_separate_launches(mode):
    """Batched launch over G segments (sequence x KV head) gives, row for row, the bits and flags
    of one launch per segment, and certified rows match the reference."""
    import torch

    from exactattn.formats import float_to_bf16_bits
    from exactattn.triton_kernels import launch, tc_slices, tc_v_slices

    rng = np.random.default_rng(zlib.crc32(f"segments/{mode}".encode()))
    G, r_seg, n_seg, d, dv = 3, 5, 70, 64, 32

    def compact(shape):
        return float_to_bf16_bits(rng.choice([-1.0, 1.0], size=shape) * np.exp2(rng.uniform(-6, 1, size=shape)))

    Q, K, V = compact((G, r_seg, d)), compact((G, n_seg, d)), compact((G, n_seg, dv))
    kv_len = rng.integers(1, n_seg + 1, size=(G, r_seg)).astype(np.int32)
    alpha = default_alpha(d)
    dev = torch.device(DEVICE)

    def t16(x):
        return torch.from_numpy(np.ascontiguousarray(x).view(np.int16)).to(dev)

    def kw(q, k, v):
        out = {}
        if mode != "int64":
            out.update(q_tc=tc_slices(q, 3, dev), k_tc=tc_slices(k, 4, dev))
        if mode == "tcpv":
            out.update(v_tc=tc_v_slices(v, 3, dev))
        return out

    maxlen = int(kv_len.max())
    OUT, FL, OF = launch(t16(Q), t16(K), t16(V), torch.from_numpy(kv_len).to(dev), maxlen, alpha, splits=2,
                         block_m=16, block_n=32, block_dv=32,
                         **kw(Q.reshape(-1, d), K.reshape(-1, d), V.reshape(-1, dv)))
    got = (OUT.cpu().numpy() & 0xFFFF).astype(np.uint16)
    flags = np.maximum(FL.amax(dim=(0, 2)).cpu().numpy(), OF.amax(dim=1).cpu().numpy()).reshape(G, r_seg)
    for g in range(G):
        o, fl, of = launch(t16(Q[g]), t16(K[g]), t16(V[g]), torch.from_numpy(kv_len[g]).to(dev), maxlen, alpha,
                           splits=2, block_m=16, block_n=32, block_dv=32, **kw(Q[g], K[g], V[g]))
        f1 = np.maximum(fl.amax(dim=(0, 2)).cpu().numpy(), of.amax(dim=1).cpu().numpy())
        assert np.array_equal(flags[g], f1), g
        assert np.array_equal(got[g], (o.cpu().numpy() & 0xFFFF).astype(np.uint16)), g
        for r in range(r_seg):
            if flags[g, r] == 0:
                L = int(kv_len[g, r])
                assert np.array_equal(got[g, r], attention_row(Q[g, r], K[g, :L], V[g, :L], alpha)), (g, r)
    assert (flags == 0).sum() >= G * r_seg - 1, flags


@pytest.mark.parametrize("kind", KINDS)
def test_device_q_slicing_matches_numpy(kind):
    """tc_slices_device (per-step q slicing on the GPU) equals the numpy slicer exactly; l1 is a
    float upper bound whose summation order may differ, so it is compared to a relative 1e-12."""
    import torch

    from exactattn.triton_kernels import tc_slices, tc_slices_device, tc_v_slices, tc_v_slices_device

    rng = np.random.default_rng(zlib.crc32(f"qslice/{kind}".encode()))
    x = bf16(rng, (37, 128), kind)
    x[3] = 0                                     # all-zero row
    for S in (3, 4):
        ref = tc_slices(x, S, torch.device("cpu"))
        got = tc_slices_device(torch.from_numpy(x.view(np.int16)).to(DEVICE), S)
        assert torch.equal(got[0].cpu(), ref[0]) and torch.equal(got[1].cpu(), ref[1])
        assert torch.equal(got[3].cpu(), ref[3])
        # got[2] is the integer error bound made from l1 (DESIGN D32): a 1e-12 difference in l1
        # can move its ceiling by one.
        assert (got[2].cpu() - ref[2]).abs().max() <= 1
        vref = tc_v_slices(x, S, torch.device("cpu"))
        vgot = tc_v_slices_device(torch.from_numpy(x.view(np.int16)).to(DEVICE), S)
        for a_, b_ in zip(vgot, vref):
            assert torch.equal(a_.cpu(), b_)


@triton.jit
def _q_bound_probe(Q, LSB, ERR, D: tl.constexpr, BM: tl.constexpr, SQ: tl.constexpr):
    r = tl.arange(0, BM)
    dd = tl.arange(0, D)
    qm, qe, _qb = _decode_bf16(tl.load(Q + r[:, None] * D + dd[None, :]))
    _q0, _q1, _q2, _q3, lsb, qerr, _ql = _slice_q(qm, qe, SQ, 1, BM, D)
    tl.store(LSB + r, lsb)
    tl.store(ERR + r, qerr)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("sq", [3, 4])
def test_q_l1_bound_is_tight_integer(kind, sq):
    """DESIGN D32: _slice_q bounds |q|_1 * 2^-lsb in integer arithmetic. The bound must be at
    least the exact value's ceiling, at most one more, and never above the float64 bound it
    replaced (ceil(l1 * 2^-lsb * (1 + 2^-40)) + 1, with l1 from slices.slice_rows), so nothing that
    bound certified becomes uncertified."""
    from fractions import Fraction
    from math import ceil

    import torch

    from exactattn.slices import slice_rows

    rng = np.random.default_rng(zlib.crc32(f"qbound/{kind}/{sq}".encode()))
    D, BM = 128, 32
    x = bf16(rng, (BM, D), kind)
    x[3] = 0                                                  # all-zero row
    x[5, :] = 0
    x[5, 7] = 0x0001                                          # one subnormal element
    x[6, 1:] = x[6, 1:] >> 2 & 0x00FF                         # one large element, the rest tiny
    lsb_t = torch.empty(BM, dtype=torch.int64, device=DEVICE)
    err_t = torch.empty(BM, dtype=torch.int64, device=DEVICE)
    _q_bound_probe[(1,)](torch.from_numpy(x.view(np.int16)).to(DEVICE), lsb_t, err_t, D=D, BM=BM, SQ=sq)
    lsb, err = lsb_t.cpu().numpy(), err_t.cpu().numpy()
    _, lsb_np, l1_np, _ = slice_rows(x, sq)
    for r in range(BM):
        b = x[r].astype(np.int64)
        ex, fr = (b >> 7) & 0xFF, b & 0x7F
        if (ex == 0xFF).any():
            continue                                          # NaN/inf rows are flagged, not bounded
        am = np.where(ex != 0, fr | 0x80, fr)
        e = np.where(ex != 0, ex - 134, -133)
        if not am.any():
            assert err[r] == 0, r
            continue
        assert lsb[r] == lsb_np[r], r
        exact = sum(Fraction(int(a)) * Fraction(2) ** int(s - lsb[r]) for a, s in zip(am, e) if a)
        c = ceil(exact)
        old = ceil(float(l1_np[r]) * 2.0 ** -int(lsb[r]) * (1.0 + 2.0 ** -40)) + 1
        assert c <= err[r] <= c + 1, (r, c, err[r])
        assert err[r] <= old, (r, err[r], old)


def test_chunked_slicing_equals_one_piece():
    """Whole-cache slicing runs in row chunks to bound memory; the digits must not change."""
    import torch

    from exactattn.triton_kernels import _slice_rows_chunked, _slice_rows_device

    rng = np.random.default_rng(5)
    x = torch.from_numpy(bf16(rng, (53, 64), "outlier").view(np.int16)).to(DEVICE)
    for a_, b_ in zip(_slice_rows_chunked(x, 4, chunk_elems=7 * 64), _slice_rows_device(x, 4)):
        assert torch.equal(a_, b_)


@pytest.mark.parametrize("mode", ["int64", "tc", "tcpv"])
def test_nan_inf_inputs_are_flagged(mode):
    """A NaN key or an inf value must flag exactly the rows that can see it, in every mode. The
    tensor-core paths take this from flags made at cache write, not from decoding K and V."""
    rng = np.random.default_rng(17)
    d, dv, R, n = 64, 32, 16, 80
    Q, K, V = bf16(rng, (R, d), "normal"), bf16(rng, (n, d), "normal"), bf16(rng, (n, dv), "normal")
    kv_len = np.arange(R) * 5 + 3                              # 3 .. 78
    alpha = default_alpha(d)
    kw = dict(splits=2, block_m=16, block_n=16, block_dv=16, device=DEVICE, fallback=False,
              use_tc=mode != "int64", use_tc_pv=mode == "tcpv")
    _, clean = attention_triton(Q, K, V, alpha, kv_len, **kw)
    Kb, Vb = K.copy(), V.copy()
    Kb[40, 7] = 0x7FC0                                         # NaN in key 40
    Vb[60, 3] = 0x7F80                                         # +inf in value 60
    _, f = attention_triton(Q, Kb, Vb, alpha, kv_len, **kw)
    sees = kv_len > 40
    assert f[sees].all(), (f, kv_len)
    assert np.array_equal(f[~sees], clean[~sees])


@pytest.mark.parametrize("mode", ["int64", "tc", "tcpv"])
def test_row_block_size_does_not_change_bits(mode):
    """Small row blocks (decode: 2 query heads per KV head) pack digit slices into the 16 MMA rows
    instead of padding (DESIGN D14). The row block is a tiling choice, so every size must give the
    same bits and the same flags."""
    rng = np.random.default_rng(zlib.crc32(f"blockm/{mode}".encode()))
    d, dv, R, n = 64, 64, 16, 90
    Q, K, V = bf16(rng, (R, d), "outlier"), bf16(rng, (n, d), "normal"), bf16(rng, (n, dv), "wide")
    kv_len = rng.integers(1, n + 1, size=R)
    alpha = default_alpha(d)
    kw = dict(splits=2, block_n=16, block_dv=32, device=DEVICE, fallback=False,
              use_tc=mode != "int64", use_tc_pv=mode == "tcpv")
    ref, f_ref = attention_triton(Q, K, V, alpha, kv_len, block_m=16, **kw)
    for bm in (1, 2, 4, 8):
        got, f = attention_triton(Q, K, V, alpha, kv_len, block_m=bm, **kw)
        assert np.array_equal(f, f_ref), (bm, f, f_ref)
        assert np.array_equal(got[f == 0], ref[f == 0]), bm
    for r in np.flatnonzero(f_ref == 0):
        L = int(kv_len[r])
        assert np.array_equal(ref[r], attention_row(Q[r], K[:L], V[:L], alpha)), r


def test_pv_key_tile_size_does_not_change_bits():
    """Tensor-core P·V on 64-key tiles (DESIGN D18) gives the same bits and flags as 32-key tiles,
    including at the int64 bound: equal weights (q = 0) on values that all have the largest bf16
    significand at one exponent, so every tile partial is close to block_n * 2^(7(sw + sv))."""
    rng = np.random.default_rng(zlib.crc32(b"keytile/tcpv"))
    d, dv, R, n = 64, 64, 8, 200
    alpha = default_alpha(d)
    kw = dict(splits=2, block_m=8, block_dv=32, device=DEVICE, fallback=False, use_tc=True, use_tc_pv=True)
    cases = [(bf16(rng, (R, d), "outlier"), bf16(rng, (n, d), "normal"), bf16(rng, (n, dv), "wide")),
             (np.zeros((R, d), np.uint16), bf16(rng, (n, d), "normal"),
              np.broadcast_to(np.where(np.arange(dv) % 2 == 0, 0x437F, 0xC37F), (n, dv)).astype(np.uint16))]  # +-255
    for Q, K, V in cases:
        kv_len = rng.integers(1, n + 1, size=R)
        kv_len[0] = n
        ref, f_ref = attention_triton(Q, K, V, alpha, kv_len, block_n=32, **kw)
        got, f = attention_triton(Q, K, V, alpha, kv_len, block_n=64, **kw)
        assert np.array_equal(f, f_ref), (f, f_ref)
        assert np.array_equal(got[f == 0], ref[f == 0])
        for r in np.flatnonzero(f == 0):
            L = int(kv_len[r])
            assert np.array_equal(got[r], attention_row(Q[r], K[:L], V[:L], alpha)), r
        assert (f == 0).sum() >= R // 2, f


@triton.jit
def _helper_probe(T, X, Q, QE, OM, OE, OR, OB, OF, NB: tl.constexpr):
    i = tl.arange(0, NB)
    m, e, r = _exp2_weight(tl.load(T + i), X)
    tl.store(OM + i, m)
    tl.store(OE + i, e)
    tl.store(OR + i, r.to(tl.int32))
    q = tl.load(Q + i)
    tl.store(OB + i, _bitlen(q))
    qe = tl.load(QE + i)
    tl.store(OF + i, _f32_bits(q & 0xFFFFFF, qe, (q & 1) != 0, qe > 104))


def test_kernel_integer_helpers_match_numpy():
    """_exp2_weight equals exp2.exp2_weight_int_np (M, E and risky, bit for bit), _bitlen is exact,
    and _f32_bits builds the same fp32 as numpy."""
    import torch

    from exactattn.exp2 import exp2_weight_int_np
    from exactattn.triton_kernels import _exp2_table_dev

    rng = np.random.default_rng(11)
    NB = 4096
    ts = np.float32(np.concatenate([rng.uniform(-60, 60, NB - 96), rng.uniform(-1e-6, 1e-6, 64),
                                    np.float32(2.0) ** -np.arange(20, 52)]))
    pw = np.concatenate([np.int64(1) << np.arange(63), (np.int64(1) << np.arange(1, 63)) - 1])
    qs = np.concatenate([pw, rng.integers(0, 1 << 62, NB - len(pw) - 1), [0]]).astype(np.int64)
    q24 = qs & 0xFFFFFF
    qes = np.where(q24 >= 1 << 23, rng.integers(-149, 106, NB), -149).astype(np.int64)
    dev = torch.device(DEVICE)
    outs = [torch.empty(NB, dtype=dt, device=dev) for dt in (torch.int64, torch.int64, torch.int32, torch.int64, torch.int32)]
    _helper_probe[(1,)](torch.from_numpy(ts).to(dev), _exp2_table_dev(dev), torch.from_numpy(qs).to(dev),
                torch.from_numpy(qes).to(dev), *outs, NB=NB)
    M, E, R, B, Fb = [o.cpu().numpy() for o in outs]
    m_ref, e_ref, r_ref = exp2_weight_int_np(ts)
    assert np.array_equal(M, m_ref) and np.array_equal(E, e_ref) and np.array_equal(R != 0, r_ref)
    assert np.array_equal(B, np.array([int(q).bit_length() for q in qs]))
    with np.errstate(over="ignore"):
        ref = (q24.astype(np.float64) * np.exp2(qes.astype(np.float64))).astype(np.float32)
    ref = np.where((qs & 1) != 0, -ref, ref)
    assert np.array_equal(Fb, ref.view(np.int32))


@triton.jit
def _exp2_fix_probe(T, VIS, EXP2T, OM, OE, OR, BM: tl.constexpr, BN: tl.constexpr, XCOL: tl.constexpr,
                    RESCUE: tl.constexpr):
    r = tl.arange(0, BM)[:, None]
    nn = tl.arange(0, BN)
    i = r * BN + nn[None, :]
    t = tl.load(T + i)
    vis = tl.load(VIS + i) != 0
    m, e, rk = _exp2_weight(t, EXP2T)
    # The fixed-anchor path's sequence (DESIGN D47): first column, the rest, tier 2's rescue.
    if XCOL > 0:
        nrc = tl.sum(tl.max((rk & vis).to(tl.int32), axis=0), axis=0)
        m, e, rk, jl = _exp2_cols(t, m, e, rk, vis, nn, -1, 2.0 ** -26, 1)
        if XCOL > 1:
            if nrc > 1:
                m, e, rk, jl = _exp2_cols(t, m, e, rk, vis, nn, jl, 2.0 ** -26, XCOL - 1)
        if RESCUE:
            if nrc > XCOL:
                m, e, rk = _exp2_fix(t, m, e, rk, 2.0 ** -26)
    else:
        m, e, rk = _exp2_fix(t, m, e, rk, 2.0 ** -26)
    tl.store(OM + i, m)
    tl.store(OE + i, e)
    tl.store(OR + i, rk.to(tl.int32))


@pytest.mark.parametrize("rescue", [False, True])
@pytest.mark.parametrize("ncols", [0, 1, 3, 6])
def test_exp2_fix_columns_same_bits(ncols, rescue):
    """Float64 exp2 for only the risky key columns (DESIGN D45, D46, D47) gives every visible weight the
    same M, E and risky bit as redoing the whole tile, with 0, 1, 3 and 6 risky columns, a column
    with two risky rows, a -0.0 score and an invisible risky weight outside the chosen columns. 6 is
    over the cap of 4: the 4 lowest columns are redone and the other two keep integer exp2's
    weights, still marked risky (their rows go to tier 2), unless rescue (tier 2) redoes the whole
    tile."""
    import torch

    from exactattn.exp2 import exp2_weight_int_np
    from exactattn.triton_kernels import _exp2_table_dev

    rng = np.random.default_rng(45 + ncols)
    cand = np.float32(rng.uniform(-40, 0, 1 << 21))
    pool = cand[exp2_weight_int_np(cand)[2]]
    assert len(pool) >= 16
    BM, BN = 16, 64
    t = np.float32(rng.uniform(-40, 0, (BM, BN)))
    t[exp2_weight_int_np(t)[2]] = np.float32(-1.5)
    t[0, 0] = np.float32(-0.0)
    vis = np.ones((BM, BN), dtype=np.int32)
    vis[:, 60:] = 0
    vis[12:, :] = 0
    cols = rng.choice(60, ncols, replace=False)
    k = 0
    for c in cols:
        t[rng.integers(0, 12), c] = pool[k]
        k += 1
    if ncols:
        t[(rng.integers(0, 12) + 5) % 12, cols[0]] = pool[k]
        k += 1
    t[14, 62] = pool[k]
    dev = torch.device(DEVICE)
    res = []
    for xcol in (4, 0):
        outs = [torch.empty((BM, BN), dtype=dt, device=dev) for dt in (torch.int64, torch.int64, torch.int32)]
        _exp2_fix_probe[(1,)](torch.from_numpy(t).to(dev), torch.from_numpy(vis).to(dev), _exp2_table_dev(dev),
                              *outs, BM=BM, BN=BN, XCOL=xcol, RESCUE=rescue)
        res.append([o.cpu().numpy() for o in outs])
    m_int, e_int, r_int = exp2_weight_int_np(t)
    v = vis != 0
    assert int((r_int & v).any(axis=0).sum()) == ncols
    rcols = np.flatnonzero((r_int & v).any(axis=0))
    keep = np.zeros((BM, BN), dtype=bool)
    keep[:, rcols[4:]] = not rescue              # columns past the cap: left risky
    left = keep & v & r_int
    for a, b in zip(res[0], res[1]):
        assert np.array_equal(a[v & ~left], b[v & ~left])
    assert int(left.any(axis=0).sum()) == (0 if rescue else max(0, ncols - 4))
    assert np.array_equal(res[0][0][left], m_int[left]) and np.array_equal(res[0][1][left], e_int[left])
    assert (res[0][2][left] != 0).all()
    # Weights integer exp2 certified are untouched.
    assert np.array_equal(res[0][0][~r_int], m_int[~r_int]) and np.array_equal(res[0][1][~r_int], e_int[~r_int])


@triton.jit
def _rescale_probe(A, E, S, OV, OE, NB: tl.constexpr):
    i = tl.arange(0, NB)
    v, e = _rescale(tl.load(A + i), tl.load(E + i), tl.load(S + i))
    tl.store(OV + i, v)
    tl.store(OE + i, e)


def test_rescale_is_exact():
    """_rescale(acc, err, s) is (floor(acc / 2^s), ceil(err / 2^s) + [acc mod 2^s != 0]) for every
    s >= 0, including s = 0, s >= 63 and s near 2^31 (an empty partial's NEG exponent), checked
    with Python integers (DESIGN D25)."""
    import torch

    rng = np.random.default_rng(25)
    NB = 2048
    la, le = rng.integers(0, 63, NB), rng.integers(0, 63, NB)
    acc = np.array([int(rng.integers(0, 1 << x)) if x else 0 for x in la], dtype=np.int64)
    acc = np.where(rng.random(NB) < 0.5, -acc, acc)
    err = np.array([int(rng.integers(0, 1 << x)) if x else 0 for x in le], dtype=np.int64)
    s = rng.integers(0, 70, NB).astype(np.int64)
    s[:64] = 0
    s[64:128] = rng.integers(1 << 30, 1 << 31, 64)
    dev = torch.device(DEVICE)
    ov = torch.empty(NB, dtype=torch.int64, device=dev)
    oe = torch.empty(NB, dtype=torch.int64, device=dev)
    _rescale_probe[(1,)](*(torch.from_numpy(x).to(dev) for x in (acc, err, s)), ov, oe, NB=NB)
    v, e = ov.cpu().numpy(), oe.cpu().numpy()
    for i in range(NB):
        A, Er, Sh = int(acc[i]), int(err[i]), int(s[i])
        assert v[i] == A >> Sh, (A, Sh)
        assert e[i] == -((-Er) >> Sh) + (A % (1 << Sh) != 0), (A, Er, Sh)


@triton.jit
def _ratio_probe(A, B, SH, OQ, OQE, NB: tl.constexpr, P: tl.constexpr, QMIN: tl.constexpr):
    i = tl.arange(0, NB)
    q, qe = _ratio_round(tl.load(A + i), tl.load(B + i), tl.load(SH + i), P, QMIN)
    tl.store(OQ + i, q)
    tl.store(OQE + i, qe)


@pytest.mark.parametrize("P,QMIN", [(8, -133), (24, -149)])
def test_ratio_round_is_exact(P, QMIN):
    """_ratio_round(a, b, sh) is RN(a / b * 2^sh) to P bits with exponent floor QMIN, checked with
    exact fractions. The cases cover long quotients whose leading zero steps are skipped by one
    shift (DESIGN D22), negative fraction lengths, subnormal clamping, exact quotients and ties."""
    import torch
    from fractions import Fraction

    rng = np.random.default_rng(22 + P)
    NB = 2048
    la = rng.integers(0, 63, NB)
    lb = rng.integers(1, 63, NB)
    a = np.array([int(rng.integers(1 << max(x - 1, 0), 1 << x)) if x else 0 for x in la], dtype=np.int64)
    b = np.array([int(rng.integers(1 << (x - 1), 1 << x)) for x in lb], dtype=np.int64)
    # Exact quotients (odd j) and ties (even j): a / b = n / 2^s with n = m or 2m + 1, m a P-bit
    # integer. An odd (P + 1)-bit n rounds to P bits with exactly half an ulp left over.
    for j in range(256):
        c = int(rng.integers(1, 1 << 8)) | 1
        m = int(rng.integers(1 << (P - 1), 1 << P))
        a[j], b[j] = c * (m if j % 2 else 2 * m + 1), c << int(rng.integers(0, 40))
    k = np.array([int(x).bit_length() - int(y).bit_length() for x, y in zip(a, b)])
    tgt = rng.integers(QMIN - 30, 128, NB)                       # result exponents around the range
    sh = (tgt - k).astype(np.int64)
    dev = torch.device(DEVICE)
    oq = torch.empty(NB, dtype=torch.int64, device=dev)
    oqe = torch.empty(NB, dtype=torch.int64, device=dev)
    _ratio_probe[(1,)](*(torch.from_numpy(x).to(dev) for x in (a, b, sh)), oq, oqe, NB=NB, P=P, QMIN=QMIN)
    q, qe = oq.cpu().numpy(), oqe.cpu().numpy()
    for i in range(NB):
        A, Bv, S = int(a[i]), int(b[i]), int(sh[i])
        if A == 0:
            assert q[i] == 0
            continue
        x = Fraction(A, Bv) * Fraction(2) ** S
        K = x.numerator.bit_length() - x.denominator.bit_length()
        if Fraction(2) ** K > x:
            K -= 1
        e = max(K - (P - 1), QMIN)
        y = x / Fraction(2) ** e
        r = y.numerator // y.denominator
        frac = y - r
        if frac > Fraction(1, 2) or (frac == Fraction(1, 2) and r % 2 == 1):
            r += 1
        if r == 1 << P:
            r, e = r >> 1, e + 1
        assert (int(q[i]), int(qe[i])) == (r, e), (i, A, Bv, S, int(q[i]), int(qe[i]), r, e)


@pytest.mark.parametrize("mode", ["int64", "tc", "tcpv"])
def test_integer_exp2_equals_float64_exp2(mode):
    """Integer exp2 (default) and float64 exp2 give the same bits; integer exp2 certifies at
    least as many rows (its uncertain weights fall back to float64)."""
    rng = np.random.default_rng(zlib.crc32(f"exp2/{mode}".encode()))
    d, dv, R, n = 64, 32, 16, 120
    Q, K, V = bf16(rng, (R, d), "outlier"), bf16(rng, (n, d), "normal"), bf16(rng, (n, dv), "normal")
    kv_len = rng.integers(1, n + 1, size=R)
    alpha = default_alpha(d)
    kw = dict(splits=2, block_n=16, block_dv=16, device=DEVICE, fallback=False,
              use_tc=mode != "int64", use_tc_pv=mode == "tcpv")
    a, fa = attention_triton(Q, K, V, alpha, kv_len, exp2="int", **kw)
    b, fb = attention_triton(Q, K, V, alpha, kv_len, exp2="f64", **kw)
    assert not (fa & ~fb).any()
    ok = (fa == 0) & (fb == 0)
    assert np.array_equal(a[ok], b[ok])
    for r in np.flatnonzero(fa == 0):
        L = int(kv_len[r])
        assert np.array_equal(a[r], attention_row(Q[r], K[:L], V[:L], alpha)), r


@pytest.mark.parametrize("block_dv", [32, 64])
def test_fused_need_equals_torch_formula(block_dv):
    """The tier-1 combine kernel writes tier 2's work list (DESIGN D16). It must equal the torch
    formula it replaced, (combine flag != 0) & (no split flag), computed from a tier-1-only run."""
    from exactattn.triton_kernels import _LAST_DEBUG

    rng = np.random.default_rng(zlib.crc32(b"fused-need"))
    d, dv, R, n = 64, 64, 16, 100
    Q, K, V = bf16(rng, (R, d), "normal"), bf16(rng, (n, d), "normal"), bf16(rng, (n, dv), "wide")
    K[30, 5] = 0x7FC0                                          # a NaN key: split-flagged, not NEED
    kv_len = rng.integers(1, n + 1, size=R)
    alpha = default_alpha(d)
    kw = dict(splits=2, block_n=16, block_dv=block_dv, device=DEVICE, fallback=False, use_tc=True, use_tc_pv=True)
    attention_triton(Q, K, V, alpha, kv_len, pv_tier2=False, **kw)
    FL, OF = _LAST_DEBUG["split_flags"].clone(), _LAST_DEBUG["combine_flags"].clone()
    # NEED and OF have 32-channel blocks; FL has the split kernel's
    sfl = FL.amax(dim=0).repeat_interleave(OF.shape[1] // FL.shape[2], dim=1)
    want = ((OF != 0) & (sfl == 0)).to(FL.dtype)
    attention_triton(Q, K, V, alpha, kv_len, **kw)
    got = _LAST_DEBUG["tier2_need"]
    assert want.sum() > 0 and (sfl != 0).any()               # both cases present
    # NEED 3 marks a pair tier 2 reruns as sub-splits (DESIGN D37); any nonzero value is a rerun.
    assert torch_equal((got != 0).to(want.dtype), want)
    # The work list (DESIGN D23) holds each NEED pair exactly once, in any order.
    cnt = int(_LAST_DEBUG["tier2_cnt"].cpu()[0])
    items = sorted(_LAST_DEBUG["tier2_wl"].cpu()[:cnt].tolist())
    assert items == np.flatnonzero(want.cpu().numpy().ravel()).tolist()


def torch_equal(a, b):
    import torch

    return torch.equal(a.cpu(), b.cpu())


@pytest.mark.parametrize("n", [300, 1100])
@pytest.mark.parametrize("defer", [False, "row"])
def test_tier2_subsplits_give_the_same_bits(defer, n):
    """DESIGN D37: tier 2 runs its first work items as sub-splits of 128 keys into a side region,
    and the rest over tier 1's KV splits. All sub-split (cap 64), none (cap 0) and mixed (cap 2)
    must give the same flags and the same certified bits, which equal the reference. The tier-2
    combine merges a slot's sub-splits in four lanes (DESIGN D39): 300 keys leave a lane empty, and
    1100 keys give lanes of three and two."""
    import torch

    from exactattn.triton_kernels import _LAST_DEBUG, launch, tc_slices, tc_v_slices

    rng = np.random.default_rng(zlib.crc32((f"subsplit/{defer}" if n == 300 else f"subsplit/{defer}/{n}").encode()))
    d, dv, R = 64, 64, 8
    Q, K, V = bf16(rng, (R, d), "normal"), bf16(rng, (n, d), "normal"), bf16(rng, (n, dv), "wide")
    kv_len = rng.integers(n // 2, n + 1, size=R).astype(np.int32)
    kv_len[0] = n
    alpha = default_alpha(d)
    dev = torch.device(DEVICE)

    def t16(x):
        return torch.from_numpy(np.ascontiguousarray(x).view(np.int16)).to(dev)

    k_tc, v_tc = tc_slices(K, 4, dev), tc_v_slices(V, 3, dev)

    def run(cap):
        OUT, FL, OF = launch(t16(Q), t16(K), t16(V), torch.from_numpy(kv_len).to(dev), n, alpha, splits=2,
                             block_m=8, block_n=32, block_dv=64, k_tc=k_tc, v_tc=v_tc, defer_scores=defer,
                             subsplit_cap=cap)
        flags = np.maximum(FL.amax(dim=(0, 2)).cpu().numpy(), OF.amax(dim=1).cpu().numpy())
        return (OUT.cpu().numpy() & 0xFFFF).astype(np.uint16), flags, int(_LAST_DEBUG["tier2_cnt"].cpu()[0]),             _LAST_DEBUG["tier2_subsplit"]

    old, fo, cnt, sub0 = run(0)
    assert sub0[0] == 0 and cnt > 2, (sub0, cnt)       # not vacuous: the mixed run has old-path items
    for cap in (None, 2):
        got, fg, cnt_, sub = run(cap)
        assert sub[1] == -(-n // 128) and sub[2] == 128, sub      # sub-splits of 128 keys
        assert cnt_ == cnt
        assert np.array_equal(fg, fo), (cap, fg, fo)
        ok = fo == 0
        assert ok.any()
        assert np.array_equal(got[ok], old[ok]), cap
    for r in np.flatnonzero(fo == 0):
        L = int(kv_len[r])
        assert np.array_equal(old[r], attention_row(Q[r], K[:L], V[:L], alpha)), r


def test_balanced_splits():
    """DESIGN D39: the split count that balances programs over the SMs is realizable and cheap to
    schedule, for small and large steps. It only changes speed: splits never change bits."""
    from exactattn.triton_kernels import balanced_splits

    for progs, n, sms in ((8, 65536, 188), (64, 16384, 188), (256, 4096, 188), (8, 1024, 188), (1, 64, 188),
                          (3, 100, 2), (1, 1, 2)):
        s = balanced_splits(progs, n, sms)
        assert 1 <= s <= max(1, min(64, n // 64))
        sl = -(-max(64, -(-n // s)) // 64) * 64
        assert -(-n // sl) == s, (progs, n, s)              # the split length gives this count
    assert balanced_splits(1, 64, 188) == 1
    # One program per split and fewer splits than SMs: the longest program bounds the step, so more
    # splits than 1 always pay.
    assert balanced_splits(1, 65536, 188) > 1


def test_balanced_splits_matches_a_plain_list_schedule():
    """DESIGN D40: balanced_splits groups machines by load; the answer is the one a program-by-program
    list schedule gives, also for lengths that are not whole tiles."""
    import heapq

    from exactattn.triton_kernels import balanced_splits, default_splits

    def plain(progs, n, sms, block_n, cap=64):
        best, best_s = None, 1
        for s in range(1, max(1, min(cap, n // block_n)) + 1):
            sl = -(-max(block_n, -(-n // s)) // block_n) * block_n
            ns = -(-n // sl)
            if ns != s:
                continue
            load = [0.0] * sms
            for i in range(ns):
                t = -(-min(sl, n - i * sl) // block_n) + 1.0
                for _ in range(progs):
                    heapq.heapreplace(load, load[0] + t)
            cost = max(load) + 0.02 * ns
            if best is None or cost < best - 1e-9:
                best, best_s = cost, s
        return best_s

    for progs, n, sms in ((8, 65536, 188), (64, 16384, 188), (256, 4096, 188), (256, 16384, 188), (8, 1024, 188),
                          (8, 4096, 188), (3, 4097, 7), (5, 2000, 16), (1, 100, 2), (2, 1, 2), (30, 3001, 13)):
        for bn in (32, 64):
            assert balanced_splits(progs, n, sms, bn) == plain(progs, n, sms, bn), (progs, n, sms, bn)
            up = -(-n // bn) * bn
            s = default_splits(progs, n, sms, bn, True)
            sl = -(-max(bn, -(-n // s)) // bn) * bn
            assert s == balanced_splits(progs, up, sms, bn) and -(-n // sl) == -(-up // sl) == s, (progs, n, sms, bn)
    # The counts run 1138 measured on the goal shapes (188 SMs).
    assert [balanced_splits(*a, 188) for a in ((8, 65536), (64, 16384), (256, 4096), (256, 16384))] == [23, 15, 5, 8]


@pytest.mark.parametrize("use_tc_pv,num_warps", [(True, 8), (True, 4), (False, 8)])
def test_default_splits_give_the_same_bits(use_tc_pv, num_warps):
    """DESIGN D40: launch(splits=None) picks the KV split count, balanced for 8-warp tensor-core P·V
    and four programs per SM otherwise, and the result has the bits of any other count."""
    import torch
    from exactattn.triton_kernels import _LAST_DEBUG, _sm_count, default_splits, launch, tc_slices, tc_v_slices

    rng = np.random.default_rng(40)
    d, R, n, dv = 64, 4, 1100, 32
    Q, K, V = bf16(rng, (R, d), "normal"), bf16(rng, (n, d), "normal"), bf16(rng, (n, dv), "normal")
    dev = torch.device(DEVICE)
    KL = torch.full((R,), n, dtype=torch.int32, device=dev)
    alpha = default_alpha(d)

    def t16(x):
        return torch.from_numpy(np.ascontiguousarray(x).view(np.int16)).to(dev)

    kw = dict(block_m=4, block_n=64, block_dv=dv, num_warps=num_warps, k_tc=tc_slices(K, 4, dev),
              v_tc=tc_v_slices(V, 3, dev) if use_tc_pv else None)
    res = []
    for splits in (None, 1, 3):
        OUT, FL, OF = launch(t16(Q), t16(K), t16(V), KL, n, alpha, splits=splits, **kw)
        if splits is None:
            want = default_splits(1, n, _sm_count(dev), 64, use_tc_pv and num_warps >= 8)
            assert _LAST_DEBUG["nsplit"] == want
        res.append((OUT.cpu().numpy(), (FL.amax(dim=(0, 2)) > 0).cpu().numpy() | (OF.amax(dim=1) > 0).cpu().numpy()))
    for o, f in res[1:]:
        both = ~(res[0][1] | f)
        assert both.any() and np.array_equal(o[both], res[0][0][both])


@pytest.mark.parametrize("mode", ["int64", "tcpv"])
def test_step_runs_no_fill_or_reduction_ops(mode):
    """A decode step is the split and combine kernels (plus tier 2's two) and buffer allocation:
    no zero fills, reductions or elementwise torch ops between them (DESIGN D16)."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    from exactattn.triton_kernels import launch, tc_slices, tc_v_slices

    rng = np.random.default_rng(3)
    d, R, n = 64, 4, 64
    Q, K, V = bf16(rng, (R, d), "normal"), bf16(rng, (n, d), "normal"), bf16(rng, (n, d), "normal")
    dev = torch.device(DEVICE)

    def t16(x):
        return torch.from_numpy(np.ascontiguousarray(x).view(np.int16)).to(dev)

    args = (t16(Q), t16(K), t16(V), torch.full((R,), n, dtype=torch.int32, device=dev), n, default_alpha(d))
    kw = dict(splits=2, block_n=32, block_dv=32)
    if mode == "tcpv":
        kw.update(k_tc=tc_slices(K, 4, dev), v_tc=tc_v_slices(V, 3, dev))
    launch(*args, **kw)                                         # warm: caches, compiles
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        launch(*args, **kw)
    names = {e.name for e in prof.events()}
    banned = {"aten::zeros", "aten::zero_", "aten::fill_", "aten::amax", "aten::ne", "aten::eq",
              "aten::bitwise_and", "aten::logical_and", "aten::arange", "aten::_to_copy"}
    assert "aten::empty" in names                              # the profiler saw the step
    assert not (names & banned), sorted(names & banned)
