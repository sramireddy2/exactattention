# PACE run 1140

Updated 2026-12-07 17:58:26 by job 16769589 (chain 3) on atl1-1-03-020-2-0.pace.gatech.edu.

| stage | result | attempts | last lines |
|---|---|---|---|
| env | rc=0 | 1 | /storage/home/hcoda1/5/sramireddy7/scratch/exactattn-venv/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc 2.15.0+cu132 13.2 3.9.0 0.7.4 NVIDIA RTX PRO 6000 Bl |
| tests_segments | rc=0 | 2 |  -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html  |
| fixture_tritontcpv_27_11 | rc=0 | 2 | head 27_11: MATCH sha256 b33471f2a1e38956…  (3.2s, 0 fallback rows) / standard SDPA on cuda: df79e129e90f49b1… ALL MATCH  |
| flashinfer_warmup | rc=0 | 1 | / 1 / 1 / 1024 / 0.011 g / 0.012 g / n/a / 0.152 g [32/4/m2/int/n16/q4 r222] / 13.3x / 367 / int64:0 / / 8 / 1 / 1024 / 0.011 g / n/a / n/a / 1.052 g [32/4/m16/ |
| decode_b1 | rc=0 | 1 | / 1 / 1 / 16384 / 0.019 g / 0.035 g / n/a / 1.280 g [32/4/m2/int/n16/q4 r222] / 0.540 g [64/8/m2/int/n16/q4 r255 spill2] / 0.093 g [128/8/m2/int/n64/q4/p0 r255  |
| decode_b8 | rc=0 | 1 | / 1 / 8 / 4096 / 0.033 g / 0.054 g / n/a / 1.349 g [64/8/m2/int/n16/q4 r255 spill2] / 0.210 g [128/8/m2/int/n64/q4 r255 spill38] / 6.3x / 4047 / tc:0 tcpv:0 / / |
| decode_b32 | rc=0 | 1 | / 1 / 32 / 4096 / 0.359 g / 0.362 g / n/a / 4.611 g [32/4/m2/int/n16/q4 r254] / 0.696 g [128/8/m2/int/n64/q4/p3 r255 spill38] / 1.9x / 1495 / tc:0 tcpv:0 / / 1  |
| verify_t8 | rc=0 | 2 | / 8 / 8 / 4096 / 0.033 g / n/a / n/a / 6.260 g [64/8/m16/int/n16/q4 r255 spill382] / 0.484 g [128/8/m16/int/n64/q4/p0 r255 spill152] / 14.5x / 4015 / tc:0 tcpv: |
| profile_steps | rc=0 | 1 | / 4 / 20 / 116 / 0.0 / 232.2 / 11 / 0 / 2 / 29.4 / 1.9 / 18.9 / 26.7 / 48.3 / 17.2 / 118.3 /   |


Exact cells: `ms mode [block_dv/num_warps/mBLOCK_M/exp2/nBLOCK_N/qSQ rREGS spillBYTES]` for the fastest tile config.

| T | B | n | flashinfer | fa2-sdpa | flash_attn | exact-int64 | exact-tc | exact-tcpv | best exact / flashinfer | flashinfer GB/s | exact uncertified rows (of B*16*T) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 1024 | 0.009 g | 0.011 g | n/a | 0.149 g [32/4/m2/int/n16/q4 r222] | 0.083 g [32/4/m2/int/n16/q4 r254] | 0.023 g [128/8/m2/int/n64/q4/s1 r255 spill22] | 2.7x | 493 | int64:0 tc:0 tcpv:0 |
| 1 | 1 | 4096 | 0.011 g | 0.021 g | n/a | 0.328 g [32/4/m2/int/n16/q4 r222] | 0.174 g [32/4/m2/int/n16/q4 r254] | 0.039 g [128/8/m2/int/n64/q4/p0 r255 spill34] | 3.7x | 1590 | int64:0 tc:0 tcpv:0 |
| 1 | 1 | 16384 | 0.019 g | 0.035 g | n/a | 1.280 g [32/4/m2/int/n16/q4 r222] | 0.540 g [64/8/m2/int/n16/q4 r255 spill2] | 0.093 g [128/8/m2/int/n64/q4/p0 r255 spill34] | 4.8x | 3447 | int64:0 tc:0 tcpv:0 |
| 1 | 1 | 65536 | 0.187 g | 0.191 g | n/a | 5.395 g [32/4/m2/int/n16/q4 r222] | 2.289 g [64/8/m2/int/n16/q4 r255 spill2] | 0.330 g [128/8/m2/int/n64/q4/p3 r255 spill38] | 1.8x | 1437 | int64:0 tc:0 tcpv:0 |

All exact configs (the A/Bs: m16 = padded rows, f64 = float64 exp2, n32 = 32-key tiles, q3 = 3 q digits, r128 = 128-register cap, s1 = pipelining depth 1, old = the KV split count before DESIGN D40, x2 = twice that, l0 = the 16-row key loop before DESIGN D41, w = uncertified tiles recomputed whole instead of by key column, p0/p3/pn = L2 prefetch off/all/no program-start hints):

- T=1 B=1 n=1024 int64 32/4/m2/int/n16/q4: 0.149 ms, 0 uncertified
- T=1 B=1 n=1024 int64 32/4/m2/f64/n16/q4: 0.159 ms, 0 uncertified
- T=1 B=1 n=1024 tc 32/4/m2/int/n16/q4: 0.083 ms, 0 uncertified
- T=1 B=1 n=1024 tc 64/8/m2/int/n16/q4: 0.103 ms, 0 uncertified
- T=1 B=1 n=1024 tc 64/8/m2/int/n16/q3: 0.104 ms, 0 uncertified
- T=1 B=1 n=1024 tc 32/4/m16/int/n16/q4: 0.408 ms, 0 uncertified
- T=1 B=1 n=1024 tc 32/4/m2/f64/n16/q4: 0.101 ms, 0 uncertified
- T=1 B=1 n=1024 tcpv 64/8/m2/int/n64/q4: 0.027 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n64/q4: 0.025 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 64/8/m2/int/n64/q4/r128: 0.051 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n64/q4/r128: 0.057 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n64/q3: 0.025 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n32/q4: 0.027 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 32/4/m16/int/n32/q4: 0.088 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n64/q4/s1: 0.023 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n64/q4/x2: 0.031 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n64/q4/l0: 0.025 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n64/q4/s1l0: 0.023 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n64/q4/w: 0.041 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n64/q4/p0: 0.024 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n64/q4/p3: 0.025 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n64/q4/pn: 0.025 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=1024 tcpv 128/8/m2/int/n64/q4/old: 0.041 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 int64 32/4/m2/int/n16/q4: 0.328 ms, 0 uncertified
- T=1 B=1 n=4096 int64 32/4/m2/f64/n16/q4: 0.349 ms, 0 uncertified
- T=1 B=1 n=4096 tc 32/4/m2/int/n16/q4: 0.174 ms, 0 uncertified
- T=1 B=1 n=4096 tc 64/8/m2/int/n16/q4: 0.203 ms, 0 uncertified
- T=1 B=1 n=4096 tc 64/8/m2/int/n16/q3: 0.205 ms, 0 uncertified
- T=1 B=1 n=4096 tc 32/4/m16/int/n16/q4: 1.039 ms, 0 uncertified
- T=1 B=1 n=4096 tc 32/4/m2/f64/n16/q4: 0.213 ms, 0 uncertified
- T=1 B=1 n=4096 tcpv 64/8/m2/int/n64/q4: 0.051 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n64/q4: 0.041 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 64/8/m2/int/n64/q4/r128: 0.072 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n64/q4/r128: 0.064 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n64/q3: 0.041 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n32/q4: 0.045 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 32/4/m16/int/n32/q4: 0.241 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n64/q4/s1: 0.041 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n64/q4/x2: 0.054 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n64/q4/l0: 0.041 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n64/q4/s1l0: 0.040 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n64/q4/w: 0.060 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n64/q4/p0: 0.039 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n64/q4/p3: 0.041 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n64/q4/pn: 0.041 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=4096 tcpv 128/8/m2/int/n64/q4/old: 0.045 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 int64 32/4/m2/int/n16/q4: 1.280 ms, 0 uncertified
- T=1 B=1 n=16384 int64 32/4/m2/f64/n16/q4: 1.343 ms, 0 uncertified
- T=1 B=1 n=16384 tc 32/4/m2/int/n16/q4: 0.635 ms, 0 uncertified
- T=1 B=1 n=16384 tc 64/8/m2/int/n16/q4: 0.540 ms, 0 uncertified
- T=1 B=1 n=16384 tc 64/8/m2/int/n16/q3: 0.545 ms, 0 uncertified
- T=1 B=1 n=16384 tc 32/4/m16/int/n16/q4: 3.368 ms, 0 uncertified
- T=1 B=1 n=16384 tc 32/4/m2/f64/n16/q4: 0.763 ms, 0 uncertified
- T=1 B=1 n=16384 tcpv 64/8/m2/int/n64/q4: 0.141 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n64/q4: 0.097 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 64/8/m2/int/n64/q4/r128: 0.216 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n64/q4/r128: 0.187 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n64/q3: 0.097 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n32/q4: 0.113 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 32/4/m16/int/n32/q4: 0.772 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n64/q4/s1: 0.099 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n64/q4/x2: 0.146 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n64/q4/l0: 0.096 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n64/q4/s1l0: 0.099 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n64/q4/w: 0.132 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n64/q4/p0: 0.093 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n64/q4/p3: 0.096 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n64/q4/pn: 0.097 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=16384 tcpv 128/8/m2/int/n64/q4/old: 0.117 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 int64 32/4/m2/int/n16/q4: 5.395 ms, 0 uncertified
- T=1 B=1 n=65536 int64 32/4/m2/f64/n16/q4: 5.612 ms, 0 uncertified
- T=1 B=1 n=65536 tc 32/4/m2/int/n16/q4: 2.863 ms, 0 uncertified
- T=1 B=1 n=65536 tc 64/8/m2/int/n16/q4: 2.289 ms, 0 uncertified
- T=1 B=1 n=65536 tc 64/8/m2/int/n16/q3: 2.334 ms, 0 uncertified
- T=1 B=1 n=65536 tc 32/4/m16/int/n16/q4: 14.446 ms, 0 uncertified
- T=1 B=1 n=65536 tc 32/4/m2/f64/n16/q4: 3.569 ms, 0 uncertified
- T=1 B=1 n=65536 tcpv 64/8/m2/int/n64/q4: 0.587 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n64/q4: 0.332 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 64/8/m2/int/n64/q4/r128: 0.812 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n64/q4/r128: 0.546 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n64/q3: 0.337 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n32/q4: 0.407 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 32/4/m16/int/n32/q4: 3.286 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n64/q4/s1: 0.363 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n64/q4/x2: 0.427 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n64/q4/l0: 0.331 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n64/q4/s1l0: 0.364 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n64/q4/w: 0.404 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n64/q4/p0: 0.384 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n64/q4/p3: 0.330 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n64/q4/pn: 0.343 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=1 n=65536 tcpv 128/8/m2/int/n64/q4/old: 0.376 ms, 0 uncertified, 0 tier-2 pairs

Backend errors (first per backend and error type):

- flash_attn: ModuleNotFoundError: No module named 'flash_attn' (T=1 B=1 n=1024)

Exact cells: `ms mode [block_dv/num_warps/mBLOCK_M/exp2/nBLOCK_N/qSQ rREGS spillBYTES]` for the fastest tile config.

| T | B | n | flashinfer | fa2-sdpa | flash_attn | exact-tc | exact-tcpv | best exact / flashinfer | flashinfer GB/s | exact uncertified rows (of B*16*T) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 32 | 1024 | 0.031 g | 0.054 g | n/a | 1.161 g [32/4/m2/int/n16/q4 r254] | 0.256 g [128/8/m2/int/n64/q4/p3 r255 spill38] | 8.3x | 4328 | tc:0 tcpv:0 |
| 1 | 32 | 4096 | 0.359 g | 0.362 g | n/a | 4.611 g [32/4/m2/int/n16/q4 r254] | 0.696 g [128/8/m2/int/n64/q4/p3 r255 spill38] | 1.9x | 1495 | tc:0 tcpv:0 |
| 1 | 32 | 16384 | 1.406 g | 1.409 g | n/a | 18.345 g [32/4/m2/int/n16/q4 r254] | 2.447 g [128/8/m2/int/n64/q4/p3 r255 spill38] | 1.7x | 1527 | tc:0 tcpv:0 |

All exact configs (the A/Bs: m16 = padded rows, f64 = float64 exp2, n32 = 32-key tiles, q3 = 3 q digits, r128 = 128-register cap, s1 = pipelining depth 1, old = the KV split count before DESIGN D40, x2 = twice that, l0 = the 16-row key loop before DESIGN D41, w = uncertified tiles recomputed whole instead of by key column, p0/p3/pn = L2 prefetch off/all/no program-start hints):

- T=1 B=32 n=1024 tc 32/4/m2/int/n16/q4: 1.161 ms, 0 uncertified
- T=1 B=32 n=1024 tc 64/8/m2/int/n16/q4: 1.227 ms, 0 uncertified
- T=1 B=32 n=1024 tc 64/8/m2/int/n16/q3: 1.452 ms, 0 uncertified
- T=1 B=32 n=1024 tc 32/4/m16/int/n16/q4: 6.087 ms, 0 uncertified
- T=1 B=32 n=1024 tc 32/4/m2/f64/n16/q4: 1.460 ms, 0 uncertified
- T=1 B=32 n=1024 tcpv 64/8/m2/int/n64/q4: 0.368 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n64/q4: 0.256 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 64/8/m2/int/n64/q4/r128: 0.451 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n64/q4/r128: 0.337 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n64/q3: 0.403 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n32/q4: 0.283 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 32/4/m16/int/n32/q4: 1.699 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n64/q4/s1: 0.263 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n64/q4/x2: 0.277 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n64/q4/l0: 0.256 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n64/q4/s1l0: 0.262 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n64/q4/w: 0.270 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n64/q4/p0: 0.268 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n64/q4/p3: 0.256 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n64/q4/pn: 0.262 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=1024 tcpv 128/8/m2/int/n64/q4/old: 0.268 ms, 0 uncertified, 1 tier-2 pairs
- T=1 B=32 n=4096 tc 32/4/m2/int/n16/q4: 4.611 ms, 0 uncertified
- T=1 B=32 n=4096 tc 64/8/m2/int/n16/q4: 4.923 ms, 0 uncertified
- T=1 B=32 n=4096 tc 64/8/m2/int/n16/q3: 5.829 ms, 0 uncertified
- T=1 B=32 n=4096 tc 32/4/m16/int/n16/q4: 23.955 ms, 0 uncertified
- T=1 B=32 n=4096 tc 32/4/m2/f64/n16/q4: 5.808 ms, 0 uncertified
- T=1 B=32 n=4096 tcpv 64/8/m2/int/n64/q4: 1.201 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n64/q4: 0.696 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 64/8/m2/int/n64/q4/r128: 1.516 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n64/q4/r128: 0.986 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n64/q3: 0.982 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n32/q4: 0.833 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 32/4/m16/int/n32/q4: 6.165 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n64/q4/s1: 0.739 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n64/q4/x2: 0.725 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n64/q4/l0: 0.697 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n64/q4/s1l0: 0.738 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n64/q4/w: 0.781 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n64/q4/p0: 0.788 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n64/q4/p3: 0.696 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n64/q4/pn: 0.737 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=4096 tcpv 128/8/m2/int/n64/q4/old: 0.763 ms, 0 uncertified, 4 tier-2 pairs
- T=1 B=32 n=16384 tc 32/4/m2/int/n16/q4: 18.345 ms, 0 uncertified
- T=1 B=32 n=16384 tc 64/8/m2/int/n16/q4: 19.587 ms, 0 uncertified
- T=1 B=32 n=16384 tc 64/8/m2/int/n16/q3: 23.181 ms, 0 uncertified
- T=1 B=32 n=16384 tc 32/4/m16/int/n16/q4: 95.125 ms, 0 uncertified
- T=1 B=32 n=16384 tc 32/4/m2/f64/n16/q4: 22.246 ms, 0 uncertified
- T=1 B=32 n=16384 tcpv 64/8/m2/int/n64/q4: 4.456 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n64/q4: 2.449 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 64/8/m2/int/n64/q4/r128: 5.898 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n64/q4/r128: 3.630 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n64/q3: 3.180 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n32/q4: 2.953 ms, 0 uncertified, 5 tier-2 pairs
- T=1 B=32 n=16384 tcpv 32/4/m16/int/n32/q4: 23.896 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n64/q4/s1: 2.666 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n64/q4/x2: 2.551 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n64/q4/l0: 2.448 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n64/q4/s1l0: 2.642 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n64/q4/w: 2.668 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n64/q4/p0: 2.859 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n64/q4/p3: 2.447 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n64/q4/pn: 2.527 ms, 0 uncertified, 6 tier-2 pairs
- T=1 B=32 n=16384 tcpv 128/8/m2/int/n64/q4/old: 2.739 ms, 0 uncertified, 6 tier-2 pairs

Backend errors (first per backend and error type):

- flash_attn: ModuleNotFoundError: No module named 'flash_attn' (T=1 B=32 n=1024)

Exact cells: `ms mode [block_dv/num_warps/mBLOCK_M/exp2/nBLOCK_N/qSQ rREGS spillBYTES]` for the fastest tile config.

| T | B | n | flashinfer | fa2-sdpa | flash_attn | exact-tc | exact-tcpv | best exact / flashinfer | flashinfer GB/s | exact uncertified rows (of B*16*T) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 1024 | 0.013 g | 0.021 g | n/a | 0.295 g [64/8/m2/int/n16/q4 r255 spill2] | 0.060 g [128/8/m2/int/n64/q4/p0 r255 spill34] | 4.7x | 2635 | tc:0 tcpv:0 |
| 1 | 8 | 4096 | 0.033 g | 0.054 g | n/a | 1.349 g [64/8/m2/int/n16/q4 r255 spill2] | 0.210 g [128/8/m2/int/n64/q4 r255 spill38] | 6.3x | 4047 | tc:0 tcpv:0 |
| 1 | 8 | 16384 | 0.359 g | 0.364 g | n/a | 5.418 g [64/8/m2/int/n16/q4 r255 spill2] | 0.639 g [128/8/m2/int/n64/q4/p3 r255 spill38] | 1.8x | 1494 | tc:0 tcpv:0 |

All exact configs (the A/Bs: m16 = padded rows, f64 = float64 exp2, n32 = 32-key tiles, q3 = 3 q digits, r128 = 128-register cap, s1 = pipelining depth 1, old = the KV split count before DESIGN D40, x2 = twice that, l0 = the 16-row key loop before DESIGN D41, w = uncertified tiles recomputed whole instead of by key column, p0/p3/pn = L2 prefetch off/all/no program-start hints):

- T=1 B=8 n=1024 tc 32/4/m2/int/n16/q4: 0.328 ms, 0 uncertified
- T=1 B=8 n=1024 tc 64/8/m2/int/n16/q4: 0.295 ms, 0 uncertified
- T=1 B=8 n=1024 tc 64/8/m2/int/n16/q3: 0.393 ms, 0 uncertified
- T=1 B=8 n=1024 tc 32/4/m16/int/n16/q4: 1.747 ms, 0 uncertified
- T=1 B=8 n=1024 tc 32/4/m2/f64/n16/q4: 0.409 ms, 0 uncertified
- T=1 B=8 n=1024 tcpv 64/8/m2/int/n64/q4: 0.088 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n64/q4: 0.063 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 64/8/m2/int/n64/q4/r128: 0.118 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n64/q4/r128: 0.081 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n64/q3: 0.114 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n32/q4: 0.072 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 32/4/m16/int/n32/q4: 0.462 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n64/q4/s1: 0.062 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n64/q4/x2: 0.067 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n64/q4/l0: 0.062 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n64/q4/s1l0: 0.061 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n64/q4/w: 0.085 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n64/q4/p0: 0.060 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n64/q4/p3: 0.062 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n64/q4/pn: 0.061 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=1024 tcpv 128/8/m2/int/n64/q4/old: 0.073 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tc 32/4/m2/int/n16/q4: 1.397 ms, 0 uncertified
- T=1 B=8 n=4096 tc 64/8/m2/int/n16/q4: 1.349 ms, 0 uncertified
- T=1 B=8 n=4096 tc 64/8/m2/int/n16/q3: 1.610 ms, 0 uncertified
- T=1 B=8 n=4096 tc 32/4/m16/int/n16/q4: 7.238 ms, 0 uncertified
- T=1 B=8 n=4096 tc 32/4/m2/f64/n16/q4: 1.822 ms, 0 uncertified
- T=1 B=8 n=4096 tcpv 64/8/m2/int/n64/q4: 0.322 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n64/q4: 0.210 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 64/8/m2/int/n64/q4/r128: 0.412 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n64/q4/r128: 0.280 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n64/q3: 0.360 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n32/q4: 0.236 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 32/4/m16/int/n32/q4: 1.738 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n64/q4/s1: 0.216 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n64/q4/x2: 0.236 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n64/q4/l0: 0.211 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n64/q4/s1l0: 0.216 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n64/q4/w: 0.247 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n64/q4/p0: 0.224 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n64/q4/p3: 0.212 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n64/q4/pn: 0.218 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=4096 tcpv 128/8/m2/int/n64/q4/old: 0.212 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tc 32/4/m2/int/n16/q4: 5.782 ms, 0 uncertified
- T=1 B=8 n=16384 tc 64/8/m2/int/n16/q4: 5.418 ms, 0 uncertified
- T=1 B=8 n=16384 tc 64/8/m2/int/n16/q3: 5.533 ms, 0 uncertified
- T=1 B=8 n=16384 tc 32/4/m16/int/n16/q4: 29.372 ms, 0 uncertified
- T=1 B=8 n=16384 tc 32/4/m2/f64/n16/q4: 7.342 ms, 0 uncertified
- T=1 B=8 n=16384 tcpv 64/8/m2/int/n64/q4: 1.153 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n64/q4: 0.641 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 64/8/m2/int/n64/q4/r128: 1.509 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n64/q4/r128: 0.924 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n64/q3: 0.977 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n32/q4: 0.781 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 32/4/m16/int/n32/q4: 6.680 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n64/q4/s1: 0.694 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n64/q4/x2: 0.653 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n64/q4/l0: 0.641 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n64/q4/s1l0: 0.687 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n64/q4/w: 0.728 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n64/q4/p0: 0.741 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n64/q4/p3: 0.639 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n64/q4/pn: 0.672 ms, 0 uncertified, 0 tier-2 pairs
- T=1 B=8 n=16384 tcpv 128/8/m2/int/n64/q4/old: 0.664 ms, 0 uncertified, 0 tier-2 pairs

Backend errors (first per backend and error type):

- flash_attn: ModuleNotFoundError: No module named 'flash_attn' (T=1 B=8 n=1024)

Exact cells: `ms mode [block_dv/num_warps/mBLOCK_M/exp2/nBLOCK_N/qSQ rREGS spillBYTES]` for the fastest tile config.

| T | B | n | flashinfer | fa2-sdpa | flash_attn | exact-tc | exact-tcpv | best exact / flashinfer | flashinfer GB/s | exact uncertified rows (of B*16*T) |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 1 | 1024 | 0.009 g | n/a | n/a | 0.400 g [32/4/m16/int/n16/q4 r255 spill430] | 0.039 g [128/8/m16/int/n64/q4/s1l0 r255 spill72] | 4.4x | 472 | tc:0 tcpv:0 |
| 8 | 1 | 4096 | 0.013 g | n/a | n/a | 0.983 g [32/4/m16/int/n16/q4 r255 spill430] | 0.074 g [128/8/m16/int/n64/q4/s1 r255 spill66] | 5.9x | 1341 | tc:0 tcpv:0 |
| 8 | 1 | 16384 | 0.021 g | n/a | n/a | 2.798 g [64/8/m16/int/n16/q4 r255 spill382] | 0.280 g [128/8/m16/int/n64/q4/s1 r255 spill66] | 13.5x | 3237 | tc:0 tcpv:0 |
| 8 | 8 | 1024 | 0.017 g | n/a | n/a | 1.502 g [64/8/m16/int/n16/q4 r255 spill382] | 0.121 g [128/8/m16/int/n64/q4/s1 r255 spill66] | 7.3x | 2017 | tc:0 tcpv:0 |
| 8 | 8 | 4096 | 0.033 g | n/a | n/a | 6.260 g [64/8/m16/int/n16/q4 r255 spill382] | 0.484 g [128/8/m16/int/n64/q4/p0 r255 spill152] | 14.5x | 4015 | tc:0 tcpv:0 |
| 8 | 8 | 16384 | 0.362 g | n/a | n/a | 24.421 g [64/8/m16/int/n16/q4 r255 spill382] | 1.541 g [128/8/m16/int/n64/q4/p3 r255 spill154] | 4.3x | 1482 | tc:0 tcpv:0 |

All exact configs (the A/Bs: m16 = padded rows, f64 = float64 exp2, n32 = 32-key tiles, q3 = 3 q digits, r128 = 128-register cap, s1 = pipelining depth 1, old = the KV split count before DESIGN D40, x2 = twice that, l0 = the 16-row key loop before DESIGN D41, w = uncertified tiles recomputed whole instead of by key column, p0/p3/pn = L2 prefetch off/all/no program-start hints):

- T=8 B=1 n=1024 tc 32/4/m16/int/n16/q4: 0.400 ms, 0 uncertified
- T=8 B=1 n=1024 tc 64/8/m16/int/n16/q4: 0.493 ms, 0 uncertified
- T=8 B=1 n=1024 tc 64/8/m16/int/n16/q3: 1.180 ms, 0 uncertified
- T=8 B=1 n=1024 tc 32/4/m16/int/n16/q4: 0.401 ms, 0 uncertified
- T=8 B=1 n=1024 tc 32/4/m16/f64/n16/q4: 0.512 ms, 0 uncertified
- T=8 B=1 n=1024 tcpv 64/8/m16/int/n64/q4: 0.049 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n64/q4: 0.045 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 64/8/m16/int/n64/q4/r128: 0.069 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n64/q4/r128: 0.098 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n64/q3: 0.214 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n32/q4: 0.056 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 32/4/m16/int/n32/q4: 0.088 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n64/q4/s1: 0.039 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n64/q4/x2: 0.055 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n64/q4/l0: 0.047 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n64/q4/s1l0: 0.039 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n64/q4/w: 0.212 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n64/q4/p0: 0.045 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n64/q4/p3: 0.047 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n64/q4/pn: 0.047 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=1024 tcpv 128/8/m16/int/n64/q4/old: 0.081 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tc 32/4/m16/int/n16/q4: 0.983 ms, 0 uncertified
- T=8 B=1 n=4096 tc 64/8/m16/int/n16/q4: 0.993 ms, 0 uncertified
- T=8 B=1 n=4096 tc 64/8/m16/int/n16/q3: 1.642 ms, 0 uncertified
- T=8 B=1 n=4096 tc 32/4/m16/int/n16/q4: 0.983 ms, 0 uncertified
- T=8 B=1 n=4096 tc 32/4/m16/f64/n16/q4: 1.301 ms, 0 uncertified
- T=8 B=1 n=4096 tcpv 64/8/m16/int/n64/q4: 0.097 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n64/q4: 0.081 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 64/8/m16/int/n64/q4/r128: 0.098 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n64/q4/r128: 0.106 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n64/q3: 0.589 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n32/q4: 0.103 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 32/4/m16/int/n32/q4: 0.238 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n64/q4/s1: 0.074 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n64/q4/x2: 0.100 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n64/q4/l0: 0.084 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n64/q4/s1l0: 0.075 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n64/q4/w: 0.244 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n64/q4/p0: 0.080 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n64/q4/p3: 0.083 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n64/q4/pn: 0.084 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=4096 tcpv 128/8/m16/int/n64/q4/old: 0.090 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=1 n=16384 tc 32/4/m16/int/n16/q4: 4.058 ms, 0 uncertified
- T=8 B=1 n=16384 tc 64/8/m16/int/n16/q4: 2.798 ms, 0 uncertified
- T=8 B=1 n=16384 tc 64/8/m16/int/n16/q3: 5.669 ms, 0 uncertified
- T=8 B=1 n=16384 tc 32/4/m16/int/n16/q4: 4.053 ms, 0 uncertified
- T=8 B=1 n=16384 tc 32/4/m16/f64/n16/q4: 4.302 ms, 0 uncertified
- T=8 B=1 n=16384 tcpv 64/8/m16/int/n64/q4: 0.371 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n64/q4: 0.284 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 64/8/m16/int/n64/q4/r128: 0.378 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n64/q4/r128: 0.518 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n64/q3: 2.219 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n32/q4: 0.355 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 32/4/m16/int/n32/q4: 0.837 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n64/q4/s1: 0.280 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n64/q4/x2: 0.381 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n64/q4/l0: 0.293 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n64/q4/s1l0: 0.280 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n64/q4/w: 0.607 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n64/q4/p0: 0.281 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n64/q4/p3: 0.283 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n64/q4/pn: 0.288 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=1 n=16384 tcpv 128/8/m16/int/n64/q4/old: 0.320 ms, 0 uncertified, 2 tier-2 pairs
- T=8 B=8 n=1024 tc 32/4/m16/int/n16/q4: 2.141 ms, 0 uncertified
- T=8 B=8 n=1024 tc 64/8/m16/int/n16/q4: 1.502 ms, 0 uncertified
- T=8 B=8 n=1024 tc 64/8/m16/int/n16/q3: 2.503 ms, 0 uncertified
- T=8 B=8 n=1024 tc 32/4/m16/int/n16/q4: 2.142 ms, 0 uncertified
- T=8 B=8 n=1024 tc 32/4/m16/f64/n16/q4: 2.240 ms, 0 uncertified
- T=8 B=8 n=1024 tcpv 64/8/m16/int/n64/q4: 0.181 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n64/q4: 0.136 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 64/8/m16/int/n64/q4/r128: 0.178 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n64/q4/r128: 0.196 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n64/q3: 0.647 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n32/q4: 0.181 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 32/4/m16/int/n32/q4: 0.461 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n64/q4/s1: 0.121 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n64/q4/x2: 0.146 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n64/q4/l0: 0.142 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n64/q4/s1l0: 0.122 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n64/q4/w: 0.416 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n64/q4/p0: 0.136 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n64/q4/p3: 0.141 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n64/q4/pn: 0.143 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=1024 tcpv 128/8/m16/int/n64/q4/old: 0.159 ms, 0 uncertified, 0 tier-2 pairs
- T=8 B=8 n=4096 tc 32/4/m16/int/n16/q4: 7.910 ms, 0 uncertified
- T=8 B=8 n=4096 tc 64/8/m16/int/n16/q4: 6.260 ms, 0 uncertified
- T=8 B=8 n=4096 tc 64/8/m16/int/n16/q3: 8.856 ms, 0 uncertified
- T=8 B=8 n=4096 tc 32/4/m16/int/n16/q4: 7.845 ms, 0 uncertified
- T=8 B=8 n=4096 tc 32/4/m16/f64/n16/q4: 9.352 ms, 0 uncertified
- T=8 B=8 n=4096 tcpv 64/8/m16/int/n64/q4: 0.652 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n64/q4: 0.484 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 64/8/m16/int/n64/q4/r128: 0.638 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n64/q4/r128: 0.813 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n64/q3: 1.978 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n32/q4: 0.630 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 32/4/m16/int/n32/q4: 1.771 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n64/q4/s1: 0.503 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n64/q4/x2: 0.563 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n64/q4/l0: 0.507 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n64/q4/s1l0: 0.504 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n64/q4/w: 0.631 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n64/q4/p0: 0.484 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n64/q4/p3: 0.506 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n64/q4/pn: 0.497 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=4096 tcpv 128/8/m16/int/n64/q4/old: 0.493 ms, 0 uncertified, 3 tier-2 pairs
- T=8 B=8 n=16384 tc 32/4/m16/int/n16/q4: 31.912 ms, 0 uncertified
- T=8 B=8 n=16384 tc 64/8/m16/int/n16/q4: 24.421 ms, 0 uncertified
- T=8 B=8 n=16384 tc 64/8/m16/int/n16/q3: 35.092 ms, 0 uncertified
- T=8 B=8 n=16384 tc 32/4/m16/int/n16/q4: 31.524 ms, 0 uncertified
- T=8 B=8 n=16384 tc 32/4/m16/f64/n16/q4: 37.356 ms, 0 uncertified
- T=8 B=8 n=16384 tcpv 64/8/m16/int/n64/q4: 2.231 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n64/q4: 1.554 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 64/8/m16/int/n64/q4/r128: 2.192 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n64/q4/r128: 2.648 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n64/q3: 6.910 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n32/q4: 2.166 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 32/4/m16/int/n32/q4: 6.762 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n64/q4/s1: 1.699 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n64/q4/x2: 1.580 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n64/q4/l0: 1.616 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n64/q4/s1l0: 1.702 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n64/q4/w: 1.859 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n64/q4/p0: 1.554 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n64/q4/p3: 1.541 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n64/q4/pn: 1.581 ms, 0 uncertified, 5 tier-2 pairs
- T=8 B=8 n=16384 tcpv 128/8/m16/int/n64/q4/old: 1.587 ms, 0 uncertified, 5 tier-2 pairs

Backend errors (first per backend and error type):

- fa2-sdpa: RuntimeError: decode only (T=8 B=1 n=1024)
- flash_attn: ModuleNotFoundError: No module named 'flash_attn' (T=8 B=1 n=1024)

<!-- case 8 1 4096 tcpv 128 8 None 64 4 None -->
## T=8 B=1 n=4096 tcpv 128/8/m16/n64/q4: 0.081 ms, 0 uncertified, 0 wrong, regs 255 spill 154

NEED pairs 0/512; tier 2 reran 0 work items (row x 32-channel block): 0 as 32 sub-splits of 128 keys (DESIGN D37), 0 over tier 1's 22 KV splits

| launch (order: kernel) | ms |
|---|---|
| 0: void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_ | 0.002 |
| 1: _ea_split_kernel | 0.069 |
| 2: _ea_combine_kernel | 0.007 |
| 3: _ea_split_kernel | 0.001 |
| 4: _ea_combine_kernel | 0.001 |

Timers build: 0 uncertified, 0 wrong, output bits equal to the plain build. Keys that lost bits when sliced: 7 of 32768 in the cache.

Phase clocks (TIMERS build): 176 programs on 176 SMs (at most 1 at once per SM), 2.9 tiles each; clock 2.32 GHz; launch span 77.8 us; SMs busy 78% of the span; program 65.0 us mean (31.7-77.8).

| part | cycles per tile | us per tile | share of program time |
|---|---|---|---|
| scores (_tc_logits, windowed fallback) | 3787 | 1.63 | 7.3% |
| weights (exp2) | 3453 | 1.49 | 6.7% |
| tile partial (Z, _tc_pv) | 11888 | 5.12 | 22.9% |
| merge | 4290 | 1.85 | 8.3% |
| rest of the loop (load waits, loop control) | 24930 | 10.74 | 48.1% |
| prologue (per program) | 5532 | 2.38 | 3.7% |
| epilogue (per program) | 4644 | 2.00 | 3.1% |

Fallbacks: windowed scores in 7 of 512 tiles (7 programs; 7 of them by key column, 7 columns, the other 0 whole tile), float64 exp2 in 26 tiles (25 programs). Program us mean: 70.6 with a fallback (32), 63.7 without (144). Longest tile: 31.4 us (median program's longest 23.0).

Uncertified scores: 112 in 7 key columns of 7 tiles (1.00 columns per such tile, at most 1); 7 of the columns are keys that lost bits when sliced; the columns' visible rows are 100% uncertified.

Slowest programs (us; phases summed over the program's tiles):

| pid_m | pid_s | SM | start | program | tiles | windowed | f64 exp2 | longest tile | prologue | scores | weights | partial | merge | rest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 8 | 81 | 0.0 | 77.8 | 3 | 0 | 2 | 30.3 | 2.9 | 6.8 | 17.6 | 15.4 | 5.5 | 28.1 |
| 0 | 6 | 54 | 0.0 | 73.2 | 3 | 0 | 1 | 24.5 | 1.9 | 5.1 | 10.5 | 15.5 | 5.6 | 33.2 |
| 7 | 6 | 127 | 0.0 | 73.2 | 3 | 0 | 1 | 31.1 | 2.8 | 3.9 | 10.4 | 15.6 | 6.4 | 32.3 |
| 6 | 6 | 126 | 0.0 | 73.2 | 3 | 0 | 1 | 30.5 | 3.1 | 6.0 | 10.4 | 15.4 | 5.8 | 30.7 |
| 6 | 3 | 28 | 0.0 | 72.7 | 3 | 0 | 1 | 23.5 | 2.8 | 5.8 | 10.5 | 15.3 | 5.9 | 31.1 |
| 5 | 10 | 107 | 0.0 | 72.2 | 3 | 0 | 1 | 23.0 | 2.4 | 7.4 | 10.6 | 15.3 | 5.4 | 29.5 |
| 1 | 16 | 113 | 0.0 | 72.2 | 3 | 0 | 1 | 23.2 | 2.5 | 4.4 | 10.6 | 15.2 | 5.5 | 32.1 |
| 6 | 17 | 114 | 0.0 | 71.9 | 3 | 0 | 1 | 23.8 | 2.7 | 3.5 | 10.4 | 15.5 | 5.6 | 32.8 |


<!-- case 8 1 16384 tcpv 128 8 None 64 4 None -->
## T=8 B=1 n=16384 tcpv 128/8/m16/n64/q4: 0.278 ms, 0 uncertified, 0 wrong, regs 255 spill 154

NEED pairs 2/512; tier 2 reran 2 work items (row x 32-channel block): 2 as 64 sub-splits of 256 keys (DESIGN D37), 0 over tier 1's 24 KV splits

| launch (order: kernel) | ms |
|---|---|
| 0: void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_ | 0.003 |
| 1: _ea_split_kernel | 0.205 |
| 2: _ea_combine_kernel | 0.008 |
| 3: _ea_split_kernel | 0.053 |
| 4: _ea_combine_kernel | 0.009 |

Timers build: 0 uncertified, 0 wrong, output bits equal to the plain build. Keys that lost bits when sliced: 22 of 131072 in the cache.

Phase clocks (TIMERS build): 192 programs on 188 SMs (at most 1 at once per SM), 10.7 tiles each; clock 2.32 GHz; launch span 236.3 us; SMs busy 92% of the span; program 212.0 us mean (58.4-236.3).

| part | cycles per tile | us per tile | share of program time |
|---|---|---|---|
| scores (_tc_logits, windowed fallback) | 2898 | 1.25 | 6.3% |
| weights (exp2) | 4140 | 1.78 | 9.0% |
| tile partial (Z, _tc_pv) | 12235 | 5.27 | 26.5% |
| merge | 4314 | 1.86 | 9.4% |
| rest of the loop (load waits, loop control) | 21561 | 9.29 | 46.7% |
| prologue (per program) | 5644 | 2.43 | 1.1% |
| epilogue (per program) | 4879 | 2.10 | 1.0% |

Fallbacks: windowed scores in 22 of 2048 tiles (20 programs; 22 of them by key column, 22 columns, the other 0 whole tile), float64 exp2 in 133 tiles (104 programs). Program us mean: 221.5 with a fallback (112), 198.6 without (80). Longest tile: 34.6 us (median program's longest 31.1).

Uncertified scores: 352 in 22 key columns of 22 tiles (1.00 columns per such tile, at most 1); 22 of the columns are keys that lost bits when sliced; the columns' visible rows are 100% uncertified.

Slowest programs (us; phases summed over the program's tiles):

| pid_m | pid_s | SM | start | program | tiles | windowed | f64 exp2 | longest tile | prologue | scores | weights | partial | merge | rest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 3 | 147 | 0.0 | 236.3 | 11 | 0 | 3 | 31.7 | 2.0 | 12.8 | 37.3 | 58.0 | 20.3 | 104.2 |
| 5 | 20 | 117 | 0.0 | 232.4 | 11 | 1 | 3 | 30.7 | 2.8 | 17.1 | 38.7 | 58.1 | 20.2 | 93.5 |
| 4 | 20 | 116 | 0.0 | 231.7 | 11 | 0 | 2 | 30.9 | 2.7 | 13.4 | 28.2 | 58.4 | 20.9 | 106.4 |
| 1 | 2 | 27 | 0.0 | 231.2 | 11 | 0 | 2 | 30.8 | 2.7 | 14.2 | 30.7 | 58.2 | 20.8 | 102.8 |
| 0 | 8 | 56 | 0.0 | 230.7 | 11 | 0 | 2 | 31.2 | 2.5 | 13.0 | 26.4 | 57.7 | 21.4 | 107.7 |
| 1 | 1 | 97 | 0.0 | 229.4 | 11 | 0 | 1 | 31.4 | 2.1 | 13.6 | 24.0 | 58.5 | 21.5 | 107.8 |
| 5 | 6 | 103 | 0.0 | 228.9 | 11 | 1 | 2 | 31.4 | 2.4 | 16.1 | 31.2 | 58.3 | 21.1 | 97.8 |
| 4 | 16 | 112 | 0.0 | 228.4 | 11 | 0 | 2 | 31.0 | 2.5 | 13.8 | 26.5 | 57.7 | 20.5 | 105.0 |


<!-- case 8 8 4096 tcpv 128 8 None 64 4 None -->
## T=8 B=8 n=4096 tcpv 128/8/m16/n64/q4: 0.485 ms, 0 uncertified, 0 wrong, regs 255 spill 154

NEED pairs 3/4096; tier 2 reran 3 work items (row x 32-channel block): 3 as 32 sub-splits of 128 keys (DESIGN D37), 0 over tier 1's 8 KV splits

| launch (order: kernel) | ms |
|---|---|
| 0: void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_ | 0.003 |
| 1: _ea_split_kernel | 0.419 |
| 2: _ea_combine_kernel | 0.016 |
| 3: _ea_split_kernel | 0.041 |
| 4: _ea_combine_kernel | 0.006 |

Timers build: 0 uncertified, 0 wrong, output bits equal to the plain build. Keys that lost bits when sliced: 34 of 262144 in the cache.

Phase clocks (TIMERS build): 512 programs on 188 SMs (at most 1 at once per SM), 8.0 tiles each; clock 2.33 GHz; launch span 484.9 us; SMs busy 88% of the span; program 156.7 us mean (137.2-191.0).

| part | cycles per tile | us per tile | share of program time |
|---|---|---|---|
| scores (_tc_logits, windowed fallback) | 2803 | 1.20 | 6.1% |
| weights (exp2) | 3761 | 1.61 | 8.2% |
| tile partial (Z, _tc_pv) | 11954 | 5.12 | 26.1% |
| merge | 4188 | 1.79 | 9.2% |
| rest of the loop (load waits, loop control) | 21668 | 9.28 | 47.4% |
| prologue (per program) | 5167 | 2.21 | 1.4% |
| epilogue (per program) | 5560 | 2.38 | 1.5% |

Fallbacks: windowed scores in 34 of 4096 tiles (33 programs; 34 of them by key column, 34 columns, the other 0 whole tile), float64 exp2 in 260 tiles (208 programs). Program us mean: 161.1 with a fallback (230), 153.1 without (282). Longest tile: 39.9 us (median program's longest 23.4).

Uncertified scores: 544 in 34 key columns of 34 tiles (1.00 columns per such tile, at most 1); 34 of the columns are keys that lost bits when sliced; the columns' visible rows are 100% uncertified.

Slowest programs (us; phases summed over the program's tiles):

| pid_m | pid_s | SM | start | program | tiles | windowed | f64 exp2 | longest tile | prologue | scores | weights | partial | merge | rest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 44 | 1 | 14 | 0.0 | 191.0 | 8 | 0 | 2 | 33.4 | 2.6 | 9.2 | 22.9 | 40.5 | 16.5 | 94.5 |
| 8 | 1 | 152 | 0.0 | 186.6 | 8 | 0 | 2 | 33.9 | 2.1 | 10.7 | 23.1 | 41.6 | 16.4 | 88.4 |
| 60 | 0 | 8 | 0.0 | 186.4 | 8 | 0 | 1 | 33.1 | 2.8 | 10.1 | 17.6 | 43.0 | 16.9 | 91.4 |
| 45 | 0 | 7 | 0.0 | 186.4 | 8 | 0 | 2 | 32.9 | 3.0 | 10.5 | 23.0 | 40.6 | 16.4 | 89.1 |
| 28 | 0 | 4 | 0.0 | 185.3 | 8 | 0 | 2 | 34.1 | 1.9 | 9.4 | 24.9 | 42.6 | 16.3 | 86.4 |
| 20 | 1 | 106 | 0.0 | 184.8 | 8 | 0 | 1 | 33.3 | 2.6 | 9.7 | 17.1 | 42.6 | 16.7 | 92.1 |
| 37 | 2 | 117 | 0.0 | 184.6 | 8 | 0 | 1 | 32.9 | 2.9 | 10.1 | 17.5 | 42.9 | 17.3 | 89.4 |
| 8 | 2 | 160 | 0.0 | 184.1 | 8 | 1 | 1 | 32.5 | 2.8 | 11.4 | 16.0 | 42.3 | 15.3 | 91.5 |


<!-- case 8 8 16384 tcpv 128 8 None 64 4 None -->
## T=8 B=8 n=16384 tcpv 128/8/m16/n64/q4: 1.557 ms, 0 uncertified, 0 wrong, regs 255 spill 154

NEED pairs 5/4096; tier 2 reran 5 work items (row x 32-channel block): 5 as 64 sub-splits of 256 keys (DESIGN D37), 0 over tier 1's 15 KV splits

| launch (order: kernel) | ms |
|---|---|
| 0: void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_ | 0.004 |
| 1: _ea_split_kernel | 1.405 |
| 2: _ea_combine_kernel | 0.035 |
| 3: _ea_split_kernel | 0.104 |
| 4: _ea_combine_kernel | 0.009 |

Timers build: 0 uncertified, 0 wrong, output bits equal to the plain build. Keys that lost bits when sliced: 154 of 1048576 in the cache.

Phase clocks (TIMERS build): 960 programs on 188 SMs (at most 1 at once per SM), 17.1 tiles each; clock 2.33 GHz; launch span 1635.1 us; SMs busy 95% of the span; program 304.0 us mean (74.8-376.3).

| part | cycles per tile | us per tile | share of program time |
|---|---|---|---|
| scores (_tc_logits, windowed fallback) | 2704 | 1.16 | 6.5% |
| weights (exp2) | 3620 | 1.55 | 8.7% |
| tile partial (Z, _tc_pv) | 11859 | 5.08 | 28.5% |
| merge | 3997 | 1.71 | 9.6% |
| rest of the loop (load waits, loop control) | 18745 | 8.04 | 45.1% |
| prologue (per program) | 5215 | 2.24 | 0.7% |
| epilogue (per program) | 5339 | 2.29 | 0.8% |

Fallbacks: windowed scores in 154 of 16384 tiles (146 programs; 154 of them by key column, 154 columns, the other 0 whole tile), float64 exp2 in 1004 tiles (632 programs). Program us mean: 316.4 with a fallback (673), 275.0 without (287). Longest tile: 38.3 us (median program's longest 23.5).

Uncertified scores: 2464 in 154 key columns of 154 tiles (1.00 columns per such tile, at most 1); 154 of the columns are keys that lost bits when sliced; the columns' visible rows are 100% uncertified.

Slowest programs (us; phases summed over the program's tiles):

| pid_m | pid_s | SM | start | program | tiles | windowed | f64 exp2 | longest tile | prologue | scores | weights | partial | merge | rest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11 | 0 | 121 | 0.0 | 376.3 | 18 | 0 | 5 | 35.9 | 2.2 | 23.0 | 58.7 | 93.5 | 33.7 | 163.3 |
| 3 | 1 | 81 | 0.0 | 373.5 | 18 | 0 | 6 | 35.1 | 3.0 | 18.7 | 65.7 | 92.9 | 32.6 | 157.6 |
| 4 | 1 | 104 | 0.0 | 367.4 | 18 | 0 | 4 | 35.4 | 2.7 | 21.6 | 50.8 | 93.7 | 33.0 | 162.3 |
| 12 | 0 | 144 | 0.0 | 367.1 | 18 | 1 | 6 | 37.5 | 2.6 | 23.8 | 62.2 | 91.0 | 29.7 | 155.6 |
| 15 | 2 | 43 | 0.0 | 365.1 | 18 | 0 | 4 | 37.3 | 3.0 | 22.5 | 49.9 | 91.6 | 33.4 | 162.1 |
| 21 | 2 | 115 | 0.0 | 362.8 | 18 | 0 | 3 | 35.6 | 2.4 | 22.1 | 40.7 | 93.9 | 33.5 | 168.0 |
| 13 | 1 | 11 | 0.0 | 361.0 | 18 | 0 | 3 | 34.9 | 3.0 | 19.9 | 42.5 | 93.8 | 32.6 | 166.5 |
| 18 | 1 | 82 | 0.0 | 360.7 | 18 | 0 | 4 | 34.7 | 3.1 | 19.5 | 49.8 | 93.0 | 32.3 | 160.2 |


<!-- case 8 1 16384 tcpv 128 8 None 64 4 s1 -->
## T=8 B=1 n=16384 tcpv 128/8/m16/n64/q4/s1: 0.278 ms, 0 uncertified, 0 wrong, regs 255 spill 66

NEED pairs 2/512; tier 2 reran 2 work items (row x 32-channel block): 2 as 64 sub-splits of 256 keys (DESIGN D37), 0 over tier 1's 24 KV splits

| launch (order: kernel) | ms |
|---|---|
| 0: void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_ | 0.003 |
| 1: _ea_split_kernel | 0.204 |
| 2: _ea_combine_kernel | 0.008 |
| 3: _ea_split_kernel | 0.053 |
| 4: _ea_combine_kernel | 0.009 |

Timers build: 0 uncertified, 0 wrong, output bits equal to the plain build. Keys that lost bits when sliced: 22 of 131072 in the cache.

Phase clocks (TIMERS build): 192 programs on 188 SMs (at most 1 at once per SM), 10.7 tiles each; clock 2.34 GHz; launch span 234.0 us; SMs busy 91% of the span; program 208.4 us mean (54.8-233.7).

| part | cycles per tile | us per tile | share of program time |
|---|---|---|---|
| scores (_tc_logits, windowed fallback) | 14877 | 6.35 | 32.5% |
| weights (exp2) | 4587 | 1.96 | 10.0% |
| tile partial (Z, _tc_pv) | 19927 | 8.51 | 43.5% |
| merge | 2700 | 1.15 | 5.9% |
| rest of the loop (load waits, loop control) | 2792 | 1.19 | 6.1% |
| prologue (per program) | 4657 | 1.99 | 1.0% |
| epilogue (per program) | 4826 | 2.06 | 1.0% |

Fallbacks: windowed scores in 22 of 2048 tiles (20 programs; 22 of them by key column, 22 columns, the other 0 whole tile), float64 exp2 in 133 tiles (104 programs). Program us mean: 218.2 with a fallback (112), 194.8 without (80). Longest tile: 32.6 us (median program's longest 25.5).

Uncertified scores: 352 in 22 key columns of 22 tiles (1.00 columns per such tile, at most 1); 22 of the columns are keys that lost bits when sliced; the columns' visible rows are 100% uncertified.

Slowest programs (us; phases summed over the program's tiles):

| pid_m | pid_s | SM | start | program | tiles | windowed | f64 exp2 | longest tile | prologue | scores | weights | partial | merge | rest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 3 | 147 | 0.3 | 233.7 | 11 | 0 | 3 | 26.7 | 2.0 | 74.1 | 37.7 | 93.3 | 13.1 | 12.1 |
| 2 | 12 | 84 | 0.0 | 230.1 | 11 | 2 | 2 | 31.4 | 2.0 | 74.7 | 30.4 | 97.6 | 11.5 | 11.9 |
| 2 | 8 | 80 | 0.3 | 229.9 | 11 | 0 | 2 | 26.9 | 2.1 | 75.9 | 30.7 | 94.6 | 12.1 | 12.4 |
| 0 | 20 | 68 | 0.0 | 228.9 | 11 | 0 | 3 | 32.1 | 2.1 | 70.2 | 37.7 | 92.4 | 11.7 | 12.8 |
| 6 | 0 | 72 | 0.0 | 228.6 | 11 | 1 | 2 | 31.9 | 2.0 | 74.1 | 30.4 | 97.0 | 11.7 | 11.5 |
| 3 | 9 | 173 | 0.3 | 227.8 | 11 | 0 | 3 | 32.0 | 1.9 | 69.8 | 37.7 | 92.4 | 11.7 | 12.4 |
| 4 | 16 | 112 | 0.3 | 227.8 | 11 | 0 | 2 | 26.5 | 2.0 | 72.9 | 30.6 | 94.8 | 12.2 | 13.3 |
| 1 | 2 | 27 | 0.3 | 227.1 | 11 | 0 | 2 | 26.0 | 1.9 | 73.2 | 30.8 | 93.3 | 13.5 | 12.8 |


<!-- case 8 8 4096 tcpv 128 8 None 64 4 s1 -->
## T=8 B=8 n=4096 tcpv 128/8/m16/n64/q4/s1: 0.500 ms, 0 uncertified, 0 wrong, regs 255 spill 66

NEED pairs 3/4096; tier 2 reran 3 work items (row x 32-channel block): 3 as 32 sub-splits of 128 keys (DESIGN D37), 0 over tier 1's 8 KV splits

| launch (order: kernel) | ms |
|---|---|
| 0: void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_ | 0.003 |
| 1: _ea_split_kernel | 0.435 |
| 2: _ea_combine_kernel | 0.015 |
| 3: _ea_split_kernel | 0.041 |
| 4: _ea_combine_kernel | 0.006 |

Timers build: 0 uncertified, 0 wrong, output bits equal to the plain build. Keys that lost bits when sliced: 34 of 262144 in the cache.

Phase clocks (TIMERS build): 512 programs on 188 SMs (at most 1 at once per SM), 8.0 tiles each; clock 2.34 GHz; launch span 489.0 us; SMs busy 88% of the span; program 157.6 us mean (144.4-181.8).

| part | cycles per tile | us per tile | share of program time |
|---|---|---|---|
| scores (_tc_logits, windowed fallback) | 15321 | 6.55 | 33.3% |
| weights (exp2) | 4551 | 1.95 | 9.9% |
| tile partial (Z, _tc_pv) | 19923 | 8.52 | 43.3% |
| merge | 2614 | 1.12 | 5.7% |
| rest of the loop (load waits, loop control) | 2526 | 1.08 | 5.5% |
| prologue (per program) | 4195 | 1.79 | 1.1% |
| epilogue (per program) | 4699 | 2.01 | 1.3% |

Fallbacks: windowed scores in 34 of 4096 tiles (33 programs; 34 of them by key column, 34 columns, the other 0 whole tile), float64 exp2 in 260 tiles (208 programs). Program us mean: 162.2 with a fallback (230), 153.8 without (282). Longest tile: 36.1 us (median program's longest 25.1).

Uncertified scores: 544 in 34 key columns of 34 tiles (1.00 columns per such tile, at most 1); 34 of the columns are keys that lost bits when sliced; the columns' visible rows are 100% uncertified.

Slowest programs (us; phases summed over the program's tiles):

| pid_m | pid_s | SM | start | program | tiles | windowed | f64 exp2 | longest tile | prologue | scores | weights | partial | merge | rest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 55 | 4 | 163 | 168.2 | 181.8 | 8 | 1 | 4 | 25.7 | 1.7 | 55.1 | 40.4 | 68.1 | 8.6 | 6.5 |
| 44 | 1 | 14 | 0.0 | 178.7 | 8 | 0 | 2 | 27.6 | 2.0 | 55.4 | 26.3 | 70.9 | 9.5 | 12.1 |
| 28 | 0 | 4 | 0.0 | 177.4 | 8 | 0 | 2 | 27.7 | 1.9 | 53.1 | 26.2 | 72.5 | 9.8 | 11.6 |
| 8 | 1 | 152 | 0.0 | 177.4 | 8 | 0 | 2 | 27.6 | 1.9 | 53.3 | 26.5 | 71.5 | 9.9 | 11.8 |
| 45 | 0 | 7 | 0.0 | 175.9 | 8 | 0 | 2 | 27.6 | 2.0 | 53.6 | 26.2 | 70.5 | 9.8 | 11.4 |
| 48 | 2 | 70 | 0.0 | 175.6 | 8 | 1 | 1 | 27.6 | 2.0 | 59.5 | 19.1 | 71.2 | 9.8 | 12.0 |
| 30 | 0 | 28 | 0.0 | 175.4 | 8 | 0 | 2 | 27.6 | 2.0 | 53.9 | 26.4 | 70.0 | 9.8 | 11.2 |
| 8 | 2 | 160 | 0.0 | 175.4 | 8 | 1 | 1 | 27.5 | 1.9 | 58.5 | 19.1 | 72.0 | 9.7 | 11.2 |


<!-- case 8 1 16384 tcpv 128 8 None 64 4 l0 -->
## T=8 B=1 n=16384 tcpv 128/8/m16/n64/q4/l0: 0.290 ms, 0 uncertified, 0 wrong, regs 255 spill 156

NEED pairs 2/512; tier 2 reran 2 work items (row x 32-channel block): 2 as 64 sub-splits of 256 keys (DESIGN D37), 0 over tier 1's 24 KV splits

| launch (order: kernel) | ms |
|---|---|
| 0: void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_ | 0.003 |
| 1: _ea_split_kernel | 0.216 |
| 2: _ea_combine_kernel | 0.008 |
| 3: _ea_split_kernel | 0.054 |
| 4: _ea_combine_kernel | 0.009 |

Timers build: 0 uncertified, 0 wrong, output bits equal to the plain build. Keys that lost bits when sliced: 22 of 131072 in the cache.

Phase clocks (TIMERS build): 192 programs on 188 SMs (at most 1 at once per SM), 10.7 tiles each; clock 2.32 GHz; launch span 237.1 us; SMs busy 92% of the span; program 214.3 us mean (58.4-237.1).

| part | cycles per tile | us per tile | share of program time |
|---|---|---|---|
| scores (_tc_logits, windowed fallback) | 3408 | 1.47 | 7.3% |
| weights (exp2) | 3916 | 1.69 | 8.4% |
| tile partial (Z, _tc_pv) | 10455 | 4.50 | 22.4% |
| merge | 3604 | 1.55 | 7.7% |
| rest of the loop (load waits, loop control) | 24472 | 10.54 | 52.5% |
| prologue (per program) | 5107 | 2.20 | 1.0% |
| epilogue (per program) | 3409 | 1.47 | 0.7% |

Fallbacks: windowed scores in 22 of 2048 tiles (20 programs; 22 of them by key column, 22 columns, the other 0 whole tile), float64 exp2 in 133 tiles (104 programs). Program us mean: 223.9 with a fallback (112), 200.8 without (80). Longest tile: 34.8 us (median program's longest 29.1).

Uncertified scores: 352 in 22 key columns of 22 tiles (1.00 columns per such tile, at most 1); 22 of the columns are keys that lost bits when sliced; the columns' visible rows are 100% uncertified.

Slowest programs (us; phases summed over the program's tiles):

| pid_m | pid_s | SM | start | program | tiles | windowed | f64 exp2 | longest tile | prologue | scores | weights | partial | merge | rest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 3 | 147 | 0.0 | 237.1 | 11 | 0 | 3 | 28.9 | 2.4 | 17.6 | 34.9 | 50.2 | 16.9 | 114.3 |
| 5 | 20 | 117 | 0.0 | 236.5 | 11 | 1 | 3 | 29.0 | 2.3 | 15.0 | 36.1 | 50.1 | 17.5 | 114.6 |
| 1 | 2 | 27 | 0.0 | 234.8 | 11 | 0 | 2 | 28.7 | 2.6 | 17.4 | 27.5 | 50.3 | 17.4 | 118.7 |
| 2 | 8 | 80 | 0.0 | 233.5 | 11 | 0 | 2 | 29.2 | 2.0 | 16.9 | 26.7 | 48.0 | 17.3 | 120.9 |
| 4 | 4 | 100 | 0.0 | 232.7 | 11 | 0 | 2 | 29.1 | 2.2 | 16.0 | 26.7 | 49.4 | 17.4 | 120.4 |
| 5 | 6 | 103 | 0.0 | 232.7 | 11 | 1 | 2 | 31.3 | 1.9 | 17.2 | 28.8 | 50.6 | 18.0 | 115.4 |
| 0 | 8 | 56 | 0.0 | 232.7 | 11 | 0 | 2 | 28.8 | 2.3 | 14.6 | 26.7 | 49.9 | 17.4 | 119.8 |
| 4 | 20 | 116 | 0.0 | 232.2 | 11 | 0 | 2 | 29.4 | 1.9 | 18.9 | 26.7 | 48.3 | 17.2 | 118.3 |


