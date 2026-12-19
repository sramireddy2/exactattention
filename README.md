<div align="center">

# ExactAttention

**Ask a language model the same thing twice, and the attention step gives you the same answer.**
**Down to the last bit, on any batch size and any of the CPUs and GPUs tested.**

[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)
![Triton](https://img.shields.io/badge/Triton-3.9-f47230)
![NVIDIA](https://img.shields.io/badge/NVIDIA-Blackwell-76B900?logo=nvidia&logoColor=white)
![Tests](https://img.shields.io/badge/tests-222%20passing-0aac23)
![Output](https://img.shields.io/badge/output-bit--exact-6a4ce2)

[Why](#why-this-exists) · [How it works](#how-it-works) · [Is it better?](#is-it-better-than-what-exists-today) ·
[Use it](#how-to-use-it) · [Speed](#how-fast-is-it) · [Proof](#how-do-i-know-it-works)

</div>

Language models are not as repeatable as they look. Send the same prompt with randomness turned off
and you can still get different text, because the math inside depends on who else is using the GPU
at that moment.

ExactAttention is a version of attention, the step where a model looks back at what it has read, that
does not have this problem. Here is what that looks like when the same 512 keys are cut into chunks
or stored in a different order:

```text
$ python examples/quickstart.py
standard attention, 1 chunk vs 8 chunks : 60 of 64 outputs changed
standard attention, keys reordered      : 59 of 64 outputs changed
ExactAttention, keys reordered          :  0 of 64 outputs changed
```

It is a research project, not a product. It costs speed, and [how much](#how-fast-is-it) is
measured below.

## Why this exists

Computers round after every addition, so the order you add numbers in changes the answer.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/order-dark.svg">
    <img alt="(0.1 + 0.2) + 0.3 gives 0.6000000000000001, but 0.1 + (0.2 + 0.3) gives 0.6" src="docs/img/order-light.svg" width="820">
  </picture>
</p>

Attention adds up thousands of numbers for every token. To go fast, a GPU splits that work into
pieces, and how it splits depends on the batch, the length of the text and the chip. A different
split means a different order, and the last bits change. Usually that is invisible. Sometimes it
tips the model from one word to another, and everything after that word is different.

That matters when you want to:

- **debug** a bad answer you can no longer reproduce;
- **compare** two models without the noise of two runs;
- **speed up** generation with draft tokens (speculative decoding) and get the text you would have
  had without them;
- **move** a workload to another GPU and know nothing changed;
- **train** on a model's own outputs, where the trainer should see what the sampler saw.

## How it works

Most fixes force everyone to add in the same order. ExactAttention makes the order not matter.

It [defines](docs/SPEC.md) the answer as the exact sum, rounded once at the end. Exact sums have no
order, so there is only one right answer, however the work is split.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/problem-dark.svg">
    <img alt="Standard attention: one KV split gives output bits A, eight splits give different bits B. ExactAttention: any split, batch, draft tree or GPU gives one answer, the exact result rounded once" src="docs/img/problem-light.svg" width="820">
  </picture>
</p>

Working with every digit would be far too slow. So the kernel uses fast integer math, keeps track of
how far off it could be, and checks whether that could change the rounded answer. If it could not,
the answer is proven correct. If it could, that piece is done again exactly.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/certify-dark.svg">
    <img alt="If the error range lies between two rounding lines only one answer is possible, so it is kept. If the range crosses a line, the result is recomputed exactly" src="docs/img/certify-light.svg" width="820">
  </picture>
</p>

On a real model this works out well: all 917,504 attention rows of Qwen3-0.6B over 2,048 tokens were
proven with the 64-bit integer version, with none left to redo.

The GPU kernel does most of this on tensor cores, the fast matrix units normally used for approximate
math. [docs/KERNEL.md](docs/KERNEL.md) walks through it.

## Is it better than what exists today?

**It is more reliable, and it is slower.** If you only want text as fast as possible, use standard
attention. If you need the same bits every time, here is how the options compare.

| | Standard attention | Deterministic modes in [vLLM](https://docs.vllm.ai/en/latest/features/batch_invariance/) and [SGLang](https://docs.sglang.io/docs/advanced_features/deterministic_inference) | ExactAttention |
|---|---|---|---|
| **Idea** | Add in whatever order is fastest | Everyone adds in the same fixed order | The order cannot matter |
| **Same result for any batch size** | No | Yes | Yes |
| **Same result if the split size changes** | No | No, the split size is part of the recipe | Yes |
| **Same result on a different chip** | No | Not promised. vLLM [says](https://docs.vllm.ai/en/latest/usage/reproducibility/) same hardware and same version only | Yes on all three tested: x86 CPU, Intel Arc, NVIDIA Blackwell |
| **What it costs** | Nothing | SGLang [reports](https://lmsys.org/blog/2025-09-22-sglang-deterministic/) 34% slower on average, for the whole engine | 1.7–2.0× the attention time when decoding from large caches, 2.9–8.2× from small ones, up to 11.5× when checking drafts |
| **Covers the whole model** | Yes | Yes | No, attention only |
| **Ready for production** | Yes | Yes (vLLM calls its mode beta) | No, not wired into an engine |

The two costs are not directly comparable: SGLang's is a full engine, mine is the attention step
alone.

**What changes when you use it**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/results-dark.svg">
    <img alt="Share of rows that change. CPU vs Intel GPU: standard bf16 98.7%, standard fp32 9.7%, ExactAttention 0. Speculative vs one-by-one decoding: standard 47 of 48, standard attention with row-invariant linears 47 of 48, ExactAttention with row-invariant linears 0 of 48" src="docs/img/results-light.svg" width="820">
  </picture>
</p>

- **Moving between chips stops changing results.** Standard bf16 attention gave different bits on
  98.7% of rows when moved from a CPU to an Intel GPU. ExactAttention changed none.
- **Draft tokens stop changing the text.** With standard attention, speculative decoding drifted from
  normal decoding at the fifth token. With ExactAttention, all 48 tokens and every bit behind them
  matched. The last two bars in that chart both compute the linear layers one row at a time, so
  attention is the only difference between them.
- **Results land closer to the true value.** About 3× fewer outputs differ from a float64
  calculation than with standard fp32 attention.

**Use something else if** you need speed first, a drop-in engine feature today, or a whole model that
repeats exactly. Attention is one part of that; the matrix multiplies around it need their own fix,
such as the [batch-invariant kernels](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
from Thinking Machines.

**Closest related work.** [Certunda](https://arxiv.org/abs/2612.12468) (December 2026) is a separate
project built on the same principle: round the exact result once, and certify it. It goes wider,
covering every operation in a Llama model with matching bits on NVIDIA and AMD GPUs. This project
goes deeper on one step: it keeps 24-bit attention weights where Certunda rounds them to bf16, and
times a tuned attention kernel against FlashInfer, which that paper leaves unmeasured.

## How to use it

### 1. Try it (one minute, no GPU)

```bash
git clone https://github.com/sramireddy2/exactattention
cd exactattention
pip install -e .
python examples/quickstart.py
```

### 2. Call it from Python

Inputs and outputs are bf16 numbers stored as raw `uint16` bits, so "the same" means exactly the
same.

```python
import numpy as np
from exactattn import attention, bf16_bits_to_float32, default_alpha, float_to_bf16_bits

rng = np.random.default_rng(0)
q = float_to_bf16_bits(rng.standard_normal((2, 64)))      # 2 queries
k = float_to_bf16_bits(rng.standard_normal((100, 64)))    # 100 keys
v = float_to_bf16_bits(rng.standard_normal((100, 64)))    # 100 values
alpha = default_alpha(64)                                 # the usual 1/sqrt(d) scale

bits = attention(q, k, v, alpha)       # the exact answer, shape (2, 64)
out = bf16_bits_to_float32(bits)       # back to ordinary floats
```

`attention` is the slow, simple reference. These give the same bits, faster:

| you have | call | you also need |
|---|---|---|
| any CPU | `exactattn.cpu.attention_cpu(q, k, v, alpha)` | Linux or WSL with g++; run `make -C csrc` once |
| PyTorch on a CPU, Intel or NVIDIA GPU | `exactattn.torch_impl.attention_torch(q, k, v, alpha, mask, device="cuda")` | `torch`; `mask` is a (queries, keys) array of True/False |
| an NVIDIA GPU | `exactattn.triton_kernels.attention_triton(q, k, v, alpha, kv_len, device="cuda", use_tc=True, use_tc_pv=True)` | `torch` and `triton`; query `i` sees the first `kv_len[i]` keys |

Each returns `(bits, flags)`. A nonzero flag marks a row the fast path could not prove; it has already
been recomputed exactly for you. The PyTorch and Triton versions take keys up to 128 numbers wide
(a power of two for Triton).

`attention_triton` copies data to and from the GPU, so it is for checking results. To keep data on
the GPU, as the speed tests do, call `launch` in the same file.

### 3. Check your own machine

This runs real Qwen3-0.6B attention heads and compares a fingerprint (SHA-256) of the output with the
one stored in this repo:

```bash
pip install torch
python scripts/fixture.py check --backend torch:cpu     # a couple of minutes
```

`ALL MATCH` means your machine produced the same bits as mine. You can also use `cpp` (seconds, after
`make -C csrc`), `torch:cuda`, `torch:xpu`, or `tritontcpv:cuda` for the tensor-core kernel. On a GPU
it prints the fingerprint of standard attention too, which varies by device.

### 4. Run the tests or the speed comparison

```bash
pip install -e ".[test]" && pytest
python scripts/bench_vs_flashinfer.py --out results/my_gpu.md   # NVIDIA GPU with flashinfer installed
```

Tests for PyTorch, Triton and the C++ kernel need those installed. To run on Georgia Tech's free PACE
tier, as I did, see [scripts/pace/README.md](scripts/pace/README.md).

## How fast is it?

Slower than the best standard kernel, and the goal was to find out by how much. The chart compares
one attention step with [FlashInfer](https://github.com/flashinfer-ai/flashinfer), a fast kernel
library that engines like vLLM and SGLang can use.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-dark.svg">
    <img alt="Step time of exact attention divided by FlashInfer's, per shape: decode 1.74-1.96x against a 2x goal, verify 3.74-11.52x against a 5x goal" src="docs/img/speed-light.svg" width="820">
  </picture>
</p>

- **Decode** writes one new token. The goal was within 2× when the cache is too big for the chip's
  fast memory. Met on 4 of 4.
- **Verify** checks 8 draft tokens at once. The goal was within 5× for 4K tokens or more. Met on
  2 of 4.

<details>
<summary><b>The numbers, and the cases that cost more</b></summary>

B is the number of sequences, followed by the tokens cached for each.

| goal | shape | FlashInfer (ms) | exact (ms) | ratio | met |
|---|---|---|---|---|---|
| decode | B=1, 64K | 0.187 | 0.337 | **1.80×** | ✅ |
| decode | B=8, 16K | 0.359 | 0.649 | **1.81×** | ✅ |
| decode | B=32, 4K | 0.360 | 0.706 | **1.96×** | ✅ |
| decode | B=32, 16K | 1.407 | 2.448 | **1.74×** | ✅ |
| verify | B=1, 4K | 0.013 | 0.060 | **4.80×** | ✅ |
| verify | B=1, 16K | 0.021 | 0.202 | **9.54×** | ❌ |
| verify | B=8, 4K | 0.035 | 0.400 | **11.52×** | ❌ |
| verify | B=8, 16K | 0.363 | 1.356 | **3.74×** | ✅ |

Two passes are close: decode at B=32, 4K by 2% and verify at B=1, 4K by 4%. Outside the two goals,
decoding from small caches (134 MB or less) takes 2.9–8.2× FlashInfer's time, and verify at 1K tokens
4.1–5.8×.

Measured on one NVIDIA RTX PRO 6000 Blackwell against FlashInfer 0.7.4: bf16, width 128, 16 query
heads over 8 key/value heads, CUDA graphs, default settings, run 1146.

</details>

The two misses have known causes: one is limited by memory traffic, the other by steps that must
wait for each other. [docs/KERNEL.md](docs/KERNEL.md#what-limits-the-speed) explains both and what
would help. The [design log](docs/DESIGN.md) has all 47 decisions, including the ones that made
things slower.

## How do I know it works?

| check | result |
|---|---|
| All 917,504 attention rows of Qwen3-0.6B (2,048 tokens), computed with two very different splits | 0 rows differ, 0 needed recomputing ([report](results/validation_qwen3-0.6b.md)) |
| 6,144 real rows, Intel Arc GPU vs x86 CPU, two separate implementations | 0 rows differ ([report](results/cross_device_qwen3-0.6b.md)) |
| 4,096 real rows on an NVIDIA Blackwell GPU, with PyTorch and with the Triton kernels | same SHA-256 as the CPU |
| 48 tokens of speculative decoding vs normal decoding, on a CPU | same tokens, same bits ([report](results/spec_decode_qwen3-0.6b.md)) |
| 222 tests, including comparisons with a slow reference that uses whole-number math and never rounds early | all pass |

The limits: one small model on real data, one NVIDIA GPU, and no test yet inside a serving engine.

## What's in the repo

| path | what it is |
|---|---|
| [`examples/quickstart.py`](examples/quickstart.py) | the demo at the top of this page |
| [`docs/SPEC.md`](docs/SPEC.md) | the exact definition of the answer, with proofs |
| [`docs/KERNEL.md`](docs/KERNEL.md) | how the GPU kernel works and what limits it |
| [`docs/DESIGN.md`](docs/DESIGN.md) | every decision, measurement and dead end |
| [`src/exactattn/`](src/exactattn) | the code: reference, PyTorch version and Triton kernels |
| [`csrc/`](csrc) | the C++ CPU kernel |
| [`scripts/`](scripts) | benchmarks, checks, and the code that draws these figures |
| [`results/`](results), [`fixtures/`](fixtures) | reports, and the real data behind the fingerprint check |

## What's next

The speed work is done. The open steps are running it inside a real serving engine, testing larger
models, and shrinking the cache format, which is what would speed up the slowest case.

## License

Apache 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE). `fixtures/qwen3_0.6b_heads.npz` holds
activations from [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0), computed on
WikiText-2 text (CC BY-SA).
