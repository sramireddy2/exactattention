<div align="center">

# ExactAttention

**Attention that gives you the same bits every time.**
**Any batch size, any split, on every CPU and GPU I tested.**

[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)
![Triton](https://img.shields.io/badge/Triton-3.9-f47230)
![NVIDIA](https://img.shields.io/badge/NVIDIA-Blackwell-76B900?logo=nvidia&logoColor=white)
![Tests](https://img.shields.io/badge/tests-222%20passing-0aac23)
![Output](https://img.shields.io/badge/output-bit--exact-6a4ce2)

[Why](#why-i-built-it) · [How it works](#how-it-works) · [Is it better?](#is-it-better-than-what-is-out-there) ·
[Use it](#how-to-use-it) · [Speed](#how-fast-is-it) · [Proof](#how-i-know-it-works) · [Takeaways](#what-i-took-away)

</div>

Turn the randomness off in a language model, send the same prompt twice, and you can still get two
different answers. The math inside can depend on who else is on the GPU at that moment.

I built a version of attention that does not do that. Attention is the step where the model looks
back at everything it has read. Here it is on 512 keys, cut into chunks or shuffled:

```text
$ python examples/quickstart.py
standard attention, 1 chunk vs 8 chunks : 60 of 64 outputs changed
standard attention, keys reordered      : 59 of 64 outputs changed
ExactAttention, keys reordered          :  0 of 64 outputs changed
```

This is a research project, not a product. It costs speed, and I measured [how much](#how-fast-is-it).

## Why I built it

Computers round after every addition. So the order you add in changes the answer.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/order-dark.svg">
    <img alt="(0.1 + 0.2) + 0.3 gives 0.6000000000000001, but 0.1 + (0.2 + 0.3) gives 0.6" src="docs/img/order-light.svg" width="820">
  </picture>
</p>

Attention adds up thousands of numbers for every token. To go fast, the GPU splits that work into
pieces, and the split depends on the batch, the length of the text and the chip. New split, new
order, different last bits. Most of the time you never notice. Sometimes it flips one word, and
everything after that word is different.

That hurts when you want to:

- **debug** a bad answer and cannot get it to happen again;
- **compare** two models without run-to-run noise in the way;
- **use draft tokens** (speculative decoding) and still get the text you would have had without them;
- **switch GPUs** and know nothing changed;
- **train** on a model's own outputs, where the trainer should see what the sampler saw.

## How it works

The usual fix is to make everyone add in the same order. I went the other way and made the order not
matter.

The answer is [defined](docs/SPEC.md) as the exact sum, rounded once at the end. An exact sum has no
order. There is one right answer, and it does not care how you split the work.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/problem-dark.svg">
    <img alt="Standard attention: one KV split gives output bits A, eight splits give different bits B. ExactAttention: any split, batch, draft tree or GPU gives one answer, the exact result rounded once" src="docs/img/problem-light.svg" width="820">
  </picture>
</p>

Doing everything exactly would be far too slow. So the kernel does fast integer math and keeps track
of how far off it could be. If that error cannot change the rounded answer, the answer is proven and
we move on. If it can, that piece gets redone exactly.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/certify-dark.svg">
    <img alt="If the error range lies between two rounding lines only one answer is possible, so it is kept. If the range crosses a line, the result is recomputed exactly" src="docs/img/certify-light.svg" width="820">
  </picture>
</p>

The redo has to be rare or this falls apart. On Qwen3-0.6B over 2,048 tokens, the 64-bit integer
version proved all 917,504 attention rows. Zero redos.

On the GPU, most of the work runs on tensor cores, the fast matrix units people normally use for
approximate math. [docs/KERNEL.md](docs/KERNEL.md) has the details.

## Is it better than what is out there?

**More reliable, yes. Faster, no.** If you just want text as fast as possible, use standard attention.
If you need the same bits every time, here is how the options stack up.

| | Standard attention | Deterministic modes in [vLLM](https://docs.vllm.ai/en/latest/features/batch_invariance/) and [SGLang](https://docs.sglang.io/docs/advanced_features/deterministic_inference) | ExactAttention |
|---|---|---|---|
| **Idea** | Add in whatever order is fastest | Everyone adds in the same fixed order | The order cannot matter |
| **Same result for any batch size** | No | Yes | Yes |
| **Same result if the split size changes** | No | No, the split size is part of the recipe | Yes |
| **Same result on a different chip** | No | Not promised. vLLM [says](https://docs.vllm.ai/en/latest/usage/reproducibility/) same hardware and same version only | Yes on all three tested: x86 CPU, Intel Arc, NVIDIA Blackwell |
| **What it costs** | Nothing | SGLang [reports](https://lmsys.org/blog/2025-09-22-sglang-deterministic/) 34% slower on average, for the whole engine | 1.7–2.0× the attention time when decoding from large caches, 2.9–8.2× from small ones, up to 11.5× when checking drafts |
| **Covers the whole model** | Yes | Yes | No, attention only |
| **Ready for production** | Yes | Yes (vLLM calls its mode beta) | No, not wired into an engine |

Do not compare those two costs directly. SGLang's is a full engine, mine is the attention step alone.

**What you get for the cost**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/results-dark.svg">
    <img alt="Share of rows that change. CPU vs Intel GPU: standard bf16 98.7%, standard fp32 9.7%, ExactAttention 0. Speculative vs one-by-one decoding: standard 47 of 48, standard attention with row-invariant linears 47 of 48, ExactAttention with row-invariant linears 0 of 48" src="docs/img/results-light.svg" width="820">
  </picture>
</p>

- **You can change chips.** I ran the same 6,144 rows on a CPU and an Intel GPU. Standard bf16
  attention gave different bits on 98.7% of them. Mine changed none.
- **You can use draft tokens.** With standard attention, speculative decoding drifted from normal
  decoding at the fifth token. With ExactAttention all 48 tokens matched, and so did every bit behind
  them. The last two bars both run the linear layers one row at a time, so attention is the only
  difference between them.
- **You land closer to the true value.** About 3× fewer outputs differ from a float64 calculation
  than with standard fp32 attention.

**Where it does not help.** If you need speed first, or something you can turn on in an engine today,
use something else. It also does not make a whole model repeatable on its own. The matrix multiplies
around attention need their own fix, like the
[batch-invariant kernels](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
from Thinking Machines.

**Closest related work.** [Certunda](https://arxiv.org/abs/2612.12468) (December 2026) is a separate
project on the same principle: round the exact result once, and certify it. It goes wider, covering
every operation in a Llama model with matching bits on NVIDIA and AMD GPUs. I went deeper on one step.
I keep 24-bit attention weights where Certunda rounds them to bf16, and I time a tuned attention
kernel against FlashInfer, which that paper leaves unmeasured.

## How to use it

### 1. Try it (one minute, no GPU)

```bash
git clone https://github.com/sramireddy2/exactattention
cd exactattention
pip install -e .
python examples/quickstart.py
```

### 2. Call it from Python

Everything goes in and out as bf16 stored in raw `uint16` bits, so "the same" means exactly the same.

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

`attention` is the slow, simple reference. These give you the same bits, faster:

| you have | call | you also need |
|---|---|---|
| any CPU | `exactattn.cpu.attention_cpu(q, k, v, alpha)` | Linux or WSL with g++; run `make -C csrc` once |
| PyTorch on a CPU, Intel or NVIDIA GPU | `exactattn.torch_impl.attention_torch(q, k, v, alpha, mask, device="cuda")` | `torch`; `mask` is a (queries, keys) array of True/False |
| an NVIDIA GPU | `exactattn.triton_kernels.attention_triton(q, k, v, alpha, kv_len, device="cuda", use_tc=True, use_tc_pv=True)` | `torch` and `triton`; query `i` sees the first `kv_len[i]` keys |

Each returns `(bits, flags)`. A nonzero flag means the fast path could not prove that row, and it has
already been redone exactly for you. The PyTorch and Triton versions take keys up to 128 numbers wide
(a power of two for Triton).

`attention_triton` copies data to and from the GPU, so use it to check results, not to time them. To
keep data on the GPU, call `launch` in the same file. That is what my speed tests do.

### 3. Check your own machine

This runs real Qwen3-0.6B attention heads and compares a fingerprint (SHA-256) of your output with
mine:

```bash
pip install torch
python scripts/fixture.py check --backend torch:cpu     # a couple of minutes
```

`ALL MATCH` means your machine got the same bits mine did. You can also pass `cpp` (seconds, after
`make -C csrc`), `torch:cuda`, `torch:xpu`, or `tritontcpv:cuda` for the tensor-core kernel. On a GPU
it also prints the fingerprint of standard attention, which varies by device.

### 4. Run the tests or the speed comparison

```bash
pip install -e ".[test]" && pytest
python scripts/bench_vs_flashinfer.py --out results/my_gpu.md   # NVIDIA GPU with flashinfer installed
```

The PyTorch, Triton and C++ tests need those installed. I ran the NVIDIA numbers on Georgia Tech's
free PACE tier. If you have access, [scripts/pace/README.md](scripts/pace/README.md) shows how.

## How fast is it?

Slower than the best standard kernel. I wanted to know by how much, so I timed one attention step
against [FlashInfer](https://github.com/flashinfer-ai/flashinfer), a fast kernel library that engines
like vLLM and SGLang can use.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-dark.svg">
    <img alt="Step time of exact attention divided by FlashInfer's, per shape: decode 1.74-1.96x against a 2x goal, verify 3.74-11.52x against a 5x goal" src="docs/img/speed-light.svg" width="820">
  </picture>
</p>

- **Decode** writes one new token. My goal was within 2× when the cache is too big for the chip's fast
  memory. Hit it on 4 of 4.
- **Verify** checks 8 draft tokens at once. My goal was within 5× at 4K tokens or more. Hit it on 2 of 4.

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

Two of those passes are close: decode at B=32, 4K by 2% and verify at B=1, 4K by 4%. Outside the two goals,
decoding from small caches (134 MB or less) takes 2.9–8.2× FlashInfer's time, and verify at 1K tokens
4.1–5.8×.

Measured on one NVIDIA RTX PRO 6000 Blackwell against FlashInfer 0.7.4: bf16, width 128, 16 query
heads over 8 key/value heads, CUDA graphs, default settings, run 1146.

</details>

I know why the two misses miss. One is stuck on memory traffic, the other on steps that have to wait
for each other. [docs/KERNEL.md](docs/KERNEL.md#what-limits-the-speed) explains both and what would
help.

## How I know it works

| check | result |
|---|---|
| All 917,504 attention rows of Qwen3-0.6B (2,048 tokens), computed with two very different splits | 0 rows differ, 0 needed recomputing ([report](results/validation_qwen3-0.6b.md)) |
| 6,144 real rows, Intel Arc GPU vs x86 CPU, two separate implementations | 0 rows differ ([report](results/cross_device_qwen3-0.6b.md)) |
| 4,096 real rows on an NVIDIA Blackwell GPU, with PyTorch and with the Triton kernels | same SHA-256 as the CPU |
| 48 tokens of speculative decoding vs normal decoding, on a CPU | same tokens, same bits ([report](results/spec_decode_qwen3-0.6b.md)) |
| 222 tests, including comparisons with a slow reference that uses whole-number math and never rounds early | all pass |

What I have not tested: bigger models, a second NVIDIA GPU, or a real serving engine.

## What I took away

Changing the definition beat forcing an order. Once the answer is the exact sum rounded once, the
split, the batch and the chip all stop mattering at the same time.

Instruction counts lied to me. I rewrote one step to be 2.7× shorter on paper and it came out 30%
slower on the GPU. The count is a hint. The timer decides.

Fixing the thing you aimed at is not the same as getting faster. My last two changes each sped up one
kind of tile and gave the time back on another. Neither beat the version before them, so I reverted
both.

On the worst case, math is not the problem. The exact cache is bigger than bf16 and no longer fits in
fast memory. A better loop does not fix that. A smaller cache would.

The [design log](docs/DESIGN.md) has all 47 decisions, including the ones that made things slower.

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

I am done with the speed work. Next would be running it inside a real serving engine, testing bigger
models, and shrinking the cache format, which is what the slowest case needs.

## License

Apache 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE). `fixtures/qwen3_0.6b_heads.npz` holds
activations from [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0), computed on
WikiText-2 text (CC BY-SA).
