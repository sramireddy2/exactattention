"""See the problem and the fix in a few seconds. Needs only NumPy, no GPU.

    pip install -e .
    python examples/quickstart.py

One query attends to 512 keys. A serving engine may cut those keys into chunks, or store them in a
different order. Neither should change the answer. With ordinary floating-point sums it does.
"""
import numpy as np

from exactattn import attention, bf16_bits_to_float32, default_alpha, float_to_bf16_bits

N, D = 512, 64
rng = np.random.default_rng(0)
# The library takes and returns bf16 as raw uint16 bit patterns, so results compare exactly.
q = float_to_bf16_bits(rng.standard_normal((1, D)))
k = float_to_bf16_bits(rng.standard_normal((N, D)))
v = float_to_bf16_bits(rng.standard_normal((N, D)))
alpha = default_alpha(D)                     # softmax's usual 1/sqrt(d), in base 2


def standard(k, v, chunks=1):
    """Ordinary fp32 attention: sum each chunk of keys, then add the chunk totals."""
    qf, kf, vf = (bf16_bits_to_float32(x) for x in (q[0], k, v))
    w = np.array([np.exp2(np.float32(np.dot(key, qf)) * alpha) for key in kf], np.float32)
    top, bottom = np.zeros(D, np.float32), np.float32(0)
    for part in np.array_split(np.arange(N), chunks):
        t, b = np.zeros(D, np.float32), np.float32(0)
        for j in part:
            t, b = t + w[j] * vf[j], b + w[j]
        top, bottom = top + t, bottom + b
    return top / bottom


def exact(k, v):
    return attention(q, k, v, alpha, out="fp32")[0]


def differ(a, b):
    return f"{int((a != b).sum()):2d} of {D} outputs changed"


shuffled = rng.permutation(N)
print("standard attention, 1 chunk vs 8 chunks :", differ(standard(k, v), standard(k, v, chunks=8)))
print("standard attention, keys reordered      :", differ(standard(k, v), standard(k[shuffled], v[shuffled])))
print("ExactAttention, keys reordered          :", differ(exact(k, v), exact(k[shuffled], v[shuffled])))
