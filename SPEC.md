# gpt-core — Specification

**Version** 0.1 · **Status** normative · **Target** `microgpt.py`, Andrej Karpathy,
gist [`8627fe0`](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95)

This document defines one model completely. An implementation is conformant when
it satisfies every requirement marked **MUST** here and every check in
[`conformance/`](conformance/). Language, runtime and hardware are free. The
wording is deliberate: *what* must happen is fixed, *how* is not.

Requirements are numbered `R1…R26` so they can be cited in review.

---

## 1. Scope

The model is a decoder-only transformer with causal multi-head attention, one
hidden layer by default, trained by next-token prediction with a hand-written
reverse-mode autodiff and Adam, then sampled autoregressively.

Fixed and not negotiable for conformance: the seven hyperparameters in §4, the
absence of bias vectors, the order of normalisation, and the sampling procedure.
Everything else (data structures, vectorisation, numerics beyond §10) is an
implementation detail.

Out of scope by design: batching, parallelism, checkpointing, dropout, weight
decay, learning-rate warm-up, sub-word tokenisers, any pretrained component.

---

## 2. Symbols

| Symbol | Meaning |
|---|---|
| `V` | vocabulary size, `|Σ| + 1` |
| `d` | model width, 16 |
| `L` | number of transformer layers, 1 |
| `H` | attention heads, 4 |
| `d_h` | head width, `d / H` = 4 |
| `T_max` | context window, 16 positions |
| `n` | positions used for one document, `≤ T_max` |
| `Σ` | alphabet of the corpus |

---

## 3. Data and vocabulary

**R1.** The corpus is a list of non-empty strings (documents), read in file
order, stripped of surrounding whitespace, empty lines discarded.

**R2.** The alphabet `Σ` is the set of characters occurring anywhere in the
corpus, sorted by code point. `V = |Σ| + 1`.

**R3.** Character ids are the index of the character in `Σ`, so `0 … V−2`. The
last id, `V−1`, is reserved and named `BOS`.

**R4.** Encoding a document `d` of length `m` produces
`[BOS, id(d₁), …, id(dₘ), BOS]`: **both** ends. The model must therefore learn
where a name starts and where it ends.

**R5.** One training step consumes one document, truncated to the context:
`n = min(T_max, |encoded| − 1)`. Positions are `0 … n−1`; the prediction target
of position `p` is the token at `p+1`.

**R6.** The corpus is shuffled once before training, with a seeded generator
(seed 42), and step `k` uses `docs[k mod N]`. Shuffling changes which document a
step sees; it must not change their contents.

---

## 4. Parameters

**R7.** The model has exactly these tensors, and no others:

| Tensor | Shape | Role |
|---|---|---|
| `wte` | `V × d` | token embedding |
| `wpe` | `T_max × d` | position embedding |
| `layerℓ.wq`, `wk`, `wv`, `wo` | `d × d` | attention projections |
| `layerℓ.fc1` | `4d × d` | MLP expand |
| `layerℓ.fc2` | `d × 4d` | MLP contract |
| `lm_head` | `V × d` | logits |

**R8.** Every scalar is initialised independently as `N(0, σ²)` with `σ = 0.08`.
No zeros, no scaling by fan-in, no orthogonal init.

**R9.** There are **no bias vectors** anywhere and no learned normalisation
parameters. This is a deliberate departure from GPT-2; see §12.

**R10.** Default configuration: `d = 16`, `L = 1`, `H = 4`, `d_h = 4`,
`T_max = 16`. With these values the parameter count is

```
2·V·d  +  T_max·d  +  L·(4d² + 8d²)   =   32·V + 3328
```

This is an exact integer identity and is checked in `conformance/`.

---

## 5. Forward pass

**R11. Embedding.** For token `t` at position `p`:
`h = wte[t] + wpe[p]`, then `h = RMSNorm(h)`.

**R12. RMSNorm** of a vector `x` of length `d`:

```
RMSNorm(x) = x / sqrt( (1/d)·Σ xᵢ² + ε ),    ε = 1e-5
```

The epsilon is added **inside** the square root, before the inverse. There is no
mean subtraction, no scale, no shift.

**R13. Pre-norm residual structure.** Inside each layer, the stream `h` is never
overwritten by its normalised copy. For each layer, in this order:

1. `residual = h`
2. `ĥ = RMSNorm(h)`
3. attention from `ĥ` (R14–R17), producing `a`
4. `h = a + residual`
5. `residual = h`
6. `ĥ = RMSNorm(h)`
7. MLP from `ĥ` (R18), producing `m`
8. `h = m + residual`

The block output is added to the **unnormalised** stream. Normalisation happens
only on the way into a sub-block.

**R14. A known quirk, kept.** The embedding is normalised before the loop (R11)
and again at step 2 of the first layer, so the first layer's attention sees the
normalisation applied twice. This is harmless (RMSNorm is idempotent up to ε) and
is part of the target semantics. Implementations must not "fix" it.

**R15. Attention projections.** From the single normalised input `ĥ`:

```
Q = ĥ · Wq,    K = ĥ · Wk,    V = ĥ · Wv
```

One normalisation feeds all three projections. `Q, K, V` are `d`-dimensional.

**R16. Heads and cache.** `K` and `V` are appended to the layer's key/value cache
for this position, after projection. Head `h` uses coordinates
`[h·d_h, (h+1)·d_h)` of `Q`, and of every cached `K` and `V`.

Scores for head `h` at position `t`, against every cached position `u ≤ t`:

```
sᵤ = (qₕ · kᵤ) / sqrt(d_h)
```

**R17. Causal mixing.** Weights are `softmax(s)` over `u ≤ t`; the head output is
`Σᵤ αᵤ·vᵤ`. The heads' outputs are concatenated in head order and projected:
`a = concat(...) · Wo`.

Causality is **structural**: future positions do not exist in the cache yet.
There is no mask matrix, no `−∞` fill, and no masking after the softmax.

**R18. MLP.** `m = fc2 · ReLU(fc1 · ĥ)`. Hidden width is `4d`. ReLU is
`max(0, x)`, not GELU, not SiLU, not SwiGLU.

**R19. Logits.** `z = h · lm_head`, one vector of length `V` per position. No
bias, no softmax, no temperature here.

**R20. Softmax** must subtract the maximum logit first:

```
softmax(z)ᵢ = exp(zᵢ − max z) / Σⱼ exp(zⱼ − max z)
```

---

## 6. Loss

**R21.** For one document, with `p` from 1 to `n`, the loss is the mean negative
log-likelihood of the target token:

```
L(θ) = −(1/n) · Σₚ log pθ(tₚ₊₁ | t₁…tₚ)
```

where `pθ` at position `p` is the softmax of the logits produced with the cache
holding positions `1…p`. Targets are the encoded tokens shifted by one; the
final `BOS` is a target, which is how the model learns to stop.

---

## 7. Backward

**R22.** Gradients are computed by reverse-mode differentiation over the scalar
computation graph, in reverse topological order, accumulating contributions:

```
for every child c of node v:   grad[c] += grad[v] · ∂v/∂c
```

The loss node starts with gradient 1. A node used twice accumulates twice; this
is the only subtlety and it is not optional.

**R23.** The complete derivative table is:

| Operation | Local derivative |
|---|---|
| `a + b` | `1`, `1` |
| `a · b` | `b`, `a` |
| `aᵏ` | `k·aᵏ⁻¹` |
| `log a` | `1/a` |
| `exp a` | `exp a` |
| `ReLU a` | `1` if `a > 0`, else `0` |

RMSNorm, softmax, attention and the loss need no special rule: they are composed
from the six above. If an implementation introduces a fused primitive, its
derivative must be the derivative of that composition.

---

## 8. Optimisation

**R24. Adam**, with `β₁ = 0.85`, `β₂ = 0.99`, `ε = 10⁻⁸`. For step `k` (`k = 0 …
999`, zero-based) and gradient `g`:

```
m ← β₁·m + (1−β₁)·g
v ← β₂·v + (1−β₂)·g²
m̂ = m / (1 − β₁^(k+1))
v̂ = v / (1 − β₂^(k+1))
θ ← θ − ηₖ · m̂ / (sqrt(v̂) + ε)
```

**R25.** The step size decays linearly and needs no scheduler object:

```
ηₖ = 0.01 · (1 − k / 1000)
```

After each update, every gradient is reset to zero. Moments `m` and `v` are never
reset. There is no weight decay, no clipping, no warm-up.

**R26.** Training runs 1000 steps, unconditionally. There is no validation split,
no early stopping and no checkpoint: the model is sampled in the same process
that trained it.

---

## 9. Generation

**R27. Sampling**, per position `p = 0 … T_max−1`:

1. run the forward pass with the cache holding the tokens generated so far,
   starting from a single `BOS`;
2. `pᵢ = softmax(zᵢ / T)` with `T = 0.5`;
3. draw one token by categorical sampling with weights `pᵢ`;
4. if the token is `BOS`, stop; otherwise append it to the output and continue.

**R28.** Decoding maps ids back through `Σ`. Generate 20 independent samples,
each with an empty cache. `T = 0.5` sharpens the distribution; `T = 1` would
return the model's own probabilities.

---

## 10. Numerics

**R29.** Use IEEE-754 binary64 (or wider) throughout. `float16` and
`bfloat16` are not conformant: they change the loss trajectory.

**R30.** Accumulation order is free; the results in `conformance/vectors.json`
carry the tolerance that order-of-summation differences justify.

---

## 11. Conformance

An implementation is conformant when it passes `C1…C9` in
[`conformance/README.md`](conformance/README.md). In short: correct vocabulary and
parameter counts, a loss at step 1 close to `log V`, causality that survives
appending future tokens, softmax invariance to a constant shift, samples drawn
only from the alphabet, deterministic output under a fixed seed, and a final loss
below the published threshold on the fixed corpus.

Passing them is necessary, not sufficient: they are cheap checks that catch the
errors that actually happen (forgotten `BOS`, post-norm residuals, missing bias-free
assumption, mask applied after softmax, learning rate applied before bias correction).

---

## 12. Differences from the blueprint

`blueprint.png` is the same idea drawn earlier and is *illustrative only*. Where
it disagrees with this document, this document wins.

| Blueprint | Specification | Why |
|---|---|---|
| MLP with `b₁`, `b₂` | no biases | GPT-2's biases were dropped; they cost parameters and buy nothing at this size |
| explicit mask `M` in `softmax(QKᵀ/√d + M)` | no mask, cache bounds the sum | the mask is equivalent and cheaper; it also makes causality visible in the data flow |
| `Norm` | RMSNorm | no mean subtraction, no learned gain |
| `softmax` shown before `Y = A·V` | unchanged in meaning; softmax is always max-subtracted | numerical stability |
| `Model` shows `P ∈ ℝ^{T×d}` | `wpe ∈ ℝ^{T_max×d}` | the table is fixed, not learned per sequence |

---

## 13. Attribution

The model and the reference implementation are Andrej Karpathy's
([`microgpt.py`](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95)).
The gist carries no explicit licence; it is cited here, not redistributed. The
text of this specification is released under CC BY 4.0 — reuse it, keep the
attribution.
