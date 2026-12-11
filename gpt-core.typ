// gpt-core.typ
// The specification in SPEC.md, expressed as mathematics.
// Reference implementation: microgpt.py (Andrej Karpathy, gist 8627fe0).
// Compile: typst compile gpt-core.typ

#set page(margin: (x: 2.5cm, y: 2cm))
#set text(size: 10.5pt, lang: "en")
#set par(justify: true, spacing: 0.9em)
#set heading(numbering: "1.")

#let softmax = math.op("softmax")
#let rmsnorm = math.op("RMSNorm")
#let relu = math.op("ReLU")

#align(center)[
  #text(size: 17pt, weight: "bold")[GPT — Generative Model] \
  #text(size: 11pt)[#emph[microgpt.py] read as mathematics] \
  #text(size: 9pt)[after Andrej Karpathy]
]

One file, no dependencies, no pretrained weights: a tokenizer, a scalar autograd,
a one-layer transformer, Adam, and a sampling loop. The text below is the same
program written as equations; every symbol has exactly one line of code behind it.

#v(0.4em)

#align(center, block(
  width: 100%, inset: 8pt, radius: 2pt, stroke: 0.6pt,
)[
  $ "DATA" -> "TOKENS" -> "EMBEDDINGS" -> "TRANSFORMER" -> "DISTRIBUTION" -> "TOKENS" $
])

= Data and tokens

The dataset is a finite list of documents (names), shuffled once:

$ cal(D) = {d^((1)), dots, d^((N))}, quad d^((i)) in Sigma^* . $

The alphabet is every character that occurs in the corpus; the vocabulary is that
alphabet plus one reserved delimiter:

$ Sigma = "sorted"(union.big_(i=1)^N "chars"(d^((i)))), quad
  V = |Sigma| + 1, quad "BOS" = V - 1 . $

Encoding is a bijection between characters and the ids $0, dots, V-2$, and every
document is padded on _both_ sides with `BOS`, so that the model can learn both
where a name starts and where it ends:

$ c : Sigma -> {0, dots, V-2}, quad
  tau(d) = ("BOS", c(d_1), dots, c(d_m), "BOS") . $

One step of training consumes one document, truncated to the context window:

$ t = tau(d), quad n = min(T_"max", |tau(d)| - 1) . $

= Parameters

Every parameter is a scalar leaf in a computation graph, drawn once from a
zero-mean Gaussian and never loaded from anywhere else:

$ theta = (E, P, {W_Q, W_K, W_V, W_O, W_1, W_2}_(ell=1)^L, W_"head"), quad
  theta_i tilde.op cal(N)(0, sigma^2), quad sigma = 0.08 . $

$ E in RR^(V times d), quad P in RR^(T_"max" times d), quad
  W_Q, W_K, W_V, W_O in RR^(d times d), $

$ W_1 in RR^(4d times d), quad W_2 in RR^(d times 4d), quad
  W_"head" in RR^(V times d) . $

There are no bias vectors anywhere. The first hidden state is the sum of a token
row and a position row, normalised:

$ H^((0)) = rmsnorm(E[t] + P[p]), quad
  rmsnorm(x) = x / sqrt(frac(1, d) sum_(i=1)^d x_i^2 + epsilon), quad epsilon = 10^(-5) . $

The residual stream is what the blocks add to; the normalisation is applied on the
way _into_ each sub-block, never to the stream itself. Because the embedding sum is
normalised once before the loop and again at the head of the first block, the first
block in fact sees the normalisation twice — this is harmless and is kept, since
the graph must stay differentiable through the residual path.

= Transformer

For each layer $ell = 1, dots, L$, with $hat(H) = rmsnorm(H)$ computed once per
sub-block:

$ Q = hat(H) W_Q, quad K = hat(H) W_K, quad U = hat(H) W_V . $

The width is split into $H$ heads of size $d_h = d\/H$; head $h$ reads coordinates
$h d_h, dots, (h+1) d_h - 1$. Scores are scaled dot products, and values are mixed
by the softmax of those scores:

$ s_(t,u)^((h)) = (q_t^((h)))^T k_u^((h)) \/ sqrt(d_h) quad (u <= t), quad
  alpha_(t,dot)^((h)) = softmax(s_(t,dot)^((h))), quad
  o_t^((h)) = sum_(u <= t) alpha_(t,u)^((h)) u_u^((h)) . $

The causal mask $M$ is implicit: keys and values are only ever _appended_ to the
cache, and the sum runs over $u <= t$, so future positions do not exist yet. The
heads are concatenated and projected back into the stream:

$ O_t = o_t^((1)) || dots.h.c || o_t^((H)), quad
  H <- H + O W_O . $

The MLP block is a fresh normalisation, a $4 times$ expansion, a ReLU, and a
projection — again added to the un-normalised stream:

$ hat(H) = rmsnorm(H), quad
  H <- H + W_2 relu(W_1 hat(H)) . $

Each layer keeps its own cache, extended one position per token:

$ cal(K)_ell <- cal(K)_ell || k_p, quad
  cal(V)_ell <- cal(V)_ell || u_p . $

A sequence of length $n$ therefore costs $O(n^2 d)$ multiply–adds in the forward
pass, and each new token costs $O(n d)$.

= Prediction

The last stream state is projected onto the vocabulary, once per position:

$ Z = H^((L)) W_"head" in RR^V, quad
  p(t_(p+1) | t_(<=p)) = softmax(Z) . $

The softmax subtracts the maximum logit before exponentiating, which leaves the
distribution unchanged and keeps the exponentials finite:

$ softmax(z)_i = exp(z_i - z_"max") / sum_(j=1)^V exp(z_j - z_"max"), quad
  z_"max" = max_j z_j . $

= Learning

The loss of one document is the mean cross-entropy over its $n$ prediction
positions:

$ cal(L)(theta) = -1/n sum_(p=1)^n log p_theta(t_(p+1) | t_(<=p)) . $

Backward is reverse-mode differentiation on the scalar graph. Write
$overline(v) = partial cal(L) \/ partial v$ for the gradient a node holds; the loss
starts at one, and nodes are visited in reverse topological order, so every
gradient is complete before it is used:

$ overline(c) <- overline(c) + overline(v) partial v \/ partial c quad
  "for every child" c "of" v . $

The whole derivative table is six local rules:

$ partial/(partial a)(a + b) = 1, quad
  partial/(partial a)(a b) = b, quad
  partial/(partial a) a^k = k a^(k-1), $

$ partial/(partial a) log a = 1/a, quad
  partial/(partial a) exp(a) = exp(a), quad
  partial/(partial a) relu(a) = cases(1 & "if" a > 0, 0 & "otherwise") . $

The update is Adam, with first and second moment buffers and bias correction,
followed by a linear decay of the step size and a reset of the gradients:

$ m <- beta_1 m + (1 - beta_1) g, quad
  v <- beta_2 v + (1 - beta_2) g^2, quad g = nabla_theta cal(L), $

$ hat(m) = m / (1 - beta_1^k), quad
  hat(v) = v / (1 - beta_2^k), quad
  theta <- theta - eta_k hat(m) / (sqrt(hat(v)) + epsilon), quad
  eta_k = eta_0 (1 - k/K), $

$ g <- 0 . $

= Generation

Inference reuses the same forward pass, with the cache starting empty and the
prompt reduced to a single `BOS`. Logits are divided by a temperature, sampled
categorically, and appended; the loop stops at `BOS` or at $T_"max"$ characters:

$ p^((T)) = softmax(Z \/ T), quad
  t_(p+1) tilde.op p^((T)), quad
  t <- t || t_(p+1) . $

$ "stop if" t_(p+1) = "BOS", quad
  "decode" hat(d) = c^(-1)(t_1) dots c^(-1)(t_m) . $

Lower $T$ sharpens the distribution, higher $T$ flattens it; $T = 1$ recovers the
model's own probabilities.

= Computational primitives

#align(center, block(
  width: 100%, inset: 8pt, radius: 2pt, stroke: 0.6pt,
)[
  $
    & "ENCODE" && quad "characters" -> "token ids" \
    & "LOOKUP" && quad "token id" -> "embedding row" \
    & "NORM" && quad "scale to unit RMS" \
    & "MATMUL" && quad "linear map, no bias" \
    & "ATTENTION" && quad "causal context mixing" \
    & "RESIDUAL" && quad "add back to the stream" \
    & "NONLINEARITY" && quad "ReLU" \
    & "LOSS" && quad "cross-entropy" \
    & "BACKWARD" && quad "gradient of the loss" \
    & "UPDATE" && quad "Adam step" \
    & "SAMPLE" && quad "probability" -> "token" \
    & "DECODE" && quad "token id" -> "character"
  $
])

#align(center, block(
  width: 100%, inset: 8pt, radius: 2pt, stroke: 0.6pt,
)[
  $ "TRAIN" = "FORWARD" -> "LOSS" -> "BACKWARD" -> "UPDATE" $
])

#align(center, block(
  width: 100%, inset: 8pt, radius: 2pt, stroke: 0.6pt,
)[
  $ "INFER" = "FORWARD" -> "SAMPLE" -> "APPEND" -> "REPEAT" $
])

= Constants

#align(center, block(breakable: false, table(
  columns: (auto, auto, 1fr),
  stroke: none,
  align: (left, left, left),
  inset: (x: 6pt, y: 4pt),
  table.hline(stroke: 0.8pt),
  [*Symbol*], [*Value*], [*Meaning*],
  table.hline(stroke: 0.4pt),
  [$V$], [$27$], [vocabulary on names.txt: 26 letters plus `BOS`],
  [$d$], [$16$], [model width],
  [$L$], [$1$], [transformer layers],
  [$H$], [$4$], [attention heads],
  [$d_h$], [$4$], [head width, $d\/H$],
  [$T_"max"$], [$16$], [context window],
  [$K$], [$1000$], [training steps],
  [$eta_0$], [$0.01$], [initial learning rate],
  [$beta_1, beta_2$], [$0.85, 0.99$], [Adam moment decays],
  [$epsilon$], [$10^(-8)$], [Adam denominator offset],
  [$sigma$], [$0.08$], [initialisation std. dev.],
  [$T$], [$0.5$], [sampling temperature],
  table.hline(stroke: 0.8pt),
)))

*Semantics:* every operation must preserve its mathematical meaning, tensor
dimensions and execution dependencies.

*Implementation:* any language, representation, runtime or hardware. No pretrained
weights. No external model or framework implementing the core operations.

#align(center)[
  $ "One model. Any implementation. Same semantics." $
]
