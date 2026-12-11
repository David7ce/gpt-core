# Conformance

"Same semantics" is only a claim until it is measured. This directory holds the
measurement: one fixed corpus, one fixed seed, nine checks, and the numbers the
reference implementation produced when it ran.

Two kinds of fact live here, and they have different status:

- **integers** (`vocab_size`, `num_params`) — must match exactly, no tolerance;
- **behaviour** (loss values, samples) — bounded by the `pass_if` rules in
  `vectors.json`; the reference numbers are evidence, not equality.

## The fixed profile

| | |
|---|---|
| corpus | [`corpus.txt`](corpus.txt) — 8 names, 15 distinct letters |
| seed | 42 |
| width / layers / heads | `d=16`, `L=1`, `H=4`, `d_h=4` |
| context | `T_max=16` |
| steps | 1000, `lr₀=0.01`, linear decay |
| Adam | `β=(0.85, 0.99)`, `ε=1e-8` |
| init | `N(0, 0.08²)` |
| sampling | `T=0.5`, 20 samples |

Why such a small corpus: it keeps the run under two minutes in pure Python, and
it makes overfitting *expected* — with 8 names the model memorises them. That is
a feature for testing, because it means a correct implementation must reproduce
them, and an implementation with a broken residual path will not.

## The nine checks

| id | what is measured | passes when |
|---|---|---|
| C1 | vocabulary | `V = 16`, `BOS = 15`, exactly |
| C2 | parameter count | `3840`, equal to `32·V + 3328`, exactly |
| C3 | loss of step 1, before any update | within `0.10` of `log V = 2.7726` |
| C4 | causality | logits at position `p` do not change when tokens after `p` are appended (`≤ 1e-12`) |
| C5 | softmax stability | `softmax(z)` and `softmax(z + c)` agree (`≤ 1e-12`) |
| C6 | samples | only alphabet characters, length `≤ 16`, terminated by `BOS` |
| C7 | learning | last training loss `≤ 1.5` |
| C8 | determinism | two runs with seed 42 are byte-identical |
| C9 | autograd accumulation | for `y = a·a + a` at `a = 3`, `dy/da = 7` (`≤ 1e-12`) |

### Why these, and not others

Each one maps to a specific way implementations of this spec actually break:

- **C1/C2** catch a mistyped vocabulary (forgetting `BOS`) and a parameter table
  with a stray bias vector — the blueprint of this model has them, this spec does
  not, so the count is a sharp fingerprint.
- **C3** catches initialisation mistakes. With `σ = 0.08` and RMS-normalised
  inputs, the logits are small, so the model starts near uniform and its loss
  must sit just above `log V`. A wrong `σ`, a missing normalisation, or a
  zero-initialised head moves this number.
- **C4** is the causal mask, tested as behaviour rather than as structure. It
  catches both a missing mask and a mask applied after the softmax.
- **C5** is the max-subtraction requirement; a naive softmax overflows on
  realistic logits and fails this.
- **C6** exercises decode, `BOS` handling and the length bound.
- **C7** proves the whole chain — forward, loss, backward, Adam — moved the
  parameters in the right direction, on a corpus where success is unambiguous.
- **C8** proves the seed actually controls both initialisation and sampling.
- **C9** isolates the one non-obvious rule of reverse-mode autodiff: a node used
  twice must receive both contributions. An implementation that *assigns* rather
  than *accumulates* gradients still trains, badly and undetectably, without it.

### What is deliberately not checked

Speed, memory, code structure, sample novelty, and behaviour on `names.txt`
(32k names). On that corpus a correct implementation reaches roughly `2.0–2.2`
after 1000 steps and produces new, plausible names; it is the better demo and the
worse test, because it needs a download and the target numbers are statistical.

## Reproducing the reference numbers

1. Take `microgpt.py` from the gist pinned in `vectors.json`.
2. Put `corpus.txt` next to it, renamed `input.txt`.
3. Run it with a Python 3 interpreter.

Expected: `vocab size: 16`, `num params: 3840`, first loss `≈ 2.7454`, final loss
`≈ 0.4777`, and 20 samples that are the eight input names in some order. Around
100 seconds on one core; most of it is the 1000 backward passes.

## Reporting

When publishing an implementation, quote the nine results as a table
(`id`, `measured`, `pass/fail`). A single failed check is more informative than
a paragraph of claims — and C4 or C9 failing usually explain a model that
trains but predicts badly.
