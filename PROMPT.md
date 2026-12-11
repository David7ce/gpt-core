# PROMPT — implement the model in `SPEC.md`

Paste everything below the line into an agent, with `SPEC.md` attached or in
context. Replace `<LANGUAGE>` first. Nothing else is needed.

---

You are implementing a GPT from a written specification. The specification in
`SPEC.md` is normative: it fixes the data pipeline, the parameter set, the order
of operations, the derivative rules, the optimiser and the sampling procedure.
Your job is to realise it exactly, not to improve it.

**Deliverable.** One file, `<LANGUAGE>`, that runs a complete training and
sampling session in one process:

1. loads or generates the corpus path given as the first argument (default
   `input.txt`; if missing, use `conformance/corpus.txt`);
2. trains for 1000 steps, printing `step <k> | loss <value>` each step;
3. prints 20 samples, each on its own line, prefixed `sample <i>: `;
4. accepts `--steps N`, `--seed N` and `--corpus PATH`.

**Constraints — these are part of the contract.**

- Standard library only. No PyTorch, TensorFlow, JAX, NumPy, no autodiff library,
  no tokenizer library, no downloaded model, no pretrained weights, no network
  access at run time.
- No bias vectors, no dropout, no weight decay, no learning-rate warm-up, no
  batching, no checkpointing. Their absence is the model, not an omission.
- The autodiff must be written out: a scalar node type with value, gradient,
  children and local derivatives, and a reverse topological pass (SPEC §7).
- IEEE-754 doubles. Do not use float16/bfloat16 anywhere.
- Determinism: same seed, same output, run after run.

**Where implementations usually go wrong.** Check each of these against
`SPEC.md` before reporting:

- `BOS` at *both* ends of every document (R4), and as a target (R21);
- the pre-loop RMSNorm plus the per-block RMSNorm, i.e. the first block
  normalises twice (R14) — do not "fix" it;
- one normalisation shared by `Q`, `K`, `V`, but a *separate* one for the MLP
  (R13, R15);
- causality by cache bounds only, no mask matrix (R17);
- embeddings initialised `N(0, 0.08²)`, not scaled (R8);
- Adam bias correction using `k+1`, and the learning rate decaying as
  `0.01·(1 − k/1000)` with zero-based `k` (R24, R25);
- softmax always max-subtracted (R20).

**Definition of done.** All nine conformance checks in `conformance/README.md`
pass, specifically: `V = 16` and `3840` parameters on the fixed corpus, first-step
loss within `0.10` of `log 16 = 2.7726`, final loss below `1.5`, every sample
composed only of corpus characters and at most 16 long, identical output for two
runs with the same seed, and logits for position `p` unchanged when future tokens
are appended.

**Report.** When you finish, output (a) the file, (b) a table with one row per
check: id, measured value, pass/fail, and (c) one sentence on anything in
`SPEC.md` you found ambiguous. Do not silently work around an ambiguity — say it.
