# gpt-core

A minimal GPT written as a **specification**, not as code: small enough to read
in one sitting, precise enough that a person — or an AI — can implement it from
scratch and obtain the same model.

```
gpt-core/
├── SPEC.md          normative: data → parameters → forward → loss → backward → optimiser → sampling
├── PROMPT.md        the block you paste into an agent, with the delivery contract
├── AGENTS.md        rules for agents working in this repository
├── blueprint.png    the model as a diagram (illustrative, not normative)
├── gpt-core.typ     the same model as typeset mathematics (Typst, editable source)
├── gpt-core.tex     LaTeX port of the previous file
├── gpt-core.pdf     rendered document (generated, do not edit)
└── conformance/     what "correct" means: fixed corpus, vectors, checks
```

## Where this comes from

The reference implementation is [`microgpt.py`](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95)
by Andrej Karpathy: 200 lines, no dependencies, no pretrained weights. This
repository does not contain that code; it contains the description that the code
realises, so that the description can be implemented in any language and checked.

## How to use it

- **To understand it**: read `gpt-core.pdf` (3 pages of mathematics).
- **To implement it**: give an agent `PROMPT.md` and `SPEC.md`. Nothing else is
  needed; the prompt says what to deliver and how it will be judged.
- **To verify an implementation**: `conformance/README.md` and
  `conformance/vectors.json` turn "same semantics" into numbers.

## What it is not

Not a framework, not a training run, not a checkpoint, not scalable. There is no
batching, no dropout, no positional interpolation, no bias vectors, no tokenizer
beyond characters, and no efficiency work of any kind. Those are deliberate
omissions, not gaps: the model is the smallest thing that still deserves to be
called a GPT.

## Status

`v0.1` — complete for implementation. The specification targets `microgpt.py`
exactly; where the blueprint diagram differs from it, `SPEC.md` §11 lists the
difference and the specification wins.

Specification text: CC BY 4.0. The reference implementation is cited, not
redistributed.
