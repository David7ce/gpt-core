# Operating instructions for agents working in this repository

Engineering standard: follow [STANDARDS.md](https://github.com/David7ce/AgenticHub/blob/main/STANDARDS.md); the rules in this file add to it.

This repository holds a **specification**, not an implementation. If you are
here to build the model, read `PROMPT.md` and work outside this tree; the
deliverable is a program, and a program does not belong in a spec repo.

## What is normative

- `SPEC.md` — the only normative text. Every other file derives from it.
- `conformance/vectors.json` — measured facts. Integers are exact, behaviour is
  bounded by the `pass_if` rules.
- `gpt-core.typ` — the same specification as typeset mathematics. It must not
  disagree with `SPEC.md`; when they differ, `SPEC.md` wins and the Typst file is
  wrong.

## Changing the specification

Semantics are versioned. Before touching `SPEC.md`:

1. Ask whether the change is editorial (wording, examples) or semantic
   (requirements `R1…R30`, hyperparameters, tolerances). Editorial is free;
   semantic is a version bump and needs a reason.
2. A semantic change invalidates `conformance/vectors.json`. Re-run the
   reference, update the numbers, and never invent one: every value in that file
   was produced by a run.
3. Regenerate the rendered document after editing the Typst source:

   ```
   typst compile gpt-core.typ
   ```

   `gpt-core.pdf` is an artefact — regenerate it, never edit it.

## The `.tex` port

`gpt-core.tex` is a LaTeX port of `gpt-core.typ`, kept for people who cannot run
Typst. It is not a second source of truth. If you edit one, edit both, and
compile the `.tex` before committing so the two do not drift.

## Style

- English in every file, including commit messages.
- Requirements stay numbered and testable. "The model should be fast" is not a
  requirement; "loss after 1000 steps ≤ 1.5" is.
- No code in this repository, with one exception: none. Pseudocode is not code,
  and a reference implementation already exists upstream.
- Keep `blueprint.png` untouched. It is a historical illustration, and §12 of
  `SPEC.md` exists precisely because it disagrees with the spec.

## Attribution

`microgpt.py` is Andrej Karpathy's. It is cited, never copied into this tree.
Keep the link and the gist revision in `SPEC.md` and `conformance/vectors.json`
accurate.
