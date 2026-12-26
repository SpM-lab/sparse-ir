# AGENTS.md

This file provides guidance to AI agents (Claude Code and others) working with
code in this repository.

## Project Overview

**sparse-ir** is the Python wrapper for the sparse intermediate representation
(IR) of many-body Green's functions. It exposes a pure-Python API
(`src/sparse_ir/`: `basis.py`, `sampling.py`, `dlr.py`, `sve.py`, `kernel.py`,
`poly.py`, `augment.py`, `basis_set.py`) built on top of the `libsparseir` C
library, called through `ctypes` via the `pylibsparseir` package.

For the downstream-facing, compact index (physics conventions, silent-failure
pitfalls, API and tutorial links), see [`doc/llms.txt`](doc/llms.txt). This
file is the entry point for working *on* the repository; `CLAUDE.md` is a thin
pointer to it.

## Authoritative Rules

The authoritative rule set for this project is
[`tensor4all-agent-rules`](https://github.com/tensor4all/tensor4all-agent-rules),
read with:

```sh
gh api repos/tensor4all/tensor4all-agent-rules/contents/rules/index.md -H 'Accept: application/vnd.github.raw'
```

This repository's governing language rule file is `python.md` (`rules/python.md`
in `spm-agent-rules`; `tensor4all-agent-rules` does not yet have a separate
Python rule file).

If the command fails (for example, no `gh` or no network), read the sibling
checkouts instead: `../tensor4all-agent-rules/rules/index.md` for the shared
rules and `../spm-agent-rules/rules/index.md` for the SpM-lab rules, including
the language file. Say that you used a local copy, which may be stale. If a
rule file you need is not available from either source, stop and say so; do not
guess a rule.

## Shared Rules

Read the SpM-lab shared agent rules before making changes:
<https://github.com/SpM-lab/spm-agent-rules> — start at `rules/index.md` and
load only the rule files the current task needs.

For this repository, that is normally:

- `rules/common.md` — cross-language repository policy
- `rules/ffi-boundary.md` — the C boundary: dtype, contiguity, status codes
- `rules/numerical-conventions.md` — the physics contracts every wrapper must
  state
- `rules/testing.md` — what the test suite must actually cover
- `rules/python.md` — `sparse-ir`- and `ctypes`-specific guidance

If network access is unavailable, look for a sibling checkout at
`../spm-agent-rules`.

## Repository-Specific Rules

See [`REPOSITORY_RULES.md`](REPOSITORY_RULES.md) for this repository's
verified layout, native-library loading, dev setup, and test/CI commands.

## Agent Skills

- [`.agents/skills/sparse-ir-python-usage/SKILL.md`](.agents/skills/sparse-ir-python-usage/SKILL.md)
  — task-oriented guidance for downstream agents writing Python code with
  sparse-ir: choosing IR vs DLR, sampling, fit/evaluate shapes, and the
  `positive_only` and reduced-Matsubara-index pitfalls.

## Releases

For any release work — bumping the version, changing the `pylibsparseir`
range, tagging, or checking PyPI and conda — follow the shared
[`sparse-ir-release`](https://github.com/SpM-lab/spm-agent-rules/blob/main/skills/sparse-ir-release/SKILL.md) skill (offline:
`../spm-agent-rules/skills/sparse-ir-release/SKILL.md`). This repository is
step 4 of it (`python.md`): it starts only after `pylibsparseir` is on both PyPI
and the `spm-lab` conda channel.

## Precedence

Repository-local rules in `REPOSITORY_RULES.md` override the shared rules
when they are more specific. Say so in the pull request when the override
affects a review. When `tensor4all-agent-rules` and `spm-agent-rules` disagree
for this repository, the SpM-lab file wins — the repository's own canon wins
over the shared rule set.
