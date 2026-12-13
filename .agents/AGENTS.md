# Repository Agent Rules (`.agents/AGENTS.md`)

> Always-on workspace rules for AI coding agents working in `ecg-heartbeat-cbm`. All spec-coding files live inside `.agents/`.

## 1. Spec-Coding Workflow (Mandatory on Every Task & Prompt)

1. **Read before acting**: Before planning or editing code, read [`.agents/spec.md`](spec.md), [`.agents/tasks.md`](tasks.md), and [`.agents/evidence.md`](evidence.md).
2. **Respect spec boundaries**: Stay strictly within `spec.md` (`## Goal`, `## Architecture / Schema`, `## Out of scope`, `## Acceptance`) and `tasks.md` (`## Not allowed`). Never silently add unrequested scope, dependencies, or architectural changes. If requirements, schemas, constraints, or acceptance criteria change, update `spec.md` **first** (bump `Version`, update `Updated`, and append an entry to `## Changelog`).
3. **Adjust spec-coding files after every task and change (Mandatory)**: After **every** completed task or code, config, UI, documentation, or verification change, review and adjust all relevant files in `.agents/`:
   - Update `.agents/spec.md` (bump `Version`, `Updated`, and append to `## Changelog`) whenever goals, architecture, constraints, schemas, UI structure, or acceptance criteria change.
   - Update `.agents/tasks.md` (add new tasks as needed, keep `Files` accurate, and update task statuses in **both** `## Status Summary` and the `## T<N>` detail sections).
   - Update `.agents/evidence.md` (append factual rows to `## Recorded runs` for every verification command executed, and update `## Before merge` checkboxes only after directly observing commands pass after the final edit).
4. **Synchronize `.agents/tasks.md` continuously**:
   - Mark the active task `in_progress` in **both** the top `## Status Summary` table and its `## T<N>: ...` detail section when starting it.
   - Mark it `done` (or `blocked`) when its verification `Run` command passes after your final edit, updating `Files` if any paths changed.
5. **Record factual proof in `.agents/evidence.md`**:
   - After every test, audit, build, training run, evaluation, or smoke check, append a row to `## Recorded runs` with the exact date, task ID, command, observed metrics/counts, artifact paths, and status.
   - Check off `- [x]` items in `## Before merge` **only** after directly observing the verification command pass after your final edit. Never extrapolate, estimate, or invent metrics.
6. **Keep `README.md` synchronized after every prompt**: Review and update [`../README.md`](../README.md) (and [`../experiments/README.md`](../experiments/README.md) when experiment runners change) after every prompt/task so capabilities, commands, architecture, project layout, and reported metrics stay accurate and consistent with the codebase.

## 2. Hard Repository Invariants

- **Spec location**: Keep all spec-coding artifacts inside `.agents/` (`spec.md`, `tasks.md`, `evidence.md`, `AGENTS.md`); do not scatter agent spec files at the repository root.
- **Python & CUDA environment**: Use `.venv_new` (`.venv_new/bin/python`) and preserve the `torch==2.5.1+cu121` pin in `requirements.txt` unless the user explicitly approves a driver/CUDA upgrade.
- **Read-only external data & sibling repos**: Never write to or mutate `/nfs/data8/schlegel/git/ecg-cbm/data`, `data/georgia_ecg`, or sibling repositories (`ecg-cbm`, `ecg-data-repo`).
- **Strict evaluation isolation**: PTB-XL Test Fold 10 (`test_fold: 10`) and Georgia 12-Lead ECG are strictly held-out evaluation sets; never train, tune hyperparameters, or fit preprocessors/thresholds on them.
- **Clean git hygiene**: Never commit raw datasets (`data/*`), checkpoints (`models/*`, `checkpoints/`), binary caches/weights (`*.pt`, `*.pkl`, `*.npz`), or local secrets (`explorer/.env`).
- **Interpretability & backward compatibility**: Preserve BatchNorm-safe MC-Dropout (`batch_size=1` support), unsupervised concept masking (`mask_unsupervised_concepts`), stop-grad isolation for detached CBMs, per-timestamp probability-simplex & mutual-exclusivity constraints on dense segmentation CBMs/CEMs, legacy checkpoint loading, and exact linear-head intervention math in `explorer/build_vercel.py`.

## 3. Definition of Done

A task or prompt is complete **only when**:
1. Its verification `Run` command in `.agents/tasks.md` has been executed after the final edit and passed;
2. All spec-coding files in `.agents/` have been reviewed and adjusted after the prompt/change:
   - `.agents/spec.md` remains consistent with the implementation (version bumped & changelog updated if behavior/constraints/UI changed);
   - `.agents/tasks.md` status and `Files` are updated in both `## Status Summary` and the task detail section;
   - `.agents/evidence.md` contains the recorded run row and any newly satisfied `- [x]` checklist items; and
3. [`../README.md`](../README.md) has been reviewed and updated to reflect any user-facing changes, with all hard repository invariants intact.
