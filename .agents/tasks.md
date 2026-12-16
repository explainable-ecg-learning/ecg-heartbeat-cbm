# Tasks: ECG Heartbeat CBM, CEM & Per-Timestamp Soft-Segmentation

- **Spec**: [`spec.md`](spec.md) (`v0.10`)
- **Evidence**: [`evidence.md`](evidence.md)
- **Rules**: [`AGENTS.md`](AGENTS.md)
- **Updated**: `2026-12-16`

## Status Summary

| ID | Task | Status | Depends on |
|---|---|---|---|
| `T1` | Verify core model, data, loss & Explorer unit/integration test suite | `done` | — |
| `T2` | Verify experiment orchestrator dry-run & result aggregation | `blocked` | `T1` |
| `T3` | Verify window-level & record-level pathology Fold-10 benchmarks | `blocked` | `T2` |
| `T4` | Verify per-timestamp dense soft-seg 3-seed metrics & leakage audit | `blocked` | `T2` |
| `T5` | Verify zero-shot Georgia 12-Lead external validation & figures | `done` | `T4` |
| `T6` | Verify Explorer API, two-part UI, static Vercel bundle & NumPy importer | `done` | `T1` |
| `T7` | Sync documentation (`README.md`, `experiments/README.md`) & git hygiene | `pending` | `T2`, `T6` |
| `T8` | Add per-timestamp probability & mutual-exclusivity constraints to Dense CBM/CEM | `done` | `T1` |
| `T9` | Expose inter-beat Blank/Background concept (`TP (Blank / BG)`) in dense seg & Explorer | `done` | `T6`, `T8` |
| `T10` | Surface 3-seed per-pathology variance (PTB-XL `summary.md` & Georgia OOD) | `done` | `T4`, `T5` |
| `T11` | Implement & evaluate linear-only dense task predictor ablation | `done` | `T4` |
| `T12` | Audit NeuroKit2 multi-method failure cases vs. dense encoder & `σ(t)` triage | `done` | `T1`, `T4` |
| `T13` | Document Heatmap vs. Segmentation storyline & predictor architecture in `README.md` | `done` | `T10`, `T12` |
| `T14` | Audit unclean / noisy PTB-XL quality tiers (`0_clean`..`3_severe_error`) vs. NeuroKit2 | `done` | `T12` |
| `T15` | Update & execute `cbm_inference.ipynb` to align with `v0.6` Segmentation-first suite | `done` | `T11`, `T13`, `T14` |
| `T16` | Fix first-pass revision bugs (`#1`–`#10`) and run second-pass Codex audit | `done` | `T15` |
| `T17` | Realign Explorer UI/API/Vercel to Segmentation-first & NeuroKit2 vs. CBM/CEM storyline | `done` | `T16` |
| `T18` | Build self-contained 15-slide HTML conference presentation for xAI (`docs/xai_presentation.html`) | `done` | `T17` |
| `T19` | Export 16:9 widescreen 15-page PDF presentation for xAI (`docs/xai_presentation.pdf`) | `done` | `T18` |
| `T20` | Streamline xAI HTML & PDF presentations to a 10-slide figure-first pitch deck | `done` | `T19` |
| `T21` | Add visual paper-style Introduction & Motivation slides to xAI pitch decks (12 slides/pages) | `done` | `T20` |
| `T22` | Remodel full 12-slide xAI HTML & PDF pitch decks into a cohesive paper-intro-to-conclusion flow | `done` | `T21` |
| `T23` | Re-anchor xAI HTML & PDF pitch decks on the two-stage Heartbeat Completeness -> Dense Seg + Pathology story (13 slides/pages, all 8 PNGs) | `done` | `T22` |
| `T24` | Add visual CBM vs. CEM comparison slide (Slide 4) to xAI HTML & PDF pitch decks (14 slides/pages) | `done` | `T23` |
| `T25` | Remodel Interactive Web Explorer & Vercel bundle to mirror the two-stage xAI presentation (Intro + CBM vs. CEM + Stage 1 → Stage 2) | `done` | `T24` |

---

## T1: Verify core model, data, loss & Explorer unit/integration test suite
- **Status**: `done`
- **Depends on**: —
- **Files**: `tests/test_pipeline.py`, `src/models.py`, `src/losses.py`, `src/evaluate.py`, `src/dense_seg.py`, `src/pathology.py`, `src/external_data.py`, `explorer/app.py`, `explorer/build_vercel.py`, `explorer/convert_numpy.py`
- **Done when**: Every unit and integration test in `tests/test_pipeline.py` passes with exit code `0` under `.venv_new` (matching `AC-1`), and the exact test count and runtime are recorded in `evidence.md`.
- **Run**: `.venv_new/bin/python -m unittest -v tests/test_pipeline.py`

## T18: Build self-contained 15-slide HTML conference presentation for xAI (`docs/xai_presentation.html`)
- **Status**: `done`
- **Depends on**: `T17`
- **Files**: `docs/xai_presentation.html`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Self-contained 15-slide HTML deck (`docs/xai_presentation.html`) embeds all 8 `assets/*.png` figures via base64 data URIs, covers all 5 xAI research questions + 4-axis robustness + predictor ablations with verified repository numbers, includes keyboard/overview/notes/lightbox/Print-to-PDF support, passes structural HTML checks, and `README.md` is updated.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; h=Path('docs/xai_presentation.html').read_text(); assert h.count('<section class=\"slide')==15 and 'data:image/png;base64,' in h and 'src=\"assets/' not in h"`

## T19: Export 16:9 widescreen 15-page PDF presentation for xAI (`docs/xai_presentation.pdf`)
- **Status**: `done`
- **Depends on**: `T18`
- **Files**: `docs/xai_presentation.pdf`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Native 16:9 widescreen 15-page PDF (`docs/xai_presentation.pdf`) mirrors the xAI storyline + all 8 PNG figures cleanly without clipping or overlap (verified via preview PNGs & PDF page check), and `README.md` / `.agents/` are updated.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; b=Path('docs/xai_presentation.pdf').read_bytes(); import re; n=len(re.findall(rb'/Type\\s*/Page\\b(?!s)', b)); assert b.startswith(b'%PDF-') and n==15, n"`

## T2: Verify experiment orchestrator dry-run & result aggregation
- **Status**: `blocked`
- **Depends on**: `T1`
- **Files**: `experiments/run_all.sh`, `experiments/collect_results.py`, `experiments/results/summary.json`, `experiments/results/summary.md`
- **Done when**: `experiments/run_all.sh --dry-run` prints all suites cleanly with exit code `0`, and `experiments/collect_results.py` regenerates `experiments/results/summary.{json,md}` without errors or unexpected metric drift (matching `AC-2`).
- **Run**: `bash experiments/run_all.sh --dry-run && .venv_new/bin/python experiments/collect_results.py`

## T3: Verify window-level & record-level pathology Fold-10 benchmarks
- **Status**: `blocked`
- **Depends on**: `T2`
- **Files**: `src/train.py`, `src/evaluate.py`, `src/soft_seg.py`, `src/pathology.py`, `experiments/run_window_softseg.sh`, `experiments/run_pathology.sh`, `experiments/results/summary.md`
- **Done when**: Fold-10 metrics for `cbm_softseg`, `cbm_softseg_masked`, `cem_softseg`, `blackbox_softseg`, and `pathology_{blackbox,cbm,cbm_detached,cem}` are verified against `AC-3` (including `U`-wave OIS leakage reduction and counterfactual flip rate) and logged in `evidence.md`.
- **Run**: `bash experiments/run_eval.sh --run-dir models/cbm_softseg_masked --split test --interventions --uncertainty --faithfulness`

## T4: Verify per-timestamp dense soft-seg 3-seed metrics & leakage audit
- **Status**: `blocked`
- **Depends on**: `T2`
- **Files**: `src/dense_seg.py`, `experiments/run_dense_paper_suite.sh`, `experiments/eval_dense_task_uncertainty.py`, `experiments/plot_seg_comparison.py`, `experiments/results/summary.json`, `assets/segmentation_comparison.png`
- **Done when**: Multi-seed (`42, 43, 44`) `wave6` (`dense_blackbox`, `dense_multitask`, `dense_cbm_joint`, `dense_cbm_detached`, `dense_cem`) and `fiducial24` metrics in `experiments/results/summary.json` satisfy `AC-4` (including `dense_cbm_detached` Hard Macro-Dice `≥ 0.945`, Excess Leakage `Δ ≤ 0.005`, and `dense_cem` Bnd/Int `σ ≥ 2.1×`).
- **Run**: `.venv_new/bin/python experiments/collect_results.py && .venv_new/bin/python experiments/plot_seg_comparison.py`

## T5: Verify zero-shot Georgia 12-Lead external validation & figures
- **Status**: `done`
- **Depends on**: `T4`
- **Files**: `src/external_data.py`, `experiments/eval_external_georgia.py`, `experiments/plot_external_georgia.py`, `experiments/results/external_georgia_eval.json`, `assets/external_georgia_segmentation.png`
- **Done when**: Zero-shot evaluation metrics across `8,770` `0_clean` Georgia 12-Lead records satisfy `AC-5` (NK2 `QRS`/`P` F1, canonical cycle rate, `LBBB`/`IAVB` interval AUROC, 4-class pathology AUROC) and the showcase figure regenerates cleanly.
- **Run**: `.venv_new/bin/python experiments/eval_external_georgia.py --help && .venv_new/bin/python experiments/plot_external_georgia.py`

## T6: Verify Explorer API, two-part UI, static Vercel bundle & NumPy importer
- **Status**: `done`
- **Depends on**: `T1`
- **Files**: `explorer/app.py`, `explorer/index.html`, `explorer/static/main.js`, `explorer/static/style.css`, `explorer/build_vercel.py`, `explorer/convert_numpy.py`, `explorer/run.sh`, `explorer/Dockerfile`, `explorer/vercel/index.html`, `explorer/vercel/static/main.js`, `explorer/vercel/static/style.css`, `explorer/vercel/assets/`, `tests/test_pipeline.py`
- **Done when**: Explorer FastAPI endpoints (`/health`, `/datasets`, `/records`, `/models`, `/dense-models`, `/infer`, `/sweep`, `/dense-infer`, `/external-benchmark`), two-part UI layout (top: traditional sliding-window Heartbeat CBM/CEM with 10 concepts; bottom: per-timestamp Dense Soft-Segmentation CBM/CEM & visualization figures), static Vercel exact intervention math, and `explorer/convert_numpy.py` pass verification (`AC-6`).
- **Run**: `.venv_new/bin/python -m unittest -v tests/test_pipeline.py -k explorer -k vercel -k numpy`

## T7: Sync documentation (`README.md`, `experiments/README.md`) & git hygiene
- **Status**: `pending`
- **Depends on**: `T2`, `T6`
- **Files**: `README.md`, `experiments/README.md`, `.gitignore`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: `README.md` and `experiments/README.md` match actual code, commands, endpoints, layout, and verified metrics (`AC-7`), and `git status` confirms no raw datasets, checkpoints (`*.pt`), or secrets (`explorer/.env`) are tracked.
- **Run**: `git status --short`

## T8: Add per-timestamp probability & mutual-exclusivity constraints to Dense CBM/CEM
- **Status**: `done`
- **Depends on**: `T1`
- **Files**: `src/dense_seg.py`, `tests/test_pipeline.py`
- **Done when**: `DenseSoftSegCBM`, `DenseSoftSegCEM`, `_apply_dense_intervention`, `DenseSoftSegLoss`, and `evaluate_dense` enforce and evaluate per-timestamp probability-simplex & mutual-exclusivity constraints (including exact single-channel/partial/ablation intervention projection, excess Gini + disjoint-wave regularization, and checkpoint compatibility) with all tests in `tests/test_pipeline.py` passing (`AC-8`).
- **Run**: `.venv_new/bin/python -m unittest -v tests/test_pipeline.py`

## T18: Build self-contained 15-slide HTML conference presentation for xAI (`docs/xai_presentation.html`)
- **Status**: `done`
- **Depends on**: `T17`
- **Files**: `docs/xai_presentation.html`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Self-contained 15-slide HTML deck (`docs/xai_presentation.html`) embeds all 8 `assets/*.png` figures via base64 data URIs, covers all 5 xAI research questions + 4-axis robustness + predictor ablations with verified repository numbers, includes keyboard/overview/notes/lightbox/Print-to-PDF support, passes structural HTML checks, and `README.md` is updated.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; h=Path('docs/xai_presentation.html').read_text(); assert h.count('<section class=\"slide')==15 and 'data:image/png;base64,' in h and 'src=\"assets/' not in h"`

## T19: Export 16:9 widescreen 15-page PDF presentation for xAI (`docs/xai_presentation.pdf`)
- **Status**: `done`
- **Depends on**: `T18`
- **Files**: `docs/xai_presentation.pdf`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Native 16:9 widescreen 15-page PDF (`docs/xai_presentation.pdf`) mirrors the xAI storyline + all 8 PNG figures cleanly without clipping or overlap (verified via preview PNGs & PDF page check), and `README.md` / `.agents/` are updated.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; b=Path('docs/xai_presentation.pdf').read_bytes(); import re; n=len(re.findall(rb'/Type\\s*/Page\\b(?!s)', b)); assert b.startswith(b'%PDF-') and n==15, n"`

## T9: Expose inter-beat Blank/Background concept (`TP (Blank / BG)`) in dense seg & Explorer
- **Status**: `done`
- **Depends on**: `T6`, `T8`
- **Files**: `src/dense_seg.py`, `explorer/app.py`, `explorer/index.html`, `explorer/static/main.js`, `explorer/vercel/index.html`, `explorer/vercel/static/main.js`, `tests/test_pipeline.py`
- **Done when**: `TP (Blank / BG)` is explicitly modeled, alias-resolved (`"BG"`/`"BACKGROUND"`/`"BLANK"` → `"TP"`/`"tp"`), audited in counterfactual shifts, and rendered with curve, shading, hover `Σ=1.00` readout, `#seg-show-bg` toggle, and labeled intervention pill in both live and static Vercel Explorer, with all tests passing (`AC-9`).
- **Run**: `.venv_new/bin/python -m unittest -v tests/test_pipeline.py`

## T18: Build self-contained 15-slide HTML conference presentation for xAI (`docs/xai_presentation.html`)
- **Status**: `done`
- **Depends on**: `T17`
- **Files**: `docs/xai_presentation.html`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Self-contained 15-slide HTML deck (`docs/xai_presentation.html`) embeds all 8 `assets/*.png` figures via base64 data URIs, covers all 5 xAI research questions + 4-axis robustness + predictor ablations with verified repository numbers, includes keyboard/overview/notes/lightbox/Print-to-PDF support, passes structural HTML checks, and `README.md` is updated.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; h=Path('docs/xai_presentation.html').read_text(); assert h.count('<section class=\"slide')==15 and 'data:image/png;base64,' in h and 'src=\"assets/' not in h"`

## T19: Export 16:9 widescreen 15-page PDF presentation for xAI (`docs/xai_presentation.pdf`)
- **Status**: `done`
- **Depends on**: `T18`
- **Files**: `docs/xai_presentation.pdf`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Native 16:9 widescreen 15-page PDF (`docs/xai_presentation.pdf`) mirrors the xAI storyline + all 8 PNG figures cleanly without clipping or overlap (verified via preview PNGs & PDF page check), and `README.md` / `.agents/` are updated.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; b=Path('docs/xai_presentation.pdf').read_bytes(); import re; n=len(re.findall(rb'/Type\\s*/Page\\b(?!s)', b)); assert b.startswith(b'%PDF-') and n==15, n"`

## T10: Surface 3-seed per-pathology variance (PTB-XL `summary.md` & Georgia OOD)
- **Status**: `done`
- **Depends on**: `T4`, `T5`
- **Files**: `experiments/collect_results.py`, `experiments/results/summary.md`, `experiments/eval_external_georgia.py`, `experiments/results/external_georgia_eval.json`, `README.md`
- **Done when**: `experiments/results/summary.md` and `README.md` include per-pathology (`NORM, MI, STTC, CD, HYP`) 3-seed (`42, 43, 44`) `mean ± std` tables on PTB-XL Fold 10, and `eval_external_georgia.py` evaluates all 3 seeds (`s42, s43, s44`) to report zero-shot OOD variance (`AC-10`).
- **Run**: `.venv_new/bin/python experiments/collect_results.py`

## T11: Implement & evaluate linear-only dense task predictor ablation
- **Status**: `done`
- **Depends on**: `T4`
- **Files**: `src/dense_seg.py`, `experiments/run_dense_paper_suite.sh`, `experiments/collect_results.py`, `tests/test_pipeline.py`, `experiments/results/summary.md`, `README.md`
- **Done when**: A linear-only dense task head (`--task-head linear` over pooled mask summary features) is implemented for dense CBM and multitask variants, unit-tested in `tests/test_pipeline.py`, trained/evaluated on PTB-XL Fold 10 against non-linear `DenseMaskTaskHead` / `DenseLatentTaskHead`, and recorded in `summary.md` (`AC-11`).
- **Run**: `.venv_new/bin/python -m unittest -v tests/test_pipeline.py -k dense`

## T12: Audit NeuroKit2 multi-method failure cases vs. dense encoder & `σ(t)` triage
- **Status**: `done`
- **Depends on**: `T1`, `T4`
- **Files**: `experiments/audit_nk2_failures.py`, `experiments/results/nk2_failure_audit.json`, `assets/nk2_failure_cases.png`, `.gitignore`
- **Done when**: `experiments/audit_nk2_failures.py` evaluates all 4 NeuroKit2 methods (`dwt`, `cwt`, `peak`, `prominence`) against our dense encoder (`dense_cbm_detached_s42`, `dense_cem_s42`) on PTB-XL Fold 10, identifies concrete failure-case `ecg_id`s (T-wave, P-wave/AFIB, QRS/BBB, crashes) where our encoder outperforms NeuroKit2, quantifies `σ(t)` enrichment on error/disagreement regions, and saves `nk2_failure_audit.json` + `assets/nk2_failure_cases.png` (`AC-12`).
- **Run**: `.venv_new/bin/python experiments/audit_nk2_failures.py --n-records 300 --out-json experiments/results/nk2_failure_audit.json --out-fig assets/nk2_failure_cases.png`

## T13: Document Heatmap vs. Segmentation storyline & predictor architecture in `README.md`
- **Status**: `done`
- **Depends on**: `T10`, `T12`
- **Files**: `README.md`, `experiments/README.md`, `.agents/spec.md`
- **Done when**: `README.md` and `experiments/README.md` establish Per-Timestamp Dense Segmentation as the primary storyline, contrast Sliding-Window Heatmap vs. Dense Segmentation (including mutual exclusivity), document linear vs. non-linear predictor heads across all families, include PTB-XL 3-seed per-pathology variance, and report the NeuroKit2 multi-method failure audit + `assets/nk2_failure_cases.png` (`AC-10`, `AC-12`, `AC-13`).
- **Run**: `git status --short`

## T14: Audit unclean / noisy PTB-XL quality tiers (`0_clean`..`3_severe_error`) vs. NeuroKit2
- **Status**: `done`
- **Depends on**: `T12`
- **Files**: `experiments/audit_ptbxl_noisy.py`, `experiments/results/ptbxl_noisy_audit.json`, `assets/ptbxl_noisy_comparison.png`, `.gitignore`, `README.md`, `experiments/README.md`
- **Done when**: `experiments/audit_ptbxl_noisy.py` evaluates all `2,198` PTB-XL Fold-10 records stratified across `0_clean`..`3_severe_error` and artifact subtypes (`static_noise`, `baseline_drift`, `burst_noise`, `pacemaker`, `electrodes_problem`, `seg_high_uncertainty`), comparing `DenseCBM (Detached)`, `DenseCEM`, and all 4 NeuroKit2 methods (`dwt`, `cwt`, `peak`, `prominence`) on F1, crash rate, degradation `Δ`, win/tie/loss counts, and `DenseCEM` `σ(t)` enrichment (`AC-14`).
- **Run**: `.venv_new/bin/python experiments/audit_ptbxl_noisy.py --out-json experiments/results/ptbxl_noisy_audit.json --out-fig assets/ptbxl_noisy_comparison.png`

## T15: Update & execute `cbm_inference.ipynb` to align with `v0.6` Segmentation-first suite
- **Status**: `done`
- **Depends on**: `T11`, `T13`, `T14`
- **Files**: `cbm_inference.ipynb`, `README.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: `cbm_inference.ipynb` executes cleanly end-to-end under `.venv_new` with saved outputs covering Dense Soft-Seg (with `TP (Blank / BG)`, mutual exclusivity, 3-seed per-pathology variance, linear-vs-nonlinear ablation), NeuroKit2 multi-method failure & noisy PTB-XL audits, Georgia 3-seed OOD showcase, challenging clinical ECGs, and secondary Window-Level CBM/CEM baseline, and `README.md` Section 3 is synchronized.
- **Run**: `.venv_new/bin/python -c "import json; nb=json.load(open('cbm_inference.ipynb')); assert all(c.get('execution_count') for c in nb['cells'] if c['cell_type']=='code')"`

## T16: Fix first-pass revision bugs (`#1`–`#10`) and run second-pass Codex audit
- **Status**: `done`
- **Depends on**: `T15`
- **Files**: `src/dense_seg.py`, `explorer/app.py`, `explorer/static/main.js`, `explorer/build_vercel.py`, `experiments/eval_external_georgia.py`, `experiments/plot_external_georgia.py`, `experiments/audit_nk2_failures.py`, `experiments/audit_ptbxl_noisy.py`, `experiments/results/nk2_failure_audit.json`, `experiments/results/ptbxl_noisy_audit.json`, `assets/nk2_failure_cases.png`, `assets/ptbxl_noisy_comparison.png`, `tests/test_pipeline.py`, `explorer/vercel/`, `cbm_inference.ipynb`, `README.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: All bugs `#1`–`#10` are fixed with unit tests, audits + Vercel bundle + `cbm_inference.ipynb` are regenerated cleanly, second-pass Codex review checks pass (RFC-8259 JSON, resource cleanup, cross-file consistency, full `tests/test_pipeline.py` green), and results are recorded in `evidence.md`.
- **Run**: `.venv_new/bin/python -m unittest -v tests/test_pipeline.py`

## T18: Build self-contained 15-slide HTML conference presentation for xAI (`docs/xai_presentation.html`)
- **Status**: `done`
- **Depends on**: `T17`
- **Files**: `docs/xai_presentation.html`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Self-contained 15-slide HTML deck (`docs/xai_presentation.html`) embeds all 8 `assets/*.png` figures via base64 data URIs, covers all 5 xAI research questions + 4-axis robustness + predictor ablations with verified repository numbers, includes keyboard/overview/notes/lightbox/Print-to-PDF support, passes structural HTML checks, and `README.md` is updated.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; h=Path('docs/xai_presentation.html').read_text(); assert h.count('<section class=\"slide')==15 and 'data:image/png;base64,' in h and 'src=\"assets/' not in h"`

## T17: Realign Explorer UI/API/Vercel to Segmentation-first & NeuroKit2 vs. CBM/CEM storyline
- **Status**: `done`
- **Depends on**: `T16`
- **Files**: `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`, `explorer/app.py`, `explorer/build_vercel.py`, `explorer/index.html`, `explorer/static/style.css`, `explorer/static/main.js`, `explorer/vercel/`, `tests/test_pipeline.py`, `README.md`
- **Done when**: Explorer Part I (Top) leads with Dense Soft-Segmentation (`100 Hz`), Pathology interventions, and dedicated `Why Learned 12-Lead CBM/CEM Beats NeuroKit2` comparison (`GET /nk2-audits`, live `#seg-show-nk2` DWT peak/failure overlay, failure showcases `#3582, #18916, #8263, #38`, and 8-figure gallery), Part II (Bottom) presents the Sliding-Window Heatmap (`500 Hz`) as the secondary comparison baseline, `explorer/vercel/` is rebuilt with parity OK, `README.md` Section 4 is synced, and `tests/test_pipeline.py` passes cleanly (`AC-6`, `AC-7`).
- **Run**: `.venv_new/bin/python -m unittest -v tests/test_pipeline.py`

## T18: Build self-contained 15-slide HTML conference presentation for xAI (`docs/xai_presentation.html`)
- **Status**: `done`
- **Depends on**: `T17`
- **Files**: `docs/xai_presentation.html`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Self-contained 15-slide HTML deck (`docs/xai_presentation.html`) embeds all 8 `assets/*.png` figures via base64 data URIs, covers all 5 xAI research questions + 4-axis robustness + predictor ablations with verified repository numbers, includes keyboard/overview/notes/lightbox/Print-to-PDF support, passes structural HTML checks, and `README.md` is updated.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; h=Path('docs/xai_presentation.html').read_text(); assert h.count('<section class=\"slide')==15 and 'data:image/png;base64,' in h and 'src=\"assets/' not in h"`

## T19: Export 16:9 widescreen 15-page PDF presentation for xAI (`docs/xai_presentation.pdf`)
- **Status**: `done`
- **Depends on**: `T18`
- **Files**: `docs/xai_presentation.pdf`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Native 16:9 widescreen 15-page PDF (`docs/xai_presentation.pdf`) mirrors the xAI storyline + all 8 PNG figures cleanly without clipping or overlap (verified via preview PNGs & PDF page check), and `README.md` / `.agents/` are updated.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; b=Path('docs/xai_presentation.pdf').read_bytes(); import re; n=len(re.findall(rb'/Type\\s*/Page\\b(?!s)', b)); assert b.startswith(b'%PDF-') and n==15, n"`

## T20: Streamline xAI HTML & PDF presentations to a 10-slide figure-first pitch deck
- **Status**: `done`
- **Depends on**: `T19`
- **Files**: `docs/xai_presentation.html`, `docs/xai_presentation.pdf`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Both `docs/xai_presentation.html` and `docs/xai_presentation.pdf` are refactored into a concise 10-slide figure-first pitch deck (no dense tables/paragraphs, large figures + headline highlights), visually verified across preview PNGs, and synced with `README.md` / `.agents/`.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; import re; h=Path('docs/xai_presentation.html').read_text(); b=Path('docs/xai_presentation.pdf').read_bytes(); npg=len(re.findall(rb'/Type\\s*/Page\\b(?!s)', b)); assert h.count('<section class=\"slide')==10 and h.count('data:image/png;base64,')==7 and npg==10, (h.count('<section class=\"slide'), h.count('data:image/png;base64,'), npg)"`

## T21: Add visual paper-style Introduction & Motivation slides to xAI pitch decks (12 slides/pages)
- **Status**: `done`
- **Depends on**: `T20`
- **Files**: `docs/xai_presentation.html`, `docs/xai_presentation.pdf`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Both `docs/xai_presentation.html` and `docs/xai_presentation.pdf` expand cleanly to 12 slides/pages by inserting two visual paper-style Introduction & Motivation slides after the Title slide (Slide 2 clinical ECG cycle diagram + Slide 3 post-hoc vs. ante-hoc motivation & Q1–Q3), visually verified via preview PNGs, and synced with `README.md` / `.agents/`.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; import re; h=Path('docs/xai_presentation.html').read_text(); b=Path('docs/xai_presentation.pdf').read_bytes(); npg=len(re.findall(rb'/Type\\s*/Page\\b(?!s)', b)); assert h.count('<section class=\"slide')==12 and h.count('data:image/png;base64,')==7 and b.startswith(b'%PDF-') and npg==12 and 'http' not in h, (h.count('<section class=\"slide'), npg)"`

## T22: Remodel full 12-slide xAI HTML & PDF pitch decks into a cohesive paper-intro-to-conclusion flow
- **Status**: `done`
- **Depends on**: `T21`
- **Files**: `docs/xai_presentation.html`, `docs/xai_presentation.pdf`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Slide 1 is redesigned as a spoiler-free visual Cover opening (`Raw ECG → Δ⁶ Simplex + σ(t) → Auditable Diagnosis`), Slides 2–4 form a unified, non-redundant paper Introduction (`Clinical Background`, `Motivation & Gap`, `RQ1–RQ4 Roadmap`), Slides 5–12 follow section-numbered Method → RQ1–RQ4 Results → HITL → Conclusion flow in both HTML and PDF, visually verified via preview PNGs, and synced with `README.md` / `.agents/`.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; import re; h=Path('docs/xai_presentation.html').read_text(); b=Path('docs/xai_presentation.pdf').read_bytes(); npg=len(re.findall(rb'/Type\\s*/Page\\b(?!s)', b)); assert h.count('<section class=\"slide')==12 and h.count('data:image/png;base64,')==7 and b.startswith(b'%PDF-') and npg==12 and 'http' not in h and 'slide-cover' in h and '01 · Introduction' in h, (h.count('<section class=\"slide'), npg)"`

## T23: Re-anchor xAI HTML & PDF pitch decks on the two-stage Heartbeat Completeness -> Dense Seg + Pathology story (13 slides/pages, all 8 PNGs)
- **Status**: `done`
- **Depends on**: `T22`
- **Files**: `docs/xai_presentation.html`, `docs/xai_presentation.pdf`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Both `docs/xai_presentation.html` and `docs/xai_presentation.pdf` accurately present the two-stage repository task progression — Stage 1 (`500 Hz` Window Heartbeat Completeness CBM/CEM with `window_cbm_vs_cem.png` + `window_interventions.png` & overlapping-wave structural ceiling) → Stage 2 (`100 Hz` Per-Timestamp `Δ⁶` Mutually Exclusive Wave Segmentation + `TP (Blank/BG)` + 5-Class Pathology downstream) across 13 slides/pages embedding all 8 repository PNGs cleanly, visually verified via preview PNGs, and synced with `README.md` / `.agents/`.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; import re; h=Path('docs/xai_presentation.html').read_text(); b=Path('docs/xai_presentation.pdf').read_bytes(); npg=len(re.findall(rb'/Type\\s*/Page\\b(?!s)', b)); assert h.count('<section class=\"slide')==13 and h.count('data:image/png;base64,')==8 and b.startswith(b'%PDF-') and npg==13 and 'http' not in h and 'Heartbeat Completeness' in h and 'slide-stage1-window' in h, (h.count('<section class=\"slide'), h.count('data:image/png;base64,'), npg)"`

## T24: Add visual CBM vs. CEM comparison slide (Slide 4) to xAI HTML & PDF pitch decks (14 slides/pages)
- **Status**: `done`
- **Depends on**: `T23`
- **Files**: `docs/xai_presentation.html`, `docs/xai_presentation.pdf`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Slide 4 (`slide-intro-cbm-cem`) visually contrasts Concept Bottleneck Models (scalar `p_k`, zero-leakage stop-grad) vs. Concept Embedding Models (`16-D` dual embeddings `c⁺_k, c⁻_k` mixed via `p_k (+RandInt)`) cleanly in both `docs/xai_presentation.html` (14 slides, 8 PNGs) and `docs/xai_presentation.pdf` (14 pages), verified via preview PNG inspection and synced with `README.md` / `.agents/`.
- **Run**: `.venv_new/bin/python -c "from pathlib import Path; import re; h=Path('docs/xai_presentation.html').read_text(); b=Path('docs/xai_presentation.pdf').read_bytes(); npg=len(re.findall(rb'/Type\\s*/Page\\b(?!s)', b)); assert h.count('<section class=\"slide')==14 and h.count('data:image/png;base64,')==8 and b.startswith(b'%PDF-') and npg==14 and 'http' not in h and 'slide-intro-cbm-cem' in h, (h.count('<section class=\"slide'), h.count('data:image/png;base64,'), npg)"`

## T25: Remodel Interactive Web Explorer & Vercel bundle to mirror the two-stage xAI presentation (Intro + CBM vs. CEM + Stage 1 → Stage 2)
- **Status**: `done`
- **Depends on**: `T24`
- **Files**: `explorer/index.html`, `explorer/static/style.css`, `explorer/static/main.js`, `explorer/vercel/`, `tests/test_pipeline.py`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Explorer UI mirrors the two-stage xAI presentation (`Hero SVG`, `Act 00` 3-tab Visual Intro including `Clinical ECG Cycle`, `CBM vs. CEM`, and `Gap & RQ1–RQ4`, `Stage 1` Window Heartbeat Completeness Acts 01–02 → `Stage 2` 10 ms Dense Wave Simplex + 5-Class Pathology & NeuroKit2 Advantage Acts 03–08, and 3-column Deployment Matrix), `explorer/vercel/` is rebuilt with parity & SHA-256 static/assets sync, `tests/test_pipeline.py` passes (`19/19`), and `README.md` / `.agents/` are synced.
- **Run**: `.venv_new/bin/python -m unittest -v tests/test_pipeline.py`

## Not allowed

- **No writing to external read-only data or sibling repos**: Never modify `/nfs/data8/schlegel/git/ecg-cbm/data`, `data/georgia_ecg`, or sibling repos (`ecg-cbm`, `ecg-data-repo`).
- **No test-set leakage**: Never train, tune hyperparameters, or fit normalizers/thresholds on PTB-XL Test Fold 10 (`test_fold: 10`) or Georgia 12-Lead ECG.
- **No breaking CUDA/PyTorch pin**: Do not upgrade `torch` off `2.5.1+cu121` in `requirements.txt` or `.venv_new` without explicit user approval (host driver 535 does not support `cu130`).
- **No committing large artifacts or secrets**: Never commit `data/*` (except `.gitkeep`), `models/*` (except `.gitkeep`), `checkpoints/`, `*.pt`, `*.pkl`, `*.npz`, or `explorer/.env`.
- **No fabricated metrics or premature checkboxes**: Never check off `- [x]` in `.agents/evidence.md` or report metrics without directly observing the verification command pass after the final edit.
- **No root-level agent files**: Keep all spec-coding artifacts (`spec.md`, `tasks.md`, `evidence.md`, `AGENTS.md`) inside `.agents/` unless the user explicitly asks otherwise.
