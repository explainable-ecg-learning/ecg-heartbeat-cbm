# Evidence: ECG Heartbeat CBM, CEM & Per-Timestamp Soft-Segmentation

- **Spec**: [`spec.md`](spec.md) (`v0.6`)
- **Tasks**: [`tasks.md`](tasks.md)
- **Status**: In progress
- **Updated**: `2026-12-13`

---

## Before merge

### Unit & Integration Suite (`AC-1`)
- [x] `.venv_new/bin/python -m unittest -v tests/test_pipeline.py` passes with exit code `0` (all model families, MC-Dropout, OIS/faithfulness, unsupervised masking, dense baselines/leakage probe, Georgia preprocessing, Explorer, Vercel math, NumPy converter)

### Experiment Orchestration & Summary Consistency (`AC-2`)
- [x] `bash experiments/run_all.sh --dry-run` exits `0`
- [x] `.venv_new/bin/python experiments/collect_results.py` runs cleanly and `experiments/results/summary.{json,md}` stays consistent with checkpoints in `models/`

### Window & Record-Level Pathology Benchmarks (`AC-3`)
- [ ] Window Fold-10 evaluation verified: `cbm_softseg_masked` OIS `≤ 0.095` & test Acc `≥ 0.945`, `cem_softseg` cross-delineator Acc `≥ 0.95` & Flip Rate `≥ 0.95`
- [ ] Record-level pathology Fold-10 verified: `pathology_cem` Macro-AUROC `≥ 0.91`

### Dense Per-Timestamp Soft-Seg & Leakage Audit (`AC-4`)
- [ ] 3-seed (`42, 43, 44`) Fold-10 summary verified: `dense_cbm_detached` Hard Macro-Dice `≥ 0.945` and Excess Leakage `Δ ≤ 0.005`
- [ ] `dense_cem` Seg Err-Det AUROC `≥ 0.88` and Boundary/Interior `σ` ratio `≥ 2.1×`; `dense_multitask` / `dense_blackbox` Pathology AUROC `≥ 0.91`

### Zero-Shot External Validation — Georgia 12-Lead (`AC-5`)
- [x] Georgia `0_clean` (`8,770` records) evaluation verified in `experiments/results/external_georgia_eval.json`: NK2 `QRS` F1 `≥ 0.96`, `P` F1 `≥ 0.94`, canonical cycle `≥ 98.5%`, `LBBB` QRS AUROC `≥ 0.96`, `IAVB` PR AUROC `≥ 0.87`, 4-class Pathology AUROC `≥ 0.81`

### Interactive Explorer, Vercel Export & NumPy Importer (`AC-6`)
- [x] Explorer FastAPI endpoints (`/health`, `/datasets`, `/records`, `/models`, `/dense-models`, `/infer`, `/sweep`, `/dense-infer`, `/external-benchmark`), `/assets` mounting, and two-part layout (top: traditional sliding-window Heartbeat CBM/CEM with 10-concept slider; bottom: per-timestamp Dense Soft-Segmentation CBM/CEM & interactive visualization figures gallery + lightbox) verified
- [x] Vercel static linear-head intervention math parity, `./assets/` rewriting, and `explorer/convert_numpy.py` ingestion verified

### Documentation & Repository Hygiene (`AC-7`)
- [x] `README.md` and `experiments/README.md` reviewed and synchronized with current codebase, commands, and metrics
- [x] `git status --short` confirms no tracked raw data, checkpoints (`*.pt`), caches (`*.pkl`/`*.npz`), or `explorer/.env`

### Per-Timestamp Concept Simplex & Mutual-Exclusivity Constraints (`AC-8`)
- [x] Per-timestamp simplex invariant, exact mutually-exclusive intervention projection (`force`/`ablate`/partial), differentiable excess-Gini + disjoint-wave loss (`seg_mutex`), and checkpoint compatibility verified in `tests/test_pipeline.py`

### Inter-Beat Blank / Background Concept (`AC-9`)
- [x] `TP (Blank / BG)` explicit metadata, alias resolution (`"BG"`/`"BACKGROUND"`/`"BLANK"` → `"TP"`/`"tp"`), counterfactual audit, Explorer curve/shading/toggle (`#seg-show-bg`)/labeled pill, and Vercel sync verified in `tests/test_pipeline.py`

### Per-Pathology Evaluation Variance (`AC-10`)
- [x] PTB-XL Fold-10 3-seed (`42, 43, 44`) per-pathology (`NORM, MI, STTC, CD, HYP`) `mean ± std` surfaced in `experiments/results/summary.md` and `README.md`
- [x] Zero-shot Georgia 12-Lead 3-seed (`s42, s43, s44`) evaluation variance recorded in `experiments/results/external_georgia_eval.json`

### Predictor Documentation & Linear Dense Ablation (`AC-11`)
- [x] Linear vs. non-linear predictor architectures documented across all model families, and linear-only dense ablation (`--task-head linear`) implemented, tested, and evaluated on PTB-XL Fold 10

### NeuroKit2 Multi-Method Failure Audit & Uncertainty Triage (`AC-12`)
- [x] `experiments/audit_nk2_failures.py` benchmarks all 4 NeuroKit2 methods (`dwt`, `cwt`, `peak`, `prominence`) vs. dense encoder on PTB-XL Fold 10, identifies concrete failure samples + `σ(t)` enrichment, and saves `experiments/results/nk2_failure_audit.json` & `assets/nk2_failure_cases.png`

### Heatmap vs. Segmentation Comparison & Storyline (`AC-13`)
- [x] `spec.md` and `README.md` explicitly contrast Sliding-Window Heatmap vs. Per-Timestamp Segmentation (including mutual exclusivity) and establish Per-Timestamp Dense Segmentation as the primary storyline

### Unclean / Noisy PTB-XL Quality-Tier Audit (`AC-14`)
- [x] `experiments/audit_ptbxl_noisy.py` evaluates all `2,198` Fold-10 records across `0_clean`..`3_severe_error` and artifact subtypes (`DenseCBM`/`DenseCEM` vs. NeuroKit2 `dwt`/`cwt`/`peak`/`prominence`), saving `experiments/results/ptbxl_noisy_audit.json` & `assets/ptbxl_noisy_comparison.png`

---

## Recorded runs

| Date | Task | Command | Result / Key Metrics | Artifacts | Status |
|---|---|---|---|---|---|
| `2026-12-11` | `Spec Init` | Spec packet creation (`.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`, `.agents/AGENTS.md`) | Initialized full-project baseline spec packet inside `.agents/` | [`spec.md`](spec.md), [`tasks.md`](tasks.md), [`evidence.md`](evidence.md), [`AGENTS.md`](AGENTS.md) | `done` |
| `2026-12-11` | `Spec v0.2` | Updated Explorer UI specification (top sliding-window Heartbeat CBM/CEM + bottom Dense Segmentation CBM/CEM & visualization figures) | Bumped `spec.md` to `v0.2` and synced `tasks.md`, `evidence.md`, and `README.md` | [`spec.md`](spec.md), [`tasks.md`](tasks.md), [`evidence.md`](evidence.md), [`../README.md`](../README.md) | `done` |
| `2026-12-11` | `T1`, `T6` | `.venv_new/bin/python -m unittest -v tests/test_pipeline.py` | `Ran 15 tests in 28.563s — OK` (including two-part Explorer slider/figures, `/assets` route, Vercel sync, exact linear-head math, Georgia OOD & NumPy converter) | [`../explorer/index.html`](../explorer/index.html), [`../explorer/static/main.js`](../explorer/static/main.js), [`../explorer/app.py`](../explorer/app.py), [`../tests/test_pipeline.py`](../tests/test_pipeline.py) | `done` |
| `2026-12-11` | `Spec v0.3` | Updated `.agents/AGENTS.md` (mandatory post-prompt spec-coding sync) and `.agents/spec.md` (`v0.3`, per-timestamp probability & mutual-exclusivity constraints `AC-8` / `T8`) | Spec packet synced prior to `src/dense_seg.py` edits | [`AGENTS.md`](AGENTS.md), [`spec.md`](spec.md), [`tasks.md`](tasks.md), [`evidence.md`](evidence.md) | `done` |
| `2026-12-11` | `T1`, `T6`, `T8` | `.venv_new/bin/python -m unittest -v tests/test_pipeline.py` | `Ran 16 tests in 28.555s — OK` (verified simplex invariant, temperature sharpening, exact single-channel force/partial/ablation mutual-exclusivity projection, `TP` fallback, differentiable excess-Gini & disjoint-wave `seg_mutex` loss, checkpoint compatibility, and two-part Explorer slider + figures) | [`../src/dense_seg.py`](../src/dense_seg.py), [`../tests/test_pipeline.py`](../tests/test_pipeline.py), [`../README.md`](../README.md) | `done` |
| `2026-12-11` | `Spec v0.4`, `T9` | `.venv_new/bin/python -m unittest -v tests/test_pipeline.py` | `Ran 17 tests in 29.608s — OK` (verified `TP (Blank / BG)` inter-beat background concept metadata, `"BG"`/`"blank"`/`"background"` alias resolution in `dense_seg.py` & `/dense-infer`, Explorer `#seg-show-bg` curve/shading/hover `Σ=1.00`/labeled pill, and static Vercel sync) | [`spec.md`](spec.md), [`../src/dense_seg.py`](../src/dense_seg.py), [`../explorer/app.py`](../explorer/app.py), [`../explorer/index.html`](../explorer/index.html), [`../explorer/static/main.js`](../explorer/static/main.js), [`../tests/test_pipeline.py`](../tests/test_pipeline.py) | `done` |
| `2026-12-11` | `T2` | `bash experiments/run_all.sh --dry-run` | Exit `0`; verified all experiment suites (`neurokit`, `window_softseg`, `dense`, `pathology`) on 2× idle RTX A6000 GPUs | [`../experiments/run_all.sh`](../experiments/run_all.sh) | `done` |
| `2026-12-11` | `T2`–`T5` | Full dual-GPU background re-run (`run_all.sh` + `run_dense_paper_suite.sh` + `collect_results.py` + `eval_external_georgia.py` + `plot_*` + `explorer/build_vercel.py`) | Stopped by server restart at `cbm_v2` epoch 35/100 (`2026-12-11 07:05:12`, best `ValLoss=0.1615` at ep 34); downstream suites not yet run | [`../experiments/results/full_rerun.log`](../experiments/results/full_rerun.log) | `blocked` |
| `2026-12-13` | `Status Check` | Inspected `nvidia-smi`, `pgrep`, `full_rerun.log`, and artifact timestamps | Both RTX A6000 GPUs idle (`0%`, `1 MiB`); no active experiment processes; ready to restart full or dense-only suite | [`../experiments/results/full_rerun.log`](../experiments/results/full_rerun.log) | `done` |
| `2026-12-13` | `Spec v0.5`, `T10` | `.venv_new/bin/python experiments/collect_results.py` | Updated `spec.md` (`v0.5`), fixed `T5`/`T6` commands in `tasks.md`, and added Section `3a-ii` per-pathology 3-seed `mean ± std` table (`NORM/MI/STTC/CD/HYP`) to `summary.md` | [`spec.md`](spec.md), [`tasks.md`](tasks.md), [`../experiments/collect_results.py`](../experiments/collect_results.py), [`../experiments/results/summary.md`](../experiments/results/summary.md) | `done` |
| `2026-12-13` | `T12` | `.venv_new/bin/python experiments/audit_nk2_failures.py --n-records 300 --out-json experiments/results/nk2_failure_audit.json --out-fig assets/nk2_failure_cases.png` | 300 Fold-10 records (`AF=86, BBB=107, STT=154, NORM=76`): `DenseCBM (Detached)` QRS/P/T F1@150=`0.996/0.972/0.975` (`0.0%` fail) vs. NK2 `dwt` `0.958/0.926/0.819`, `cwt` `0.958/0.774/0.772`, `peak` `0.958/0.916/0.869`, `prominence` `0.956/0.921/0.851`; found 13 T-wave (`#3582` crash/0.174 vs 1.000, `#18916`), 3 P-wave (`#18121`, `#16239`), 5 QRS/BBB (`#18121` 0.000 vs 1.000) failures; `DenseCEM` `σ(t)` Err-Det AUROC=`0.8566` (`1.87×` Err/OK, `1.29×` NK2-disagree/agree) | [`../experiments/audit_nk2_failures.py`](../experiments/audit_nk2_failures.py), [`../experiments/results/nk2_failure_audit.json`](../experiments/results/nk2_failure_audit.json), [`../assets/nk2_failure_cases.png`](../assets/nk2_failure_cases.png) | `done` |
| `2026-12-13` | `T6`, `T13` | `.venv_new/bin/python -m unittest -v tests/test_pipeline.py -k explorer -k vercel -k numpy && bash experiments/run_all.sh --dry-run && .venv_new/bin/python experiments/collect_results.py && git status --short` | `Ran 5 tests in 22.234s — OK`; `run_all.sh --dry-run` exit `0`; `README.md` & `experiments/README.md` synced (Segmentation-first storyline, Heatmap vs. Segmentation, Linear vs. Non-Linear predictors, 3-seed per-pathology variance, NK2 audit); clean git hygiene verified | [`../README.md`](../README.md), [`../experiments/README.md`](../experiments/README.md), [`evidence.md`](evidence.md) | `done` |
| `2026-12-13` | `Spec v0.6`, `T11` | Dual-GPU training (`--task-head linear`, 25 ep, seed 42): `dense_cbm_detached_linear`, `dense_cbm_joint_linear`, `dense_cem_linear`, `dense_multitask_linear` | Exit `0` (15m42s / 16m01s); PTB-XL Fold-10 Path AUROC / Dice: `DenseCBM Detached` `0.7094 / 0.9484` (`Leak=-0.0035`), `DenseCBM Joint` `0.8103 / 0.9117`, `DenseCEM` `0.9072 / 0.9329`, `DenseMultiTask` `0.9110 / 0.9379` | [`../src/dense_seg.py`](../src/dense_seg.py), [`../experiments/collect_results.py`](../experiments/collect_results.py), [`../experiments/results/summary.md`](../experiments/results/summary.md) | `done` |
| `2026-12-13` | `T5`, `T10` | `CUDA_VISIBLE_DEVICES=0 .venv_new/bin/python experiments/eval_external_georgia.py --seeds 42,43,44` | Exit `0` (229.5s); 8,770 Georgia `0_clean` records across 3 seeds: `DenseCEM` Path4 `0.8286 ± 0.0099` (`Canon 99.39 ± 0.05%`, `LBBB 0.979 ± 0.012`, `IAVB 0.893 ± 0.024`), `DenseCBM Detached` `0.8146 ± 0.0014` (`LBBB 0.986 ± 0.001`), `DenseCBM Joint` `0.8261 ± 0.0040`, `DenseMultiTask` `0.8304 ± 0.0040`, `DenseBlackBox` `0.8263 ± 0.0007`; NK2 `QRS/P/T` `0.969/0.948/0.805` | [`../experiments/eval_external_georgia.py`](../experiments/eval_external_georgia.py), [`../experiments/results/external_georgia_eval.json`](../experiments/results/external_georgia_eval.json) | `done` |
| `2026-12-13` | `T14` | `CUDA_VISIBLE_DEVICES=1 .venv_new/bin/python experiments/audit_ptbxl_noisy.py --out-json experiments/results/ptbxl_noisy_audit.json --out-fig assets/ptbxl_noisy_comparison.png` | Exit `0` (52s, all `2,198` Fold-10 records): `0_clean` (`n=1,296`) CBM `0.990` vs NK2 DWT `0.924`; `3_severe_error` (`n=95`) CBM `0.968` (`Δ=-0.022`) vs DWT `0.861` (`2.1%` fail, `78/17/0` W/T/L, `71/24/0` vs Best-of-4 NK2); `err_art_pacemaker` (`n=29`) CBM `0.940` vs DWT `0.744` (`6.9%` fail); overall `1,705/493/0` vs DWT & `1,497/695/6` vs Best NK2; `DenseCEM σ(t)` `err_seg_high_uncertainty` AUROC=`0.980` | [`../experiments/audit_ptbxl_noisy.py`](../experiments/audit_ptbxl_noisy.py), [`../experiments/results/ptbxl_noisy_audit.json`](../experiments/results/ptbxl_noisy_audit.json), [`../assets/ptbxl_noisy_comparison.png`](../assets/ptbxl_noisy_comparison.png) | `done` |
| `2026-12-13` | `T1`, `T5`, `T11` | `.venv_new/bin/python -m unittest -v tests/test_pipeline.py && .venv_new/bin/python experiments/eval_external_georgia.py --help && .venv_new/bin/python experiments/plot_external_georgia.py && bash experiments/run_all.sh --dry-run && .venv_new/bin/python experiments/collect_results.py && git status --short` | `Ran 18 tests in 30.251s — OK`; `eval_external_georgia.py --help` exit `0`; `plot_external_georgia.py` regenerated showcase figure; `run_all.sh --dry-run` & `collect_results.py` exit `0`; clean git hygiene verified | [`../tests/test_pipeline.py`](../tests/test_pipeline.py), [`../assets/external_georgia_segmentation.png`](../assets/external_georgia_segmentation.png), [`../README.md`](../README.md), [`../experiments/README.md`](../experiments/README.md), [`tasks.md`](tasks.md), [`evidence.md`](evidence.md) | `done` |
| `2026-12-13` | `T15` | `CUDA_VISIBLE_DEVICES=0 .venv_new/bin/python .../build_and_exec_nb.py` + `tests/test_pipeline.py -k dense_linear -k background` | Rebuilt & executed all 7 code cells (`14` total cells, `2.96 MB`, 5 inline PNGs) in `cbm_inference.ipynb` covering `DenseSoftSegCEM`/`DenseSoftSegCBM (Detached)` + `TP (Blank/BG)` simplex (`2.38e-7` err, `Force TP` max non-TP `0.0`), 3-seed per-pathology & linear-head ablations, NK2 failure + noisy PTB-XL audits (`#3582`, `#18916`, `#8263`), Georgia 3-seed OOD, and secondary Window baselines; synced `README.md`; `Ran 2 tests in 1.210s — OK` | [`../cbm_inference.ipynb`](../cbm_inference.ipynb), [`../README.md`](../README.md), [`tasks.md`](tasks.md), [`evidence.md`](evidence.md) | `done` |
| `2026-12-13` | `T16` | First-pass bug fixes (`#1`–`#10`) + second-pass Codex audit + `.venv_new/bin/python -m unittest -v tests/test_pipeline.py` + strict JSON / Vercel / notebook / CLI checks (`task-481`) | Fixed `#1`–`#10` (incl. `DenseSoftSegLoss` `concept_temperature`, 2D mask + intervened aleatoric variance in `predict_with_uncertainty`, multi-concept `force`, `eval_external_georgia.py` seed resolution & strict JSON, `audit_nk2_failures.py` raw pair alignment + crash penalties + wave markers + Lead-II GT & `dwt_multilead` controls, `audit_ptbxl_noisy.py` crash penalties & distinct non-PACE panels, rebuilt `explorer/vercel/` `13.71 MB` Parity OK, re-executed `cbm_inference.ipynb` `2.93 MB` with `dense_cbm_lin_model`); second-pass Codex audit cleaned dead `DENSE_RUNS`, unused imports, 4-vs-5 tuple return annotation, and `0.981` AUROC rounding. Final verification: `Ran 19 tests in 30.395s — OK`, `36/36` strict RFC-8259 JSON OK, `7/7` `py_compile` OK, `7/7` notebook code cells executed, `eval_external_georgia.py --help`, `plot_external_georgia.py`, `run_all.sh --dry-run`, and `collect_results.py` exit `0` with clean `git status` | [`../src/dense_seg.py`](../src/dense_seg.py), [`../explorer/app.py`](../explorer/app.py), [`../experiments/eval_external_georgia.py`](../experiments/eval_external_georgia.py), [`../experiments/audit_nk2_failures.py`](../experiments/audit_nk2_failures.py), [`../experiments/audit_ptbxl_noisy.py`](../experiments/audit_ptbxl_noisy.py), [`../experiments/results/nk2_failure_audit.json`](../experiments/results/nk2_failure_audit.json), [`../experiments/results/ptbxl_noisy_audit.json`](../experiments/results/ptbxl_noisy_audit.json), [`../assets/nk2_failure_cases.png`](../assets/nk2_failure_cases.png), [`../assets/ptbxl_noisy_comparison.png`](../assets/ptbxl_noisy_comparison.png), [`../explorer/vercel/`](../explorer/vercel), [`../cbm_inference.ipynb`](../cbm_inference.ipynb), [`../tests/test_pipeline.py`](../tests/test_pipeline.py), [`../README.md`](../README.md), [`tasks.md`](tasks.md), [`evidence.md`](evidence.md) | `done` |
| `2026-12-13` | `T16` (final Codex fixes) | Deep Codex bug fixes + audit/notebook/plot regeneration + `.venv_new/bin/python -m unittest -v tests/test_pipeline.py` + sync/RFC-8259/CLI verification (`task-584`) | Fixed remaining 5 Codex bugs (`DenseMultiTask.predict_with_uncertainty` `n_mc_aleatoric <= 0` guard via `_aleatoric_probs_var_with_intervention`, Explorer precalc/static `main.js` multi-concept `force`/`ablate` & `std_line` recomputation, `plot_external_georgia.py` `_resolve_family_key`, `audit_nk2_failures.py` rate-bounded `_score_nk2_multilead_candidate`, `audit_ptbxl_noisy.py` Panel B `ylim(0.50, 1.01)`). Regenerated `nk2_failure_audit.json` (`dwt_multilead` `QRS/P/T = 0.963/0.930/0.840`, `T_MAE=45.0 ms`; `DenseCEM` `σ(t)` `AUROC=0.8558`), `ptbxl_noisy_audit.json`, PNGs, `cbm_inference.ipynb` (`7/7` executed, `2.96 MB`), and `README.md`. Final verification: `Ran 19 tests in 29.098s — OK`, `36` strict RFC-8259 JSON OK, `static/` & `assets/` SHA-256 synced with `explorer/vercel/`, `8/8` `py_compile` OK, `plot_external_georgia.py`, `collect_results.py`, `run_all.sh --dry-run`, `eval_external_georgia.py --help` exit `0` | [`../src/dense_seg.py`](../src/dense_seg.py), [`../explorer/app.py`](../explorer/app.py), [`../explorer/static/main.js`](../explorer/static/main.js), [`../experiments/plot_external_georgia.py`](../experiments/plot_external_georgia.py), [`../experiments/audit_nk2_failures.py`](../experiments/audit_nk2_failures.py), [`../experiments/audit_ptbxl_noisy.py`](../experiments/audit_ptbxl_noisy.py), [`../tests/test_pipeline.py`](../tests/test_pipeline.py), [`../cbm_inference.ipynb`](../cbm_inference.ipynb), [`../README.md`](../README.md), [`tasks.md`](tasks.md), [`evidence.md`](evidence.md) | `done` |

---

## Rollout & Reproducibility

### Setup & Configuration
- Activate environment: `source .venv_new/bin/activate` (or invoke `.venv_new/bin/python` directly).
- Primary configuration: [`../config.yaml`](../config.yaml) (`data.data_dir: "/nfs/data8/schlegel/git/ecg-cbm/data"`, `external_datasets.georgia_ecg.root: "data/georgia_ecg"`).
- Run unit tests: `.venv_new/bin/python -m unittest -v tests/test_pipeline.py`.
- Preview experiment suites: `bash experiments/run_all.sh --dry-run`.
- Launch Explorer locally: `./explorer/run.sh 8040 127.0.0.1` (or `cd explorer && docker compose up --build`).
- Rebuild static Vercel bundle: `CUDA_VISIBLE_DEVICES=0 .venv_new/bin/python explorer/build_vercel.py`.

### Reset / Rollback
- Generated dataset caches in `data/` (`.pkl` / `.npz`) can be safely removed; `src/data.py` regenerates config-fingerprinted caches automatically from the read-only source datasets.
- Trained run directories under `models/<run>` and `checkpoints/` are git-ignored and can be re-run individually via `experiments/run_train.sh` or `experiments/run_all.sh --only <suite>`.
- Re-aggregate tracked summaries from existing checkpoints with `.venv_new/bin/python experiments/collect_results.py`.
