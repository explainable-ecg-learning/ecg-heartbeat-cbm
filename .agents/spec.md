# Spec: ECG Heartbeat CBM, CEM & Per-Timestamp Soft-Segmentation (`ecg-heartbeat-cbm`)

- **Owner**: `schlegel`
- **Status**: Active
- **Version**: `v0.15`
- **Updated**: `2026-12-16`

---

## Context

- **Workspace**: `/nfs/data8/schlegel/git/ecg-heartbeat-cbm` — Python 3 + PyTorch 2.5.1 (`cu121`) ML research codebase and interactive FastAPI + D3 v7 web explorer, unified by [`../config.yaml`](../config.yaml) and documented in [`../README.md`](../README.md).
- **Dependencies & Environment**:
  - Primary Python environment: `.venv_new` (`requirements.txt`: `torch==2.5.1+cu121`, `numpy`, `scipy`, `pandas`, `wfdb`, `neurokit2`, `scikit-learn`, `matplotlib`, `PyYAML`, `tqdm`, `pyarrow`, `fastapi`, `uvicorn`, `pydantic`, `pytest`).
  - GPU compute: CUDA 12.1-compatible NVIDIA GPUs (driver ≥525; pinned to `torch==2.5.1+cu121` because `cu130` requires driver ≥550); dual-GPU parallel execution supported via `experiments/run_all.sh --gpu0/--gpu1`.
  - Explorer runtime: local Uvicorn (`explorer/run.sh`, default `127.0.0.1:8040`), Docker / Docker Compose (CPU & NVIDIA GPU), and zero-cold-start static Vercel deployment (`explorer/vercel/`).
- **Read-only / External Boundaries**:
  - `/nfs/data8/schlegel/git/ecg-cbm/data` (`ptb-xl/`, `concepts.parquet`, `ptbxl_segmentations_8bit.zip` from Zenodo 7610236 / `KIT-IBT/ECGdeli`) — **strictly read-only**.
  - `data/georgia_ecg` (Georgia 12-Lead ECG cohort & `quality/error_labels.csv`, sourced from `explainable-ecg-learning/ecg-data-repo`) — **strictly read-only**.
  - Sibling repositories (`ecg-cbm`, `ecg-data-repo`) — **out of write scope**.
  - Raw datasets (`data/*`), checkpoints (`models/*`, `checkpoints/`), pickles/weights/archives (`*.pt`, `*.pkl`, `*.npz`), and `explorer/.env` are git-ignored; only tracked summaries (`experiments/results/summary.{json,md}`, `experiments/results/external_georgia_eval.json`) and curated assets/Vercel files are committed.

---

## Goal

Provide a reproducible, interpretable 12-lead ECG modeling, evaluation, and interactive exploration platform on PTB-XL (with zero-shot external validation on Georgia 12-Lead ECG), centered on **Per-Timestamp Dense 1D U-Net Soft-Segmentation (`100 Hz`, `wave6` simplex with `TP (Blank / BG)`)** as the primary modeling paradigm and paper storyline, alongside **Window-Level Heartbeat Completeness / Sliding-Window Heatmap** as a secondary comparison baseline, covering five integrated capabilities:

1. **Per-Timestamp Dense 1D U-Net Soft-Segmentation + 5-Class Pathology — Primary Paradigm (`src/dense_seg.py`)**:
   - 10.0 s @ 100 Hz (`(B, 12, 1000)`, 10 ms resolution) `TemporalUNet1D` supporting `DenseSoftSegCBM` (joint and stop-grad detached), `DenseSoftSegCEM` (per-timestamp 16-D concept embeddings + temporal RandInt), `DenseMultiTask`, and matched `DenseBlackBox`.
   - Predicts per-timestamp `wave6` (`[P, PQ, QRS, ST, T, TP]` mutually-exclusive probability simplex, with `TP` covering inter-beat blank/background regions) or `fiducial24` (24 onset/peak/offset classes) soft masks + heteroscedastic boundary uncertainty `log σ²_{k,t}`, feeding 5 PTB-XL diagnostic superclasses (`NORM, MI, STTC, CD, HYP`).
2. **Window-Level Heartbeat Completeness / Sliding-Window Heatmap — Secondary Comparison Baseline (`src/models.py`, `src/train.py`, `src/soft_seg.py`)**:
   - 1.0 s @ 500 Hz (`(B, 12, 500)`) 1D ResNet `TemporalEncoder` → `CBMWithUncertainty`, `CEMWithUncertainty` (16-D positive/negative concept embeddings + RandInt), and `BlackBoxWithUncertainty`.
   - 10 morphological concepts `[P, Q, R, S, T, U, PR, QRS, ST, QT]` supervised via NeuroKit2 or Zenodo 7610236 soft segmentations (`U`-wave confidence-masked and blockable via `mask_unsupervised_concepts=true` to eliminate residual leakage).
3. **Record-Level Clinical Pathology Bottleneck (`src/pathology.py`)**:
   - 10.0 s @ 100 Hz (`(B, 12, 1000)`) `AttentionTemporalEncoder` predicting 20 continuous clinical concepts (`concepts.parquet`, outlier-normalized) → 5 PTB-XL superclasses across Black-Box, CBM (joint & detached), and CEM.
4. **Uncertainty Decomposition, Faithfulness, Leakage Probing & Zero-Shot OOD Evaluation (`src/evaluate.py`, `src/external_data.py`, `experiments/`)**:
   - Aleatoric (heteroscedastic concept variance) + epistemic (BatchNorm-safe MC-Dropout) uncertainty decomposition, ECE/Brier calibration, error-detection AUROC, boundary/interior `σ` contrast.
   - Causal test-time concept & wave-mask interventions (uncertainty-guided vs. random, GT-mask interventions, `ST` ablation), Counterfactual Flip Rate, Oracle Impurity Score (OIS), excess temporal leakage probing (`Δ`), and record-level bootstrap 95% CIs (`src/utils.py`).
   - Zero-shot external validation on `8,770` audited `0_clean` Georgia 12-Lead ECGs (500 Hz → 100 Hz polyphase resampling, canonical lead alignment, SNOMED-CT → PTB-XL superclass mapping, NeuroKit2 peak agreement, and clinical `PR / QRS / QT / HR` interval recovery).
5. **Interactive Editorial Web Explorer, Static Vercel Export & Custom NumPy Importer (`explorer/`, `cbm_inference.ipynb`)**:
   - FastAPI backend (`explorer/app.py`) and D3 v7 frontend (`explorer/index.html`, `explorer/static/`) supporting PTB-XL (`Fold 10` / `Fold 9`), Georgia 12-Lead (OOD), and custom user NumPy cohorts (`explorer/convert_numpy.py`), structured top-to-bottom around the **Segmentation-first storyline**:
     - **Part I (Top — Primary Storyline: Per-Timestamp Dense Soft-Segmentation CBM/CEM & Why Learned 12-Lead Beats NeuroKit2)**:
       - Act 01 (`100 Hz` `wave6` per-timestamp segmentation canvas comparing `DenseCEM` vs. `DenseCBM` vs. `Zenodo GT`, live NeuroKit2 DWT peak/failure overlay `#seg-show-nk2`, `Blank/BG (TP)` toggle, boundary uncertainty `σ(t)`, and live `PR / QRS / QT / HR` badges);
       - Act 02 (3-way pathology comparison & causal wave-mask interventions `Auto → Ablate 0 → Force 1 / Apply GT Masks`);
       - Act 03 (Why Learned 12-Lead CBM/CEM Beats NeuroKit2: 300-record multi-method failure audit + Lead-II GT/multi-lead controls + 2,198-record noisy quality-tier robustness + clickable failure cases `#3582, #18916, #8263, #38` via `GET /nk2-audits`);
       - Acts 04–06 (Zero-shot Georgia OOD showcase, 8-figure gallery covering segmentation, NK2 audits, noisy tiers & window studies, and full PTB-XL/Georgia benchmarks including 3-seed per-pathology variance & linear-vs-nonlinear predictor ablation).
     - **Part II (Bottom — Secondary Comparison Baseline: Sliding-Window Heatmap & 10-Concept Slider)**: 500 Hz 12-lead ECG with draggable 1.0 s sliding window, Play/Pause sweep, activation timeline/heatmap, 10 morphological concept interventions (`Auto → 1 → 0`), and global concept-to-task weights, explicitly framed alongside a Heatmap vs. Segmentation comparison.
   - Deterministic static bundle exporter (`explorer/build_vercel.py` → `explorer/vercel/`) preserving exact linear head intervention math with zero cold start.

---

## Architecture / Schema

### Core Modules (`src/`)
| Module | Responsibility |
|---|---|
| `src/utils.py` | Deterministic seeding (`set_seed`) and record-level bootstrap 95% CIs |
| `src/data.py` | `PTBXLDataset`, `HeartbeatDataset`, config-fingerprinted caching, NeuroKit2 & `soft_seg` window builders, Fold 1–8 train / Fold 9 val / Fold 10 strict test split |
| `src/external_data.py` | Georgia 12-Lead loader (`data/georgia_ecg`), canonical 12-lead alignment, 500→100 Hz polyphase resampling, SNOMED-CT → 5-superclass mapping, clinical interval extraction (`PR, QRS, QT, HR`) |
| `src/models.py` | `TemporalEncoder`, `ECGConceptLayer`, `ConceptEmbeddingLayer`, `CBMWithUncertainty`, `CEMWithUncertainty`, `BlackBoxWithUncertainty`, legacy checkpoint compatibility |
| `src/losses.py` | `CombinedCBMLoss` (task BCE + variance-regularized heteroscedastic concept BCE + structural consistency loss, concept-weight annealing, unsupervised masking) |
| `src/evaluate.py` | Masked concept metrics, ECE/Brier, uncertainty-guided & random interventions, epistemic/aleatoric decomposition, Counterfactual Flip Rate, OIS |
| `src/train.py` | Joint / sequential / independent training loop, cosine LR schedule, early stopping, CLI (`--config`, `--run-dir`, `--set`) |
| `src/visualize.py` | Post-hoc diagnostic figures (confusion matrices, calibration, uncertainty & intervention curves) |
| `src/soft_seg.py` | Thread-safe Zenodo 7610236 zip reader (`ptbxl_segmentations_8bit.zip`) & 4-way dense sliding-window cross-delineator benchmark |
| `src/dense_seg.py` | `TemporalUNet1D`, `DenseSoftSegCBM`, `DenseSoftSegCEM`, `DenseMultiTask`, `DenseBlackBox` (100 Hz, `wave6`/`fiducial24`, BF16/TF32, leakage probe, GT-mask & wave ablation interventions) |
| `src/pathology.py` | `AttentionTemporalEncoder` + record-level 20-concept 5-class pathology CBM / CEM / Black-Box + outlier normalizer |

### Data & Concept Schemas
- **Window-level**: input `(B, 12, 500)` @ 500 Hz (or single/multi-lead subset), 10 concepts `[P, Q, R, S, T, U, PR, QRS, ST, QT]`, binary heartbeat completeness label `y ∈ {0, 1}`.
- **Dense per-timestamp**: input `(B, 12, 1000)` @ 100 Hz, `wave6` simplex `[P, PQ, QRS, ST, T, TP] ∈ Δ^{6×1000}` or `fiducial24 ∈ Δ^{24×1000}`, heteroscedastic `log σ² ∈ ℝ^{K×1000}`, 5-class multi-label pathology logits `[NORM, MI, STTC, CD, HYP]`.
  - **Inter-Beat Blank / Background Concept (`TP (Blank / BG)`)**: The 6th `wave6` concept (`TP`, Zenodo class `23 = "tp"`, isoelectric T-offset → next P-onset interval) explicitly models the blank/background regions between heartbeats so the per-timestamp simplex is complete ($\sum_k p_{k,t} = 1$ even during inter-beat gaps). Canonical aliases (`"BG"`, `"BACKGROUND"`, `"BLANK"`) resolve to `"TP"` (`"tp"` in `fiducial24`), `TP` serves as the simplex fallback during wave ablations, `evaluate_dense_uncertainty_and_counterfactuals` audits `TP` shifts, and Explorer Act 03–04 renders `TP (Blank / BG)` curves, shading, hover readout (`Σ=1.00`), toggle (`#seg-show-bg`), and intervention pill.
  - **Per-Timestamp Probability & Mutual-Exclusivity Constraints (`src/dense_seg.py`)**:
    1. *Simplex probability invariant*: At every timestamp $t$, concept probabilities lie strictly on the probability simplex ($p_{k,t} \in [0, 1]$ and $\sum_{k=1}^K p_{k,t} = 1$) via temperature-configurable `softmax(logits / T, dim=1)` in `DenseSoftSegCBM` and `DenseSoftSegCEM` (default `T=1.0`, preserving checkpoint compatibility).
    2. *Mutually exclusive interventions*: `_apply_dense_intervention` enforces exact constrained simplex projection—forcing any concept $k$ to `1.0` at time $t$ strictly zeroes all $K-1$ mutually exclusive concepts ($p_{k,t}=1, p_{j \neq k,t}=0$); partial interventions $v_{k,t} \in [0, 1]$ preserve intervened values exactly and redistribute remaining mass $1 - \sum_{k \in I_t} v_{k,t}$ across non-intervened concepts (defaulting to baseline `TP` if remaining mass was zero).
    3. *Differentiable mutual-exclusivity regularization*: `DenseSoftSegLoss` includes an excess pairwise co-activation penalty ($\max(0, \sum_{i \neq j} p_{i,t} p_{j,t} - \sum_{i \neq j} y_{i,t} y_{j,t})$, weighted by `lambda_mutex`) plus an unconditional disjoint-wave overlap penalty across physiologically incompatible `wave6` pairs (`(P, QRS)`, `(P, ST)`, `(P, T)`, `(PQ, ST)`, `(PQ, T)`, `(QRS, T)`, `(ST, TP)`, weighted by `lambda_disjoint`).
    4. *Evaluation metrics*: `evaluate_dense` reports `seg/simplex_max_err`, `seg/mutex_coactivation`, `seg/mutex_disjoint_overlap`, and `seg/mutex_single_winner_rate`.
- **Record-level pathology**: input `(B, 12, 1000)` @ 100 Hz, 20 continuous clinical concepts (`concepts.parquet`), 5-class multi-label pathology `[NORM, MI, STTC, CD, HYP]`.
- **Splits**: PTB-XL stratified folds `1–8` (train), `9` (val), `10` (strictly held-out test, `2,198` records); Georgia 12-Lead (`8,770` `0_clean` records) strictly zero-shot evaluation only.

### Heatmap (Sliding Window) vs. Per-Timestamp Dense Segmentation
- **Sliding-Window Heatmap (Secondary Comparison Baseline)**: Evaluates `1.0 s` (`500 Hz`) windows to predict 10 binary morphological presence/completeness indicators `[P, Q, R, S, T, U, PR, QRS, ST, QT]`. Because an entire 1.0 s beat contains multiple waves simultaneously, concepts **co-occur** and cannot structurally enforce mutual exclusivity, nor does it directly localize wave onset/offset boundaries or inter-beat blank intervals (`TP`) for `PR / QRS / QT / HR` interval extraction.
- **Per-Timestamp Dense Segmentation (Primary Storyline & Paradigm)**: Predicts a `10 ms` (`100 Hz`) per-timestamp probability simplex `p_{k,t} ∈ Δ^6` over `[P, PQ, QRS, ST, T, TP]` (with `TP (Blank / BG)` covering isoelectric inter-beat gaps), enforcing exact **structural mutual exclusivity** at every timestamp, providing direct `PR / QRS / QT / HR` interval recovery, localized boundary uncertainty `σ(t)`, causal wave-mask interventions (`Ablate 0 / Force 1 / Apply GT`), and an end-to-end 5-class pathology bottleneck (`NORM, MI, STTC, CD, HYP`). Segmentation is superior both structurally (mutual exclusivity + `TP` background) and clinically (interval fidelity + localized pathology explanation).

### Task Predictor Architecture (Linear vs. Non-Linear)
- **Window-Level (`src/models.py`)**: `UncertaintyClassifier` (`CBM`), `CEMClassifier` (`CEM`), and `BlackBoxWithUncertainty` (`BlackBox`) all use strictly **linear** heads (`nn.Linear`) over concept probabilities/variances, concatenated concept embeddings, or GAP latent vectors.
- **Record-Level Pathology (`src/pathology.py`)**: `PathologyCBM`, `PathologyCEM`, and `PathologyBlackBox` all use strictly **linear** heads (`nn.Linear(D, 5)`) over the 20 clinical concepts, `20×16`-D concept embeddings, or attention-pooled encoder features.
- **Dense 100 Hz (`src/dense_seg.py`)**: All current 100 Hz dense task predictors are **non-linear temporal neural heads** to aggregate 1,000-timestamp trajectories:
  - `DenseMaskTaskHead` (`DenseSoftSegCBM`): 3-layer 1D CNN (`Conv1d + BatchNorm1d + ReLU`, `k=15,15,9`) + gated `Tanh` temporal attention pooling + concatenated global mask duty `mean` and `std` → `Dropout(0.15) + Linear(2H + 2K, 5)`.
  - `DenseCEMTaskHead` (`DenseSoftSegCEM`): depthwise/grouped `Conv1d(k=5) + BatchNorm1d + ReLU` + gated `Tanh` attention pooling + mean pooling → `Dropout(0.15) + Linear(2Km, 5)`.
  - `DenseLatentTaskHead` (`DenseMultiTask` & `DenseBlackBox`): `Conv1d(k=5) + BatchNorm1d + ReLU` + gated `Tanh` attention pooling + mean pooling → `Dropout(0.15) + Linear(2D, 5)`.
- **Planned Linear Dense Ablation (`T11` / `AC-11`)**: `DenseLinearMaskTaskHead` (`nn.Linear` directly over pooled mask summary features — duty cycles, temporal std, and wave counts/interval summaries — vs. non-linear temporal heads in CBM and multitask settings).

### Concept Encoder vs. Deterministic Libraries (NeuroKit2 / ECGdeli) & Uncertainty Advantage
- **Why train a learned 12-lead dense encoder instead of plugging in NeuroKit2 directly**:
  1. *Systematic library failure cases*: Deterministic single-lead algorithms (`NeuroKit2` `dwt`, `cwt`, `peak`, `prominence`) fail, mislocalize waves, hallucinate P-waves in AFIB, or crash on inverted/flat T-waves (`STTC`/`MI`/`HYP`), low-amplitude P-waves, wide-QRS bundle branch blocks (`LBBB`/`RBBB`), and noisy records—whereas our 12-lead `TemporalUNet1D` learns cross-lead morphology directly.
  2. *Calibrated per-timestamp uncertainty `σ(t)`*: Deterministic libraries provide no confidence score when they fail or guess boundaries; our encoder pairs heteroscedastic aleatoric `log σ²_{k,t}` with BatchNorm-safe MC-Dropout epistemic uncertainty (`Seg Err-Det AUROC = 0.8884`, `Bnd/Int σ = 2.23×`) to flag ambiguous boundaries and failure regions automatically.
  3. *Expert-review triage*: High-disagreement and high-`σ(t)` records (particularly T-wave and P-wave/atrial-wave cases) are exported in `experiments/results/nk2_failure_audit.json` and `assets/nk2_failure_cases.png` for clinical expert inspection.

### Explorer UI Layout (`explorer/index.html`, `explorer/static/main.js`)
- **Cover Hero & Act 00 (`#act-intro` — Presentation-Aligned Paper Introduction)**:
  - Two-stage visual hero SVG (`Raw 12-Lead ECG → Stage 1 Window Completeness ↓ Stage 2 10 ms Δ⁶ Simplex + σ(t) → Auditable Predictions`), guided story-question chips (`CBM vs. CEM?`, `Stage 1`, `Stage 2`, `Why not NeuroKit2?`), curated presets (`#9, #3582, #18916, #8263, #38`, Georgia LBBB & Artifact), and collapsible `All Controls` drawer.
  - 3-tab visual introduction card (`#intro-tabs`: `1. Clinical ECG Cycle` canonical `P–PQ–QRS–ST–T–TP` SVG, `2. CBM vs. CEM` scalar `p_k` vs. dual `16-D` embedding diagrams, `3. Gap & RQ1–RQ4` clickable roadmap).
- **Stage 1 — Founding Task: Window Heartbeat Completeness (`500 Hz` · `1.0 s` Slider, `#part-traditional-cbm`, Acts 01–02)**:
  - **Acts 01–02 (`#signal-section`, `#pipeline-section`)**: Headline Stage-1 KPI chips (`95.7% Acc · 0.992 AUROC`, `OIS 0.126 → 0.089`, `Structural Ceiling → Stage 2`), draggable `1.0 s` window slider (`#window-slider`), live 10-concept strip (`#slider-concept-strip`), activation timeline/heatmap, linear-head counterfactual interventions (`Auto → 1 → 0`), and global concept-to-task weights (`#concept-weights-panel`).
- **Stage 2 — Primary Paradigm: Per-Timestamp `Δ⁶` Dense Soft-Segmentation & NeuroKit2 Advantage (`100 Hz`, `#part-dense-seg`, Acts 03–08)**:
  - **Act 03 (`#act-segment`)**: 100 Hz per-timestamp `wave6` soft-segmentation figure (`#dense-seg-canvas`) comparing `Dense CEM`, `Dense CBM`, and `Zenodo GT`, overlaid with `NeuroKit2 DWT` peaks / failure badge (`#seg-show-nk2`, `#seg-nk2-status`), `Blank/BG (TP)` curve/shading toggle (`#seg-show-bg`), synchronized boundary uncertainty strip `σ(t)`, and live predicted `PR / QRS / QT / HR` badges.
  - **Act 04 (`#dense-seg-section`)**: 3-way dense comparison (`DenseCEM`, `DenseCBM`, `DenseBlackBox`) with interactive wave-mask interventions (`Auto → Ablate 0 → Force 1`, `Apply GT Masks`, full-record or 1.0 s window scope) and 5-class cardiac pathology probability bars (`#dense-pathology-bars`).
  - **Act 05 (`#act-nk2`)**: Dedicated **Why Learned 12-Lead CBM/CEM Beats NeuroKit2** act featuring 4 KPI proof cards, clickable clinical failure cases (`#3582`, `#18916`, `#8263`, `#38`), and tabbed audit tables (`#nk2-audit-table`: `n=300` multi-method & controls, `n=2,198` noisy quality-tier robustness).
  - **Acts 06–08 (`#act-external`, `#figures-section`, `#benchmark-section`)**: Zero-shot Georgia 12-Lead showcase (`#act-external`), interactive **8-Figure Gallery & Lightbox** (`#seg-figures-gallery`, showing all 8 PNGs by default with Stage 1 / Stage 2 filters), full PTB-XL / Georgia benchmark & linear-ablation tables, and the 3-column **Practitioner Deployment Matrix** (`DenseCBM Detached`, `DenseCEM`, `NeuroKit2 DSP`) + honest Zenodo AFIB P-bias note.

### Explorer HTTP API Contract (`explorer/app.py`)
- `GET /` — Editorial D3 v7 frontend (`explorer/index.html`)
- `GET /health` — Service liveness & loaded model status
- `GET /datasets` — Available datasets (`ptbxl`, `georgia_ecg`, custom NumPy cohorts)
- `GET /models`, `GET /model/{model_id:path}/summary`, `GET /concepts` — Window model catalog, test summaries, concept metadata
- `GET /dense-models` — Available 100 Hz dense U-Net models (`DenseCEM`, `DenseCBM`, `DenseBlackBox`)
- `GET /records`, `GET /record/{ecg_id}` — Filtered record listing & waveform/metadata/GT-mask payload (with curated Fold-10 showcase pinning on PTB-XL)
- `GET /external-benchmark` — PTB-XL Fold-10 & Georgia zero-shot benchmark tables
- `GET /nk2-audits` — PTB-XL Fold-10 NeuroKit2 multi-method failure audit (`n=300`) and unclean/noisy quality-tier audit (`n=2,198`)
- `POST /infer`, `POST /sweep` — Window-level inference, concept interventions (`Auto / 1 / 0`), MC-Dropout uncertainty, and sliding-window sweep
- `POST /dense-infer` — Per-timestamp 100 Hz soft segmentation, boundary uncertainty `σ(t)`, clinical intervals, and wave-mask interventions (`Auto / Ablate 0 / Force 1 / Apply GT`)

### Experiment Orchestration (`experiments/`)
- `run_all.sh` (`--dry-run`, `--only window_softseg|dense|paper|pathology|neurokit|ablation`)
- `run_window_neurokit.sh`, `run_window_softseg.sh`, `run_dense_softseg.sh`, `run_dense_paper_suite.sh`, `run_pathology.sh`, `run_ablation.sh`, `run_train.sh`, `run_eval.sh`
- `eval_external_georgia.py`, `eval_dense_task_uncertainty.py`, `plot_external_georgia.py`, `plot_seg_comparison.py`, `collect_results.py`

---

## Plan

1. **Core Pipeline & Unit Verification (`T1`)**: Keep the full `tests/test_pipeline.py` suite (models, losses, BatchNorm-safe MC-Dropout, OIS/faithfulness, unsupervised masking, dense baselines/leakage probe, Georgia preprocessing, Explorer API, Vercel exact math, NumPy importer) passing cleanly in `.venv_new`.
2. **Experiment Runner & Summary Aggregation Integrity (`T2`)**: Verify `experiments/run_all.sh --dry-run` and `experiments/collect_results.py` execute cleanly and keep `experiments/results/summary.{json,md}` consistent with saved checkpoints in `models/`.
3. **Window-Level & Record-Level Pathology Benchmark Reproducibility (`T3`)**: Verify trained window (`cbm_softseg`, `cbm_softseg_masked`, `cem_softseg`, `blackbox_softseg`) and record-level pathology (`pathology_*`) evaluation metrics and leakage/intervention invariants on PTB-XL Fold 10.
4. **Per-Timestamp Dense Soft-Segmentation 3-Seed & Leakage Audit (`T4`)**: Verify multi-seed (`42, 43, 44`) `wave6` (`dense_cbm_detached`, `dense_cbm_joint`, `dense_cem`, `dense_multitask`, `dense_blackbox`) and `fiducial24` metrics, boundary uncertainty contrast, and stop-grad leakage guarantees (`Excess Leakage Δ ≤ 0` for detached CBM).
5. **Zero-Shot External Validation on Georgia 12-Lead (`T5`)**: Verify `experiments/eval_external_georgia.py` and `experiments/plot_external_georgia.py` outputs match `experiments/results/external_georgia_eval.json` and `assets/external_georgia_segmentation.png`.
6. **Interactive Explorer, Docker, Vercel Export & NumPy Importer (`T6`)**: Verify FastAPI Explorer endpoints (`/health`, `/datasets`, `/records`, `/infer`, `/sweep`, `/dense-infer`, `/external-benchmark`), `explorer/build_vercel.py` static export parity, and `explorer/convert_numpy.py` custom cohort ingestion.
7. **Documentation & Repository Hygiene Sync (`T7`)**: Ensure `README.md`, `experiments/README.md`, and `cbm_inference.ipynb` match code, commands, paths, and reported metrics, with clean git hygiene (no untracked weights, raw data, or stray caches committed).

---

## Out of scope

- Modifying external read-only datasets (`/nfs/data8/schlegel/git/ecg-cbm/data`, `data/georgia_ecg`) or sibling repositories (`ecg-cbm`, `ecg-data-repo`).
- Fine-tuning or training any model on PTB-XL Test Fold 10 or on Georgia 12-Lead ECG (both are strictly evaluation-only).
- Upgrading PyTorch beyond `cu121`-compatible wheels (`torch==2.5.1+cu121`) without verifying host NVIDIA driver compatibility (`≥550` required for `cu130`).
- Clinical deployment, regulatory certification, or real-time bedside patient monitoring.
- Committing raw ECG waveforms, model checkpoints (`*.pt`), caches (`*.pkl`, `*.npz`), or local secrets (`explorer/.env`) to git.

---

## Acceptance

- **AC-1 (Unit & Integration Suite Green)**: `.venv_new/bin/python -m unittest -v tests/test_pipeline.py` exits `0` with all test cases passing (covering Window CBM/CEM/BlackBox, MC-Dropout, OIS/faithfulness, unsupervised masking, Pathology, Dense U-Net & leakage probe, Georgia preprocessing, Explorer endpoints, Vercel exact intervention math, and NumPy converter).
- **AC-2 (Experiment Orchestration & Summary Consistency)**: `bash experiments/run_all.sh --dry-run` exits `0` and `.venv_new/bin/python experiments/collect_results.py` runs cleanly with `experiments/results/summary.{json,md}` matching checkpoints in `models/`.
- **AC-3 (Window & Pathology Interpretability Benchmarks)**: PTB-XL Fold-10 metrics preserve reported baselines: `cbm_softseg_masked` achieves OIS `≤ 0.095` (`0.089` baseline) and test Acc `≥ 0.945`; `cem_softseg` achieves Zenodo cross-delineator Acc `≥ 0.95` and Flip Rate `≥ 0.95`; `pathology_cem` achieves Macro-AUROC `≥ 0.91`.
- **AC-4 (Dense Soft-Segmentation & Gradient-Isolation Guarantees)**: Across 3 seeds (`42, 43, 44`) on PTB-XL Fold 10, `dense_cbm_detached` achieves Hard Macro-Dice `≥ 0.945` with Excess Leakage `Δ ≤ 0.005` (`-0.0022` baseline); `dense_cem` achieves Seg Err-Det AUROC `≥ 0.88` and Boundary/Interior `σ` ratio `≥ 2.1×`; `dense_multitask` / `dense_blackbox` achieve Pathology AUROC `≥ 0.91`.
- **AC-5 (Zero-Shot Georgia External Validation)**: On `8,770` `0_clean` Georgia 12-Lead ECGs, `dense_cem_s42` and `dense_cbm_detached_s42` maintain NK2 `QRS` F1 `≥ 0.96`, `P` F1 `≥ 0.94`, canonical cardiac cycle rate `≥ 98.5%`, `LBBB` QRS AUROC `≥ 0.96`, `IAVB` PR AUROC `≥ 0.87`, and 4-class Pathology AUROC `≥ 0.81`.
- **AC-6 (Explorer Presentation-Aligned Two-Stage Storyline, CBM vs. CEM, NeuroKit2 Comparison, Vercel Parity & Custom NumPy Ingestion)**: Explorer API (`GET /nk2-audits`, `/external-benchmark`, `/dense-infer`, `/infer`) passes schema/endpoint checks without runtime errors and enforces the two-stage presentation-aligned layout (`Act 00 #act-intro` 3-tab Visual Intro covering `Clinical ECG Cycle`, `CBM vs. CEM`, and `Gap & RQ1–RQ4` → `Stage 1 #part-traditional-cbm` Window Heartbeat Completeness with `#window-slider` & 10-concept strip → `Stage 2 #part-dense-seg` Per-Timestamp 10 ms Dense Soft-Segmentation with live NeuroKit2 DWT peak/failure overlay `#seg-show-nk2`, Pathology interventions, `#act-nk2` audit tables, Georgia OOD, all 8 visualization figures, benchmarks, and 3-column Practitioner Deployment Matrix); static Vercel bundle exports `data/nk2_audits.json`, curated NK2 failure records (`#3582`, `#18916`, `#8263`, `#38`), all 8 PNG assets, and matches PyTorch linear-head intervention math within floating-point tolerance (`test_vercel_exact_intervention_math`); `explorer/convert_numpy.py` imports custom `.npy`/`.npz` cohorts cleanly.
- **AC-7 (Documentation & Repo Hygiene)**: `README.md` and `experiments/README.md` accurately reflect current architecture, commands, endpoints, layout, and verified metrics; `git status` shows no tracked raw datasets, model checkpoints, or secret `.env` files.
- **AC-8 (Per-Timestamp Concept Simplex & Mutual-Exclusivity Constraints)**: For `DenseSoftSegCBM` and `DenseSoftSegCEM`, predicted concept probabilities at every timestamp $t$ satisfy $p_{k,t} \in [0, 1]$ and $|\sum_k p_{k,t} - 1| < 10^{-5}$; single-channel hard interventions (`force=1.0`) set $p_{k,t}=1$ and strictly zero all $K-1$ mutually exclusive concepts; partial/ablation interventions preserve intervened channels and re-normalize only non-intervened mass onto $\Delta^K$; `DenseSoftSegLoss` computes differentiable mutual-exclusivity & disjoint-wave penalties (`seg_mutex`) cleanly while keeping existing checkpoint `state_dict` compatibility intact.
- **AC-9 (Inter-Beat Blank / Background Concept `TP (Blank / BG)`)**: The dense segmentation models & Explorer expose the 6th inter-beat blank/background concept (`TP`, Zenodo class `23`) as a first-class concept across `src/dense_seg.py` (`BACKGROUND_CONCEPT_NAME`, `WAVE6_DISPLAY_LABELS`, alias resolution `"BG"`/`"BACKGROUND"`/`"BLANK"` → `"TP"`), `explorer/app.py`, and Explorer Act 03–04 (visible `TP (Blank / BG)` curve/shading/legend/hover `Σ=1.00` readout, `#seg-show-bg` toggle, and labeled intervention pill) while keeping all existing checkpoints & Vercel bundles compatible.
- **AC-10 (Per-Pathology Evaluation Variance)**: Report per-pathology (`NORM, MI, STTC, CD, HYP`) 3-seed (`42, 43, 44`) `mean ± std` and bootstrap 95% CIs on PTB-XL Fold 10 (in `experiments/results/summary.md` & `README.md`) and extend zero-shot Georgia OOD evaluation across all 3 seeds (`s42, s43, s44`).
- **AC-11 (Predictor Documentation & Linear Dense Ablation)**: Linear vs. non-linear predictor architectures are documented across all model families, and a linear-only dense predictor ablation (`--task-head linear` over pooled mask summaries vs. non-linear `DenseMaskTaskHead` / `DenseLatentTaskHead`) is implemented and evaluated on PTB-XL Fold 10.
- **AC-12 (NeuroKit2 Multi-Method Failure-Case Audit & Uncertainty Advantage)**: `experiments/audit_nk2_failures.py` benchmarks our dense encoder against all 4 NeuroKit2 delineation methods (`dwt`, `cwt`, `peak`, `prominence`) on unseen PTB-XL Fold 10, identifies concrete ECG failure samples (T-wave, P-wave/atrial, QRS/BBB, crashes) where our encoder outperforms NeuroKit2, quantifies `σ(t)` uncertainty enrichment on error/disagreement regions, and exports `experiments/results/nk2_failure_audit.json` + `assets/nk2_failure_cases.png` for expert review.
- **AC-13 (Heatmap vs. Segmentation Comparison & Segmentation-First Storyline)**: `spec.md` and `README.md` explicitly contrast Sliding-Window Heatmap vs. Per-Timestamp Segmentation (including mutual exclusivity) and establish Per-Timestamp Dense Segmentation as the primary storyline.
- **AC-14 (Unclean / Noisy PTB-XL Quality-Tier Robustness Audit)**: `experiments/audit_ptbxl_noisy.py` evaluates all `2,198` PTB-XL Fold-10 records stratified by audited quality tier (`/nfs/data8/schlegel/git/ecg-data-repo/ptbxl/quality/error_labels.csv`: `0_clean`, `1_minor_warning`, `2_moderate_anomaly`, `3_severe_error`) and artifact flags (`static_noise`, `baseline_drift`, `burst_noise`, `pacemaker`, `electrodes_problem`, `seg_high_uncertainty`), comparing `DenseCBM (Detached)`, `DenseCEM`, and all 4 NeuroKit2 methods (`dwt`, `cwt`, `peak`, `prominence`) on F1, crash rate, degradation drop `Δ`, head-to-head win rates, and `DenseCEM` `σ(t)` sensitivity, saving `experiments/results/ptbxl_noisy_audit.json` and `assets/ptbxl_noisy_comparison.png`.

---

## Evidence

See [`tasks.md`](tasks.md) for the ordered task packet and [`evidence.md`](evidence.md) for the pre-merge checklist, recorded runs, and reproducibility log.

---

## Changelog

- **v0.15 (`2026-12-16`)**: Remodeled the Interactive Web Explorer (`explorer/index.html`, `explorer/static/style.css`, `explorer/static/main.js`, and rebuilt static bundle `explorer/vercel/`) to mirror the 14-slide two-stage xAI presentation: added the spoiler-free Two-Stage Hero SVG, Act 00 3-tab Visual Introduction (`1. Clinical ECG Cycle`, `2. CBM vs. CEM`, `3. Gap & RQ1–RQ4` clickable roadmap), ordered Stage 1 (`500 Hz` Heartbeat Completeness CBM/CEM, Acts 01–02) → Stage 2 (`100 Hz` `Δ⁶` Mutually Exclusive Wave Segmentation + 5-Class Pathology & NeuroKit2 Advantage, Acts 03–08), and upgraded the concluding Deployment Matrix (`T25`).
- **v0.14 (`2026-12-16`)**: Added a dedicated visual **CBM vs. CEM** comparison slide (`Slide 4: Scalar Probabilities vs. Dual Concept Embeddings`) to both `docs/xai_presentation.html` and `docs/xai_presentation.pdf` (**14 slides/pages**, all **8** PNG figures), visually contrasting scalar `p_k` bottlenecks (`stop-grad` zero-leakage) against `16-D` dual embeddings `c⁺_k, c⁻_k` mixed via `p_k (+RandInt)` (`T24`).
- **v0.13 (`2026-12-16`)**: Re-anchored both xAI pitch presentations (`docs/xai_presentation.html` and `docs/xai_presentation.pdf`, **13 slides/pages**, embedding all **8** PNG figures) on the exact two-stage repository task progression: **Stage 1 (`500 Hz` Window Heartbeat Completeness CBM/CEM**, `window_cbm_vs_cem.png` + `window_interventions.png`, highlighting `95.7%` Acc / `0.992` AUROC / `OIS 0.126 → 0.089` and its overlapping-wave structural ceiling) → **Stage 2 (`100 Hz` Per-Timestamp `Δ⁶` Mutually Exclusive Wave Segmentation + `TP (Blank/BG)` + 5-Class Pathology downstream**, `T23`).
- **v0.12 (`2026-12-16`)**: Remodeled the full 12-slide/12-page xAI pitch presentations (`docs/xai_presentation.html` and `docs/xai_presentation.pdf`) end-to-end with a clean, spoiler-free visual Cover slide (`Slide 1`: Raw ECG → Δ⁶ Simplex + σ(t) → Auditable Diagnosis), unified 3-slide paper-style Introduction (`Slide 2` Clinical Background, `Slide 3` unified Motivation & Gap eliminating prior duplication, `Slide 4` RQ1–RQ4 Roadmap), and section-numbered paper flow (`01 Introduction` → `02 Method` → `03 Results RQ1–RQ4` → `04 Human-in-the-Loop` → `05 Conclusion`, `T22`).
- **v0.11 (`2026-12-16`)**: Expanded the figure-first pitch presentations (`docs/xai_presentation.html` and `docs/xai_presentation.pdf`) from 10 to **12 slides/pages** by adding two visual paper-style Introduction & Motivation slides (`Slide 2: How Cardiologists Read a 12-Lead ECG` with custom P–PQ–QRS–ST–T–TP diagram + clinical concepts, and `Slide 3: Why Ante-Hoc Concept XAI for Clinical Time Series?` with post-hoc vs. ante-hoc comparison and Q1–Q3 research questions, `T21`).
- **v0.10 (`2026-12-16`)**: Refactored `docs/xai_presentation.html` and `docs/xai_presentation.pdf` into a lean, figure-first 10-slide pitch deck for **xAI** (zero paragraphs/dense tables, large figures, headline KPIs, full speaker notes preserved in HTML, `T20`).
- **v0.9 (`2026-12-16`)**: Added native 16:9 widescreen 15-page vector+high-res PDF presentation (`docs/xai_presentation.pdf`) alongside `docs/xai_presentation.html` (`T19`).
- **v0.8 (`2026-12-16`)**: Added self-contained 15-slide editorial HTML presentation (`docs/xai_presentation.html`) tailored for the **xAI** conference (~15-min talk), embedding all 8 repository PNG figures, 4-axis robustness evidence, predictor ablations, speaker notes, overview mode, lightbox, and Print-to-PDF support (`T18`).
- **v0.7 (`2026-12-13`)**: Realigned Explorer (`explorer/index.html`, `explorer/app.py`, `explorer/static/`, `explorer/build_vercel.py`) to the Segmentation-first storyline and NeuroKit2 vs. Learned CBM/CEM narrative: promoted Dense Soft-Segmentation + Pathology + dedicated "Why Learned 12-Lead Beats NeuroKit2" Act (live NK2 DWT peak/failure overlay `#seg-show-nk2`, `GET /nk2-audits`, pinned failure showcases `#3582, #18916, #8263, #38`, and 8-figure gallery) to Top Part I, and moved the Sliding-Window Heatmap 10-concept slider to Bottom Part II as the Secondary Comparison Baseline (`AC-6`).
- **v0.6 (`2026-12-13`)**: Added `AC-14` / `T14` for full-Fold-10 (`2,198` records) unclean / noisy PTB-XL quality-tier robustness audit comparing `DenseCBM (Detached)`, `DenseCEM`, and all 4 NeuroKit2 methods (`dwt`, `cwt`, `peak`, `prominence`) across audited severity tiers (`0_clean`..`3_severe_error`) and artifact subtypes.
- **v0.5 (`2026-12-13`)**: Established Per-Timestamp Dense Soft-Segmentation (`100 Hz`, `wave6` simplex + `TP (Blank / BG)`) as the primary storyline vs. Sliding-Window Heatmap (secondary comparison baseline); documented linear vs. non-linear task predictor architectures across all families plus planned linear dense ablation (`T11` / `AC-11`); documented learned encoder vs. NeuroKit2 failure-case / uncertainty advantage and expert triage (`T12` / `AC-12`); added per-pathology 3-seed variance (`T10` / `AC-10`) and Heatmap vs. Segmentation comparison (`T13` / `AC-13`).
- **v0.4 (`2026-12-11`)**: Promoted the inter-beat blank/background concept (`TP (Blank / BG)`, Zenodo class `23`) to a first-class visible, alias-addressable, and intervenable concept across `src/dense_seg.py`, `explorer/app.py`, and Explorer Acts 03–04 (`#seg-show-bg` toggle, curve, shading, hover `Σ=1.00`, labeled pill), and added `AC-9` / `T9`.
- **v0.3 (`2026-12-11`)**: Added per-timestamp concept probability-simplex & mutual-exclusivity constraints (exact constrained intervention projection, excess Gini + disjoint-wave `DenseSoftSegLoss` regularization, evaluation metrics, and `AC-8`) for `DenseSoftSegCBM`/`DenseSoftSegCEM`; refined Explorer UI layout section for Part I slider/concept strip and Part II `/assets` figure gallery + lightbox; added mandatory post-prompt spec-coding sync rule in `.agents/AGENTS.md`.
- **v0.2 (`2026-12-11`)**: Documented the Explorer's explicit top-to-bottom layout (top: traditional sliding-window Heartbeat CBM/CEM with 10-concept slider & interventions; bottom: per-timestamp Dense Soft-Segmentation CBM/CEM with interactive segmentation, pathology, OOD, and benchmark visualization figures) and updated `AC-6`.
- **v0.1 (`2026-12-11`)**: Initial full-project baseline specification created inside `.agents/`.
