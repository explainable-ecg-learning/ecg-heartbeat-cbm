# ECG Heartbeat CBM, CEM & Per-Timestamp Soft-Segmentation

Interpretable 12-lead ECG analysis on [PTB-XL](https://physionet.org/content/ptb-xl/) combining **Concept Bottleneck Models (CBM)**, **Concept Embedding Models (CEM)**, and **Per-Timestamp Dense 1D U-Net Soft-Segmentation CBM/CEM** with epistemic + aleatoric uncertainty decomposition, causal test-time concept interventions, and an interactive FastAPI + D3 v7 Explorer.

> **PTB-XL Data Exploration & Quality Audits**: Comprehensive PTB-XL v1.0.3 data exploration, artifact audits, and Zenodo 7610236 delineation quality notebooks live in [explainable-ecg-learning/ecg-data-repo](https://github.com/explainable-ecg-learning/ecg-data-repo) (`ptbxl/notebooks/`).

---

## Model Families & Architecture

This repository centers on **Per-Timestamp Dense 1D U-Net Soft-Segmentation (`100 Hz`)** as the **primary modeling paradigm and storyline**, paired with two comparison baselines (**Window-Level Sliding-Window Heatmap** and **Record-Level Clinical Pathology**):

```
1. [PRIMARY] Per-Timestamp Dense Soft-Segmentation + 5-Class Pathology (10.0 s @ 100 Hz)
   (B, 12, 1000) ─▶ TemporalUNet1D (1D ResNet U-Net → Z ∈ ℝ⁶⁴ˣ¹⁰⁰⁰, 10 ms resolution)
        ├─▶ DenseSoftSegCBM ("dense_cbm"): per-timestamp p(c_t | x) ∈ Δ⁶ˣ¹⁰⁰⁰ & log σ²_{k,t}
        │                                  ─▶ DenseMaskTaskHead (non-linear 1D CNN + attn → Linear) ─▶ 5 pathologies
        ├─▶ DenseSoftSegCEM ("dense_cem"): per-timestamp c⁺_{k,t}, c⁻_{k,t} ∈ ℝ¹⁶ + scorer
        │                                  ─▶ mixed ĉ_{k,t} (w/ temporal RandInt) ─▶ DenseCEMTaskHead (grouped Conv1d + attn → Linear) ─▶ 5 pathologies
        └─▶ DenseMultiTask / DenseBlackBox: Z ─▶ DenseLatentTaskHead (Conv1d + attn → Linear) ─▶ 5 pathologies

2. [SECONDARY BASELINE] Window-Level Heartbeat Completeness / Heatmap (1.0 s @ 500 Hz, 10 concepts)
   (B, 12, 500) ─▶ TemporalEncoder (1D ResNet → GAP → z ∈ ℝ⁵¹²)
        ├─▶ CBM + RandInt ("cbm") : ECGConceptLayer (μ_k, log σ²_k) ─▶ UncertaintyClassifier (Linear)
        ├─▶ CEM + RandInt ("cem") : ConceptEmbeddingLayer (c⁺_k, c⁻_k ∈ ℝ¹⁶, μ_k, log σ²_k) ─▶ CEMClassifier (Linear)
        └─▶ Black-Box ("blackbox"): Linear(512, 1)

3. Record-Level Clinical Pathology Bottleneck (10.0 s @ 100 Hz, 20 clinical concepts)
   (B, 12, 1000) ─▶ AttentionTemporalEncoder ─▶ 20 concepts (concepts.parquet) ─▶ Linear(D, 5) ─▶ 5 pathologies
```

- **Per-Timestamp Concepts (`src/dense_seg.py`)**: `wave6` (`[P, PQ, QRS, ST, T, TP]`—where the 6th concept **`TP (Blank / BG)`** explicitly covers the isoelectric blank/background gap between heartbeats, T-offset → next P-onset, partitioning all 24 Zenodo/ECGdeli classes into a mutually exclusive probability simplex $p_{k,t} \in [0,1], \sum_k p_{k,t} = 1$ at every 10 ms timestamp) or `fiducial24` (all 24 onset/peak/offset classes), predicting **5 PTB-XL diagnostic superclasses** (`NORM, MI, STTC, CD, HYP`). Enforces exact mutually-exclusive simplex projection on single-channel/partial/ablation interventions (`_apply_dense_intervention`, supporting `"TP"`/`"BG"`/`"blank"`/`"background"` aliases), differentiable excess pairwise co-activation + physiologically disjoint-wave regularization (`--lambda-mutex`, `--lambda-disjoint`, `--concept-temperature`), and simplex/mutual-exclusivity audit metrics in `evaluate_dense`.
- **Heatmap (Sliding Window) vs. Per-Timestamp Dense Segmentation**:
  - *Sliding-window heatmaps* (`1.0 s` windows) predict co-occurring wave-presence labels, so **mutual exclusivity cannot be structurally enforced** within a beat window and inter-beat blank intervals (`TP`) or exact wave boundaries are not localized.
  - *Per-timestamp dense segmentation* (`10 ms` simplex `Δ^6`) enforces **strict mutual exclusivity at every timestamp**, models **`TP (Blank / BG)`** explicitly, recovers clinical `PR / QRS / QT / HR` intervals directly, enables localized wave-mask interventions, and yields sharp boundary uncertainty `σ(t)`—making segmentation both structurally superior and the cleaner end-to-end clinical storyline.
- **Task Predictors (Linear vs. Non-Linear)**: Window-level heads (`UncertaintyClassifier`, `CEMClassifier`, `BlackBoxWithUncertainty`) and record-level pathology heads (`PathologyCBM`, `PathologyCEM`, `PathologyBlackBox`) are strictly **linear** (`nn.Linear`). In contrast, 100 Hz dense heads (`DenseMaskTaskHead`, `DenseCEMTaskHead`, `DenseLatentTaskHead`) use **non-linear temporal neural heads** (`Conv1d + BatchNorm + ReLU` + gated `Tanh` attention pooling + `Linear`) to aggregate 1,000-timestamp timelines. A strictly **linear** pooled dense ablation (`--task-head linear`, `DenseLinearMaskTaskHead` / `DenseLinearCEMTaskHead` / `DenseLinearLatentTaskHead`) is evaluated below in Section 2.
- **Window-Level Concepts (`src/models.py`)**: `[P, Q, R, S, T, U, PR, QRS, ST, QT]`, supervised via NeuroKit2 or [Zenodo 7610236](https://zenodo.org/records/7610236) (`KIT-IBT/ECGdeli` U-Net; `U`-wave automatically confidence-masked via `w_U = 0`).
- **Uncertainty & Faithfulness**: Heteroscedastic concept heads (aleatoric) + BatchNorm-safe MC-Dropout (epistemic), test-time concept interventions (uncertainty-guided vs. random), Counterfactual Flip Rate, and Oracle Impurity Score (OIS).

---

## Key Benchmark Results (PTB-XL Test Fold 10)

### 1. Window-Level CBM vs. CEM — Dense Sliding-Window Cross-Delineator Benchmark
Evaluated on **36,200 dense sliding windows** (200 unseen Fold-10 records, `stride = 25` samples = 50 ms) against both **Zenodo 7610236 (ECGdeli U-Net)** and **NeuroKit2** ground truth, plus full test-set faithfulness & leakage:

| Model | Trained On | vs. Zenodo/ECGdeli Acc / AUROC | vs. Zenodo Macro-F1 (`QT`) | vs. NeuroKit2 Acc | Counterfactual Flip Rate ↑ | Impurity OIS ↓ | Test Interventions (0 → 9) |
|---|---|---:|---:|---:|---:|---:|---:|
| *NK2 ↔ ECGdeli ceiling* | — | *0.8938 / —* | *0.9774 (0.931)* | *0.8938* | — | — | — |
| `cbm_randint_v2` | NK2 beats | 0.7010 / 0.7740 | 0.9167 (0.734) | 0.7455 | 0.946 | **0.099** | — |
| `cem_v2` | NK2 beats | 0.7222 / 0.7896 | 0.9515 (0.784) | 0.7655 | 0.620 | 0.292 | — |
| **`cbm_softseg`** | **Zenodo SoftSeg SW** | **0.9550 / 0.9902** | **0.9888 (0.969)** | **0.8860** | 0.901 | 0.126 | 0.949 → 0.970 |
| **`cbm_softseg_masked`** | **Zenodo SoftSeg SW (`U`-masked)** | — / *0.9820 (test)* | *0.9884* | — | 0.880 | **0.089** | — |
| `blackbox_softseg` | Zenodo SoftSeg SW | — / *0.9827 (test)* | — | — | 0.000 | — | — |
| **`cem_softseg`** | **Zenodo SoftSeg SW** | **0.9570 / 0.9923** | **0.9915 (0.980)** | **0.8875** | **0.980** | 0.258 | **0.950 → 0.985** |

> Blocking the unsupervised `U`-wave residual channel (`mask_unsupervised_concepts=true`) in `cbm_softseg_masked` drops OIS leakage from `0.126` → `0.089` (and eliminates the `30.7%` spurious classifier reliance on `U`) while retaining `0.9484` test accuracy (beating `blackbox_softseg` at `0.9468`).

![Window-Level CBM vs. CEM Sliding-Window Activations](assets/window_cbm_vs_cem.png)
*PTB-XL Test Record #9: 12-lead ECG waveform, Zenodo 7610236 per-timestamp soft masks, sliding-window interval activations (`QRS, ST, QT`), and heartbeat completeness timeline for `cbm_softseg` vs. `cem_softseg`.*

![Window-Level Concept Intervention Curves and Learned Importance](assets/window_interventions.png)
*Left: Uncertainty-guided vs. random test-time concept intervention curves across 50,508 Fold-10 sliding windows. Right: Learned relative classifier weights across concepts.*

### 2. Per-Timestamp Dense Soft-Segmentation CBM vs. CEM & Matched Baselines (`src/dense_seg.py`)
Evaluated across all **2,198 PTB-XL Test Fold 10 records (2.20M timestamps @ 100 Hz)** over **3 random seeds (`42, 43, 44`, `mean ± std`)** plus ablations (`fiducial24`, RandInt, heteroscedastic loss) and temporal leakage probing:

| Model Family (`n=3` unless noted) | Seg Acc | Hard Macro-Dice | Pathology AUROC | Path ECE ↓ | Task Err-Det ↑ | GT-Mask Interv. | Excess Leakage Δ | Seg Err-Det ↑ | Bnd/Int σ ↑ | Ablate `ST` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_blackbox` (matched U-Net) | — | — | `0.9130 ± 0.0010` | **`0.0390 ± 0.0038`** | `0.8136 ± 0.0020` | — | — | — | — | — |
| `dense_multitask` (seg + direct head) | `0.9638 ± 0.0005` | `0.9380 ± 0.0024` | **`0.9154 ± 0.0015`** | `0.0432 ± 0.0099` | **`0.8227 ± 0.0048`** | — | — | `0.8508 ± 0.0026` | `1.86 ± 0.03×` | — |
| `dense_cbm_joint` (`wave6`, joint) | `0.9592 ± 0.0014` | `0.9280 ± 0.0075` | `0.9090 ± 0.0022` | `0.0510 ± 0.0056` | `0.8167 ± 0.0028` | `0.8276 ± 0.0082` | `+0.0753 ± 0.0049` | `0.8520 ± 0.0028` | `1.85 ± 0.03×` | `0.218 ± 0.051` |
| **`dense_cbm_detached`** (`wave6`, stop-grad) | **`0.9701 ± 0.0003`** | **`0.9472 ± 0.0011`** | `0.8658 ± 0.0005` | `0.0435 ± 0.0049` | `0.7754 ± 0.0033` | `0.8669 ± 0.0014` | **`-0.0022 ± 0.0002`** | `0.8490 ± 0.0037` | `1.78 ± 0.01×` | **`0.201 ± 0.001`** |
| **`dense_cbm_fiducial24`** (24 fiducials, stop-grad, `n=1`) | `0.9438` | `0.8428` | `0.8883 [0.880, 0.897]` | `0.0506` | `0.7962` | **`0.8930`** | **`-0.001`** | `0.7562` | `1.61×` | — |
| **`dense_cem`** (`wave6`, embeddings) | `0.9587 ± 0.0024` | `0.9298 ± 0.0055` | `0.9013 ± 0.0012` | `0.0530 ± 0.0224` | `0.8010 ± 0.0078` | **`0.9016 ± 0.0015`** | `+0.1090 ± 0.0030` | **`0.8884 ± 0.0054`** | **`2.23 ± 0.05×`** | `0.018 ± 0.019` |
| `dense_cem_nohetero` (ablation, `n=1`) | `0.9615` | `0.9376` | `0.9023 [0.894, 0.910]` | `0.0338` | `0.8063` | `0.9023` | `+0.110` | `0.8604` | `1.86×` | `0.008` |

![Per-Timestamp Dense Soft-Segmentation CBM vs. CEM and Boundary Uncertainty](assets/dense_softseg_cbm_vs_cem.png)
*100 Hz (`10 ms`) per-timestamp `wave6` soft masks (`P, PQ, QRS, ST, T`) predicted by `DenseSoftSegCEM` and `DenseSoftSegCBM` against Zenodo 7610236 ground truth, with synchronized aleatoric + epistemic boundary uncertainty `σ(t)` peaking sharply at wave onsets and offsets.*

![Challenging Clinical ECGs: AFIB, Bundle Branch Block, and Acute MI](assets/clinical_ecgs_dense.png)
*Unseen Fold-10 clinical recordings (`AFIB`, `CLBBB/CRBBB`, `AMI/IMI`): window-level CEM completeness & P-wave tracking (left) paired with per-timestamp `DenseSoftSegCEM` 100 Hz wave masks and 5-class pathology probabilities (right).*

### 2b. Per-Wave Segmentation Comparison Across Model Families
Per-timestamp `wave6` (`[P, PQ, QRS, ST, T, TP]`) and `fiducial24` evaluation against **Zenodo 7610236 (ECGdeli U-Net)** soft ground truth on **PTB-XL Test Fold 10** (`2,198` records · `2.20M` timestamps @ `100 Hz`; `mean ± std` over seeds `42, 43, 44`):

| Model Family (`n`) | Seg Acc | Hard Macro-Dice | `P` | `PQ` | `QRS` | `ST` | `T` | `TP` | Soft MAE ↓ | KL ↓ | Seg Err-Det ↑ | Bnd/Int σ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dense_cbm_detached`** (`n=3`) | **`0.9701 ± 0.0003`** | **`0.9472 ± 0.0011`** | **0.959** | **0.829** | **0.984** | **0.959** | **0.976** | **0.976** | **0.0134** | **0.0223** | 0.8490 | 1.78× |
| `dense_multitask` (`n=3`) | `0.9638 ± 0.0005` | `0.9380 ± 0.0024` | 0.951 | 0.808 | 0.980 | 0.947 | 0.971 | 0.971 | 0.0160 | 0.0292 | 0.8508 | 1.86× |
| `dense_cem` (`n=3`) | `0.9587 ± 0.0024` | `0.9298 ± 0.0055` | 0.945 | 0.784 | 0.978 | 0.939 | 0.966 | 0.967 | 0.0181 | 0.0327 | **0.8884** | **2.23×** |
| `dense_cbm_joint` (`n=3`) | `0.9592 ± 0.0014` | `0.9280 ± 0.0075` | 0.948 | 0.777 | 0.973 | 0.932 | 0.967 | 0.970 | 0.0180 | 0.0330 | 0.8520 | 1.85× |
| `dense_cem_nohetero` (`n=1`) | `0.9615` | `0.9376` | 0.949 | 0.820 | 0.979 | 0.942 | 0.968 | 0.968 | 0.0177 | 0.0311 | 0.8604 | 1.86× |
| `dense_cbm_fiducial24` (`n=1`, 24 cls) | `0.9438` | `0.8428` *(med. 0.895)* | — | — | — | — | — | — | `0.0052` | `0.0343` | 0.7562 | 1.61× |
| `dense_cem_fiducial24` (`n=1`, 24 cls) | `0.9098` | `0.7215` *(med. 0.831)* | — | — | — | — | — | — | `0.0080` | `0.0630` | 0.7956 | 1.82× |
| `dense_blackbox` (`n=3`) | — | — | — | — | — | — | — | — | — | — | — | — |

![Per-Wave Segmentation Comparison Across Model Families](assets/segmentation_comparison.png)
*Left: Per-wave Hard Dice (`mean ± std`, 3 seeds) showing gradient-isolated `DenseCBM (Detached)` leading across all 6 wave segments, especially narrow `PQ` and `ST`. Right: Soft-mask KL divergence vs. segmentation error-detection AUROC and boundary/interior `σ` contrast.*

- **Gradient isolation gives the sharpest masks**: Detaching downstream task gradients (`dense_cbm_detached`) eliminates task-driven mask distortion—improving Hard Macro-Dice (`0.9280 → 0.9472`), cutting KL divergence by **32%** (`0.0330 → 0.0223`), and boosting narrow `PQ` (`0.777 → 0.829`) and clinically critical `ST` (`0.932 → 0.959`) Dice.
- **Multi-task sharing vs. bottlenecking**: `dense_multitask` achieves strong segmentation (`0.9380` Dice) alongside top pathology AUROC (`0.9154`), showing mild trunk competition compared to `dense_cbm_detached` (`0.9472` Dice) without a causal bottleneck.
- **Mask sharpness vs. boundary uncertainty (`DenseCEM` & heteroscedastic loss)**: `dense_cem` yields the best segmentation error-detection AUROC (`0.8884`) and strongest boundary/interior `σ` peak ratio (`2.23×`). Removing the heteroscedastic MC loss (`dense_cem_nohetero`) sharpens narrow `PQ` (`0.784 → 0.820`) at the expense of error detection (`0.8884 → 0.8604`) and boundary contrast (`2.23× → 1.86×`).
- **Fine-grained `fiducial24` scaling**: `dense_cbm_fiducial24` scales cleanly to all 24 onset/peak/offset classes (`94.38%` acc, `0.8428` Macro-Dice, `0.8883` pathology AUROC), whereas `dense_cem_fiducial24` degrades on rare brief fiducials (`0.7215` Macro-Dice) due to `24×16`-dimensional embedding capacity competition.

#### Per-Pathology 3-Seed Variance (PTB-XL Test Fold 10, `mean ± std`)

| Model Family (`n=3`) | Macro AUROC | `NORM` | `MI` | `STTC` | `CD` | `HYP` |
|---|---:|---:|---:|---:|---:|---:|
| `dense_blackbox` | `0.9130 ± 0.0010` | `0.9448 ± 0.0004` | `0.9236 ± 0.0027` | `0.9327 ± 0.0007` | `0.9226 ± 0.0014` | `0.8412 ± 0.0059` |
| `dense_multitask` | `0.9154 ± 0.0015` | `0.9441 ± 0.0017` | `0.9265 ± 0.0032` | `0.9332 ± 0.0027` | `0.9307 ± 0.0011` | `0.8426 ± 0.0059` |
| `dense_cbm_joint` | `0.9090 ± 0.0022` | `0.9420 ± 0.0022` | `0.9243 ± 0.0037` | `0.9311 ± 0.0013` | `0.9271 ± 0.0043` | `0.8203 ± 0.0060` |
| `dense_cbm_detached` | `0.8658 ± 0.0005` | `0.9170 ± 0.0007` | `0.8469 ± 0.0004` | `0.9149 ± 0.0004` | `0.8629 ± 0.0026` | `0.7872 ± 0.0041` |
| `dense_cem` | `0.9013 ± 0.0012` | `0.9383 ± 0.0006` | `0.9118 ± 0.0092` | `0.9248 ± 0.0043` | `0.9179 ± 0.0045` | `0.8138 ± 0.0069` |

#### Linear vs. Non-Linear Dense Task Predictor Ablation (`--task-head linear`, Seed 42)

| Model Family | Non-Linear Head Path AUROC | Linear Head Path AUROC | Δ AUROC | Non-Linear Dice | Linear Dice |
|---|---:|---:|---:|---:|---:|
| `DenseCBM (Detached)` | `0.8652` | `0.7094` | `-0.1558` | `0.9477` | `0.9484` |
| `DenseCBM (Joint)` | `0.9115` | `0.8103` | `-0.1012` | `0.9334` | `0.9117` |
| `DenseCEM` | `0.9019` | `0.9072` | `+0.0052` | `0.9361` | `0.9329` |
| `DenseMultiTask` | `0.9144` | `0.9110` | `-0.0033` | `0.9378` | `0.9379` |

> Reading pathology directly from pure soft-segmentation masks (`DenseCBM Detached`) requires a **non-linear temporal head** to capture beat-to-beat timing and ST/T morphology (`0.8652` vs. `0.7094` with linear summary stats), whereas `DenseCEM` and `DenseMultiTask` already encode non-linear per-timestamp embeddings (`16-D` / `64-D`) so a linear mean-pooled head matches non-linear attention (`0.9072` and `0.9110`).

### 2c. Zero-Shot External Validation (Georgia 12-Lead ECG)
PTB-XL-trained **Dense CBM / CEM / MultiTask** (`100 Hz`, no fine-tuning) and **Window SoftSeg CBM / CEM** (`500 Hz`) evaluated zero-shot across **8,770 audited `0_clean` US clinical ECGs** from **Georgia 12-Lead ECG** (`data/georgia_ecg`, [ecg-data-repo](https://github.com/explainable-ecg-learning/ecg-data-repo); `500 Hz` polyphase-resampled → `100 Hz`, canonical leads) against independent **NeuroKit2 500 Hz DWT** delineation (`n = 997` Georgia vs. `n = 499` PTB-XL Fold-10 baseline) and cardiologist **SNOMED-CT** labels:

| Model (`n=1`, seed 42) | NK2 `QRS / P / T` F1 (`±150 ms`) | PTB-XL `QRS / P / T` Ceiling | HR MAE ↓ | Canon. Cycle ↑ | Bnd/Int σ ↑ | `LBBB` QRS AUROC | `IAVB` PR AUROC | 4-Class Path AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dense_cem_s42`** | **`0.969 / 0.948 / 0.805`** | `0.962 / 0.939 / 0.861` | **`3.51 bpm`** | **`99.35%`** | **`2.00×`** | `0.967` | **`0.903`** | **`0.8276`** |
| `dense_cbm_detached_s42` | `0.967 / 0.942 / 0.800` | `0.961 / 0.935 / 0.858` | `3.53 bpm` | `98.85%` | `1.60×` | **`0.986`** | `0.872` | `0.8149` |
| `dense_cbm_joint_s42` | `0.967 / 0.944 / 0.805` | `0.960 / 0.937 / 0.861` | `3.52 bpm` | `99.07%` | `1.67×` | `0.974` | `0.886` | `0.8214` |
| `dense_multitask_s42` | `0.967 / 0.944 / 0.803` | `0.961 / 0.935 / 0.860` | `3.51 bpm` | `99.05%` | `1.66×` | `0.983` | `0.884` | `0.8258` |
| `dense_blackbox_s42` | — | — | — | — | — | — | — | `0.8257` |

![Zero-Shot External Validation on Georgia 12-Lead ECG](assets/external_georgia_segmentation.png)
*Top 3 panels: 4.0 s Lead-II zooms from unseen Georgia ECGs (`NSR`, `RBBB|AF`, `LBBB`) showing zero-shot `DenseCBM (Detached)` wave bands, NeuroKit2 fiducials, and `DenseCEM` boundary uncertainty `σ(t)`. Bottom: PTB-XL vs. Georgia NK2 peak F1 and clinical interval separation across all `8,770` clean Georgia recordings.*

- **Segmentation generalizes zero-shot without QRS/P degradation**: Zero-shot `QRS` (`0.967–0.969` F1, `8.4–8.7 ms` MAE) and non-AF `P` (`0.942–0.948` F1) match or slightly exceed the in-domain PTB-XL Fold-10 baseline, with `98.85%–99.35%` valid cardiac-cycle transition ordering, `3.5 bpm` HR MAE (`0.18 bpm` median error, `r = 0.811`), and `96.4%–97.0%` pairwise agreement across all `8.77M` Georgia timestamps.
- **Zero-shot wave spans recover textbook clinical electrophysiology**: Across all `8,770` clean Georgia records, predicted `QRS` widens from `120 ms` (`NSR`) to `150 ms` (`LBBB`, **AUROC `0.986`**) and `140 ms` (`RBBB`, `0.927`); predicted `PR` shifts from `160 ms` to `220 ms` in 1st-degree AV block (`IAVB`, **AUROC `0.903`**); and `QT` shifts from `400 ms` to `440 ms` in `LQT` (`0.760`).
- **Pathology & window-level transfer**: Zero-shot 4-class pathology transfer (`NORM, STTC, CD, HYP`; excluding `MI` where pure SNOMED `MI` has only `n=6` positives in Georgia) reaches **`0.8276` AUROC** with `DenseCEM` (slightly ahead of `DenseBlackBox` at `0.8257`). Across **3 seeds (`s42, s43, s44`)** on all `8,770` clean Georgia ECGs, zero-shot variance remains tight:
  - `DenseCEM` (`n=3`): 4-class Path AUROC `0.8286 ± 0.0099` (`NORM 0.8767 ± 0.0092`, `STTC 0.8334 ± 0.0201`, `CD 0.9127 ± 0.0034`, `HYP 0.6916 ± 0.0148`), Canon. Cycle `99.39 ± 0.05%`, `LBBB` `0.979 ± 0.012`, `IAVB` `0.893 ± 0.024`.
  - `DenseCBM (Detached)` (`n=3`): 4-class Path AUROC `0.8146 ± 0.0014` (`NORM 0.8699 ± 0.0002`, `STTC 0.8416 ± 0.0009`, `CD 0.8879 ± 0.0045`, `HYP 0.6588 ± 0.0013`), Canon. Cycle `98.84 ± 0.02%`, `LBBB` `0.986 ± 0.001`, `IAVB` `0.871 ± 0.006`.
  - `DenseCBM (Joint)` (`n=3`): `0.8261 ± 0.0040` | `DenseMultiTask` (`n=3`): `0.8304 ± 0.0040` | `DenseBlackBox` (`n=3`): `0.8263 ± 0.0007`.
  - At `500 Hz` (`3,217` windows across `200` Georgia records), `cbm_softseg_masked` and `cem_softseg` reach `0.9797` and `0.9813` shared concept Macro-F1 (`0.8632` and `0.8729` heartbeat completeness AUROC).

### 2d. Learned Concept Encoder vs. NeuroKit2 Delineation Methods & Uncertainty Advantage
Why train a learned 12-lead dense encoder instead of plugging in a deterministic signal-processing library? Evaluated across **300 stratified PTB-XL Test Fold 10 records** (`AF=86, BBB=107, STT/MI/HYP=154, NORM=76`) against Zenodo 7610236 reference wave centers (`experiments/audit_nk2_failures.py`):

| Method / Model | Crash / Fail Rate | `QRS` F1 (`±150ms`) | `P` F1 (`±150ms`, non-AF) | `T` F1 (`±150ms`) | `T` MAE (ms) |
|---|---:|---:|---:|---:|---:|
| **`DenseCBM (Detached, s42)`** | **0.0%** | **0.996** | **0.972** | **0.975** | **4.5 ms** |
| **`DenseCEM (s42)`** | **0.0%** | **0.994** | **0.967** | **0.974** | **5.9 ms** |
| `NeuroKit2 dwt` | 0.3% | 0.956 | 0.922 | 0.817 | 43.7 ms |
| `NeuroKit2 cwt` | 0.3% | 0.956 | 0.771 | 0.770 | 34.3 ms |
| `NeuroKit2 peak` | 0.3% | 0.956 | 0.912 | 0.866 | 36.0 ms |
| `NeuroKit2 prominence` | 0.0% | 0.956 | 0.921 | 0.851 | 33.2 ms |
| `NeuroKit2 dwt` *(multi-lead best of I/II/V2/V5)* | 0.0% | 0.963 | 0.930 | 0.840 | 45.0 ms |

![NeuroKit2 Multi-Method Failure Cases vs. Dense Encoder](assets/nk2_failure_cases.png)
*PTB-XL Fold-10 failure audit (`experiments/audit_nk2_failures.py`): `#3582` (`IMI, ASMI, CRBBB, ABQRS`, where NK2 `dwt/cwt/peak` crash and `prominence` scores `0.174` T-F1 vs. our `1.000`), `#18121` (`IRBBB, STD_, SR`), `#15180` (`IMI, ABQRS, AFIB`), and high-`σ(t)` triage `#16920` (`CLBBB, STACH`).*

- **Concrete library failure cases & fairness controls**: Across the 300 Fold-10 records (counting crashed NK2 records as false negatives), we found **13 T-wave failures** (`T` F1 `≥0.85` for our encoder vs. `≤0.50` NK2 mean, e.g. `#3582` where `dwt`/`cwt`/`peak` crash with `ValueError`, `#18916` `CLBBB` inverted T-waves `0.00–0.46` vs. `1.000`), **3 non-AF P-wave failures** (`#18121`, `#16239`), and **5 QRS/BBB or crash cases** (`#18121` `IRBBB` where NK2 misses R-peaks `QRS=0.000` vs. `1.000`). Even under **Lead-II-only Zenodo GT** (`collapse_soft_seg_targets(..., lead_idx=1)`), `DenseCBM (Detached)` / `DenseCEM` achieve `0.993 / 0.991` (`QRS`), `0.954 / 0.950` (`P`), `0.958 / 0.957` (`T`) vs. `0.952 / 0.903 / 0.777` (`NK2 dwt` Lead II) and `0.961 / 0.912 / 0.796` (`NK2 dwt` multi-lead)—while teacher-independent checks (NK2 crashes, canonical cycle rates, and Georgia `LBBB`/`IAVB` AUROCs) avoid Zenodo distillation bias (e.g., Zenodo/our models emit ~17.0–17.2 P-masks/AFIB record vs. 10.9–14.0 in NK2).
- **Calibrated uncertainty `σ(t)` & expert-review triage**: Unlike deterministic NeuroKit2 methods, `DenseCEM` outputs per-timestamp `σ(t)` (`Seg Err-Det AUROC = 0.8558` on the 300-record audit, `1.86×` higher `σ(t)` on segmentation mismatches and **`1.29×` higher `σ(t)`** where our encoder disagrees with NeuroKit2 `dwt`). High-`σ(t)` triage surfaces these T-wave and atrial/P-wave ambiguities (`#16920`, `#20966`, `#449`) for clinical expert review (`experiments/results/nk2_failure_audit.json`).

### 2e. Unclean / Noisy PTB-XL Quality-Tier Robustness (All 2,198 Fold-10 Records)
Evaluated across **all 2,198 PTB-XL Test Fold 10 records** stratified by audited quality severity tier and artifact flags (`ecg-data-repo/ptbxl/quality/error_labels.csv`) using `experiments/audit_ptbxl_noisy.py`:

| Quality Tier / Artifact Subset (`n`) | `DenseCBM (Det.)` F1 | `DenseCEM` F1 | `NK2 DWT` F1 (Fail) | `NK2 Peak` F1 | `NK2 Prom.` F1 | `NK2 CWT` F1 | `DenseCBM` vs. Best NK2 (W/T/L) | `DenseCEM` `σ̄(t)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_clean` (`1,296`) | **0.990** | 0.989 | 0.924 (`0.0%`) | 0.933 | 0.938 | 0.858 | `867 / 426 / 3` | `0.0155` |
| `1_minor_warning` (`526`) | **0.984** | 0.982 | 0.905 (`0.0%`) | 0.916 | 0.927 | 0.835 | `348 / 177 / 1` | `0.0171` |
| `2_moderate_anomaly` (`281`) | **0.971** | 0.967 | 0.882 (`0.7%`) | 0.899 | 0.888 | 0.827 | `211 / 68 / 2` | `0.0206` |
| **`3_severe_error` (`95`)** | **0.968** | 0.963 | 0.850 (`2.1%`) | 0.869 | 0.865 | 0.795 | **`71 / 24 / 0`** | `0.0201` |
| `err_art_static_noise` (`316`) | **0.976** | 0.973 | 0.895 (`0.0%`) | 0.911 | 0.917 | 0.844 | `211 / 105 / 0` | `0.0177` |
| `err_art_baseline_drift` (`236`) | **0.979** | 0.978 | 0.906 (`0.0%`) | 0.919 | 0.920 | 0.835 | `157 / 78 / 1` | `0.0170` |
| `err_art_burst_noise` (`40`) | **0.960** | 0.957 | 0.883 (`0.0%`) | 0.906 | 0.910 | 0.839 | `28 / 12 / 0` | `0.0180` |
| `err_art_pacemaker` (`29`) | **0.940** | 0.931 | 0.712 (`6.9%`) | 0.741 | 0.752 | 0.579 | **`27 / 2 / 0`** | `0.0297` |
| `err_seg_high_uncertainty` (`131`) | **0.946** | 0.939 | 0.786 (`3.1%`) | 0.815 | 0.792 | 0.724 | **`117 / 14 / 0`** | `0.0283` |

![Unclean PTB-XL Quality-Tier Robustness](assets/ptbxl_noisy_comparison.png)
*Top: Macro 3-wave F1 (`±150 ms`, crash-penalized) across quality tiers (`0_clean → 3_severe_error`), artifact subtypes, and `DenseCEM` `σ(t)` escalation. Bottom: Distinct noisy/severe-error Fold-10 waveforms (`#38` burst noise, `#8263` pacemaker where all 4 NK2 methods crash vs. our `1.00`, and `#1456` `3_severe_error` `ISC_` where NK2 misses T-waves).*

- **Zero head-to-head losses against NK2 `dwt` across all 2,198 records (`1,705 wins / 493 ties / 0 losses`)**, and **`1,497 wins / 695 ties / 6 losses`** (`0.27%`) even against per-record **best-of-4** NeuroKit2 (`0` noisy/unclean records where NK2 outperforms `DenseCBM` by `≥0.15`). Under `3_severe_error` (`n=95`), `DenseCBM` degrades by only `−0.022` (`0.990 → 0.968`, `99.1%` canonical cycle rate) vs. `−0.074` for NK2 `dwt` (`0.924 → 0.850`, `2.1%` crash rate), and on `pacemaker` (`n=29`) reaches `0.940` vs. `0.579–0.752` (`6.9%` NK2 crash rate). `DenseCEM` `σ(t)` reliably flags `err_seg_high_uncertainty` (`AUROC = 0.980`).

### 3. Record-Level 5-Class PTB-XL Pathology (`src/pathology.py`, 20 clinical concepts)

| Model | Macro-AUROC (`NORM / MI / STTC / CD / HYP`) | Concept R² | Intervened Macro-AUROC |
|---|---:|---:|---:|
| `pathology_blackbox` | 0.9110 (`0.944 / 0.924 / 0.933 / 0.919 / 0.835`) | — | — |
| `pathology_cbm` (joint) | 0.8998 (`0.943 / 0.907 / 0.926 / 0.907 / 0.815`) | 0.180 | 0.7139 |
| `pathology_cbm_detached` (stop-grad) | 0.8062 `[0.795, 0.818]` (`0.871 / 0.788 / 0.847 / 0.802 / 0.722`) | **0.480** | 0.7741 |
| **`pathology_cem`** | **0.9171** (`0.947 / 0.926 / 0.936 / 0.928 / 0.848`) | 0.435 | **0.9193** |

---

## Quickstart

### 1. Setup & Unit Tests

```bash
python3 -m venv .venv_new
source .venv_new/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Verify all model families, losses, interventions, OIS, and dense U-Net pipelines
python -m unittest -v tests/test_pipeline.py
```

Configure `data.data_dir` (containing `ptb-xl/`, `concepts.parquet`, and `ptbxl_segmentations_8bit.zip`) and default model paths in [config.yaml](config.yaml).

### 2. Re-running Experiments (`experiments/`) & Training

All reproducible experiment suites live under [experiments/](experiments/) — trained checkpoints are saved under [models/](models/) and aggregated evaluation artifacts under [experiments/results/](experiments/results/):

```bash
# Preview all experiment commands without executing
bash experiments/run_all.sh --dry-run

# Re-run a full suite (dual-GPU parallel where supported)
bash experiments/run_all.sh --only window_softseg --gpu0 0 --gpu1 1   # Zenodo SoftSeg CBM & CEM + 4-way benchmark
bash experiments/run_all.sh --only dense          --gpu0 0 --gpu1 1   # 100 Hz 1D U-Net Dense CBM & Dense CEM
bash experiments/run_all.sh --only paper          --gpu0 0 --gpu1 1   # Full 3-seed baselines, ablations & leakage fixes
bash experiments/run_all.sh --only pathology      --gpu0 0            # 5-class PTB-XL pathology (CBM/CEM/BlackBox)
bash experiments/run_all.sh --only neurokit       --gpu0 0            # NeuroKit2 beat-centred CBM/CEM baselines
bash experiments/run_all.sh --only ablation       --gpu0 0            # Architecture & HP ablation suite

# Re-aggregate metrics from existing checkpoints in models/ → experiments/results/summary.{json,md}
python3 experiments/collect_results.py

# Or run single training / evaluation commands directly
bash experiments/run_train.sh --run-dir models/cem_run --set model.type=cem
bash experiments/run_eval.sh  --run-dir models/cem_softseg --split test --interventions --uncertainty --faithfulness
```

### 3. Inference Showcase Notebook

Open [cbm_inference.ipynb](cbm_inference.ipynb) for an executed, end-to-end visual walkthrough structured around the Segmentation-first storyline:
- **Section 1 — Benchmarks & Predictor Ablation**: 3-seed Fold-10 dense metrics, per-pathology variance (`NORM, MI, STTC, CD, HYP`), linear vs. non-linear dense task head ablation (`--task-head linear`), and secondary window-level baselines
- **Section 2 — Primary Per-Timestamp Dense Soft-Segmentation (`100 Hz`)**: `DenseSoftSegCEM` vs. `DenseSoftSegCBM (Detached)` across all 6 simplex concepts including `TP (Blank / BG)`, aleatoric + epistemic boundary uncertainty `σ(t)`, clinical interval extraction (`PR / QRS / QT / HR`), and live mutually-exclusive interventions (`Apply GT Masks`, `Ablate ST → 0`, `Force TP (Blank/BG) → 1`)
- **Section 3 — Dense Encoder vs. NeuroKit2 (`dwt`/`cwt`/`peak`/`prominence`) & Unclean/Noisy PTB-XL Robustness**: multi-method failure cases (`#3582`, `#18916`, `#8263`) and 2,198-record severity-tier comparison (`0_clean` → `3_severe_error`)
- **Section 4 — Zero-Shot Georgia 12-Lead OOD Showcase**: 3-seed variance and curated `NSR` / `AF+RBBB` / `LBBB` clinical zooms
- **Sections 5–6 — Challenging Clinical ECGs (`AFIB`, `BBB`, `MI`) & Secondary Window-Level Baseline**: side-by-side Dense CEM vs. Window CEM comparison, `cbm_softseg_masked` (`U`-wave masked) counterfactual overrides, and Fold-10 intervention curves

### 4. Interactive Web Explorer (Local, Docker & Vercel)

```bash
# Run locally (defaults to 127.0.0.1:8040 for SSH port forwarding)
./explorer/run.sh 8040 127.0.0.1

# Or via Docker Compose (CPU)
cd explorer
cp .env.example .env   # adjust ECG_DATA_DIR / EXPLORER_PORT if needed
docker compose up --build

# Or via Docker Compose with NVIDIA GPU acceleration
cd explorer
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build

# Or preview/deploy zero-cold-start static Vercel bundle (explorer/vercel/, 30 curated ECGs)
CUDA_VISIBLE_DEVICES=0 python explorer/build_vercel.py
python3 -m http.server 8041 --directory explorer/vercel

# Or convert & import your own NumPy ECG arrays (.npy / .npz / folder) into the Explorer
.venv_new/bin/python explorer/convert_numpy.py path/to/ecgs.npz --dataset-id my_cohort --dataset-label "My Cohort" --fs 500
```

The Explorer (`http://127.0.0.1:8040`) mirrors the **two-stage xAI presentation storyline** (`Intro & CBM vs. CEM → Stage 1: Heartbeat Completeness → Stage 2: 10 ms Mutually Exclusive Concept Segmentation + 5 Pathologies & NeuroKit2 Advantage`), featuring a dataset switcher (**PTB-XL** ↔ **Georgia 12-Lead OOD**), guided NeuroKit2 failure showcases (`#3582`, `#18916`, `#8263`, `#38`), live model comparison, and strict JSON validation:
- **Hero & Act 00 (`#act-intro` — Visual Introduction)**: Two-stage Cover diagram (`Raw 12-Lead ECG → Stage 1 Window Completeness ↓ Stage 2 10 ms Δ⁶ Simplex + σ(t) → Auditable Predictions`), guided story-question jump chips (`CBM vs. CEM?`, `Stage 1`, `Stage 2`, `Why not NeuroKit2?`), and a 3-tab visual introduction card mirroring Presentation Slides 2–5 (**1. Clinical ECG Cycle** canonical `P–PQ–QRS–ST–T–TP` SVG, **2. CBM vs. CEM** scalar `p_k` vs. dual `16-D` embedding diagrams, and **3. Motivation, Gap & `RQ1`–`RQ4`** jump cards).
- **Stage 1 — Founding Task: Window Heartbeat Completeness (`500 Hz` · `1.0 s` Slider, Acts 01–02)**:
  - **Acts 01–02 (`#signal-section`, `#pipeline-section`)**: Headline Stage-1 KPI strip (`95.7% Acc · 0.992 AUROC`, `OIS 0.126 → 0.089` U-masked, and `Structural Ceiling → Stage 2`), interactive draggable `1.0 s` window box + **Window Slider** (`◀ / ▶`), inline 10-concept strip, Play/Pause sweep, timeline/heatmap tabs, linear-head `±1σ` concept interventions (`Auto → 1 → 0`), and global concept-to-task weights.
- **Stage 2 — Primary Paradigm: Per-Timestamp `Δ⁶` Wave Segmentation (`100 Hz`) & NeuroKit2 Comparison (Acts 03–08)**:
  - **Act 03 (`#act-segment`)**: 100 Hz dense wave-segmentation canvas (`DenseCEM`, `DenseCBM`, `Zenodo GT`) including live **`NeuroKit2 DWT Peaks` / crash-alert overlay** (`#seg-show-nk2` & `#seg-nk2-status`), toggleable **`Blank/BG (TP)`** inter-beat background curve/shading and live `Σ=1.00` simplex readout, synchronized boundary uncertainty strip `σ(t)`, and predicted `PR / QRS / QT / HR` intervals.
  - **Act 04 (`#dense-seg-section`)**: 3-way pathology comparison (`DenseCEM`, `DenseCBM`, `DenseBlackBox`) with mutually exclusive wave-mask interventions (`Auto → Ablate 0 → Force 1` including `TP (BG)`, or `Apply GT Masks` on PTB-XL).
  - **Acts 05–08 (`#act-nk2`, `#act-external`, `#figures-section`, `#benchmark-section`)**: Dedicated **Why Learned 12-Lead CBM/CEM Beats NeuroKit2** act (`GET /nk2-audits`: clickable failure cards, `n=300` 4-method + Lead-II GT control table, and `n=2,198` noisy quality-tier robustness table), Zero-Shot Georgia 12-Lead (`8,770` clean ECGs) showcase, an **8-figure Gallery & Lightbox** (all 8 figures visible by default with Stage 1 / Stage 2 filters), full PTB-XL / Georgia benchmark & linear-ablation tables, and the 3-column **Practitioner Deployment Matrix** (`DenseCBM Detached`, `DenseCEM`, `NeuroKit2 DSP`) + honest Zenodo AFIB P-bias note.

---

## Project Structure

```
config.yaml              — Unified data, model (cbm/cem/blackbox), training & inference path config
cbm_inference.ipynb      — Executed visual showcase of CBM, CEM & Dense Soft-Seg models
docs/xai_presentation.html — Self-contained 14-slide figure-first HTML pitch presentation for xAI (Intro + CBM vs. CEM + Two-Stage Heartbeat Completeness → 10 ms Dense Seg + 5 Pathologies, all 8 PNGs, Print-to-PDF)
docs/xai_presentation.pdf  — Native 16:9 widescreen 14-page PDF pitch presentation for xAI (Intro + CBM vs. CEM + Two-Stage Heartbeat Completeness → 10 ms Dense Seg + 5 Pathologies)
assets/                  — Showcase figures embedded in README.md
data/                    — Local data directory (.gitkeep tracked; raw datasets gitignored)
models/                  — Trained model checkpoints & run logs (.gitkeep tracked; checkpoints gitignored)
experiments/
  README.md              — Experiment suite documentation
  run_all.sh             — Master orchestrator for all experiment suites (--only / --dry-run)
  run_train.sh           — Train → evaluate (interventions + uncertainty + faithfulness) → visualise
  run_eval.sh            — Standalone evaluation CLI wrapper
  run_ablation.sh        — Architecture (CBM, CEM, Black-Box, Sequential, Independent) + HP ablations
  run_window_neurokit.sh — NeuroKit2 beat-centred CBM / CEM baselines
  run_window_softseg.sh  — Zenodo 7610236 dense sliding-window CBM / CEM + 4-way benchmark
  run_dense_softseg.sh   — Per-timestamp 1D U-Net DenseSoftSegCBM & DenseSoftSegCEM (100 Hz)
  run_dense_paper_suite.sh — Full 3-seed baselines, ablations (fiducial24/RandInt/hetero) & leakage fixes
  run_pathology.sh       — Record-level 5-class PTB-XL pathology (CBM / CEM / Black-Box)
  eval_external_georgia.py — Zero-shot external evaluation on Georgia 12-Lead ECG (ecg-data-repo)
  plot_external_georgia.py — Editorial waveform + OOD benchmark figure generator (assets/external_georgia_segmentation.png)
  audit_nk2_failures.py    — Fold-10 multi-method NeuroKit2 (`dwt`/`cwt`/`peak`/`prominence`) failure & `σ(t)` triage audit
  audit_ptbxl_noisy.py     — Full Fold-10 (`2,198` records) unclean / noisy quality-tier audit vs. NeuroKit2
  collect_results.py     — Aggregates single-run & multi-seed metrics into experiments/results/summary.{json,md}
  results/               — Saved experiment outputs & summary.{json,md} (.gitkeep tracked)
src/
  utils.py               — Shared deterministic seeding & record-level bootstrap 95% CIs
  data.py                — PTBXLDataset, HeartbeatDataset, config-fingerprinted caching, NeuroKit2 & soft_seg builders
  external_data.py       — External 12-lead ECG loader (Georgia ECG), lead alignment, SNOMED mapping & interval extractor
  models.py              — TemporalEncoder, CBMWithUncertainty, CEMWithUncertainty, BlackBoxWithUncertainty
  losses.py              — CombinedCBMLoss (task + variance-regularised heteroscedastic BCE + consistency)
  evaluate.py            — Masked concept metrics, ECE/Brier, interventions, uncertainty, faithfulness & OIS
  train.py               — Joint / sequential / independent training loop & CLI
  visualize.py           — Post-hoc diagnostics, confusion matrices, uncertainty & intervention plots
  soft_seg.py            — Thread-safe Zenodo 7610236 zip reader & cross-delineator benchmark
  dense_seg.py           — Per-timestamp 1D U-Net DenseSoftSegCBM & DenseSoftSegCEM (100 Hz, BF16/TF32)
  pathology.py           — Downstream 5-class PTB-XL cardiac pathology CBM / CEM / Black-Box
explorer/
  app.py                 — FastAPI backend (/datasets, /records, /sweep, /infer, /dense-infer)
  index.html             — Minimal editorial D3 v7 UI
  static/                — Frontend JS (live + static Vercel adapter), CSS, and vendored D3 v7
  build_vercel.py        — Static CDN + exact linear head exporter for zero-cold-start Vercel hosting
  convert_numpy.py       — NumPy (.npy / .npz / dir) converter into pre-calculated Explorer bundles
  vercel/                — Deployable Vercel root directory (vercel.json, static UI + 30 curated ECG bundles)
  run.sh                 — Local Uvicorn launch script (defaults to 127.0.0.1:8040)
  Dockerfile             — Self-contained Explorer container image (BuildKit context: repo root)
  Dockerfile.dockerignore
  docker-compose.yml / docker-compose.gpu.yml / .env.example
  requirements-explorer.txt
tests/
  test_pipeline.py       — Unit & smoke tests for CBM, CEM, Black-Box, Pathology & Dense Soft-Seg models
```

---

## Related Repositories

| Repository | Focus | Explorer Port |
|---|---|---|
| [`explainable-ecg-learning/ecg-data-repo`](https://github.com/explainable-ecg-learning/ecg-data-repo) | Harmonized PTB-XL, Zenodo 7610236, Georgia, Chapman-Shaoxing & CODE-15% datasets and quality audits | — |
| [`explainable-ecg-learning/ecg-heartbeat-cbm`](https://github.com/explainable-ecg-learning/ecg-heartbeat-cbm) *(this repo)* | Per-timestamp 100 Hz soft-segmentation & window heartbeat completeness CBM/CEM | `8040` |
| [`explainable-ecg-learning/ecg-age-sex-cbm`](https://github.com/explainable-ecg-learning/ecg-age-sex-cbm) | 12-lead calibrated-mV ECG Age & Sex CBM/CEM (`100/500 Hz`, 38 concepts) | `8042` |
| [`explainable-ecg-learning/ecg-conditions-cbm`](https://github.com/explainable-ecg-learning/ecg-conditions-cbm) | Multi-label cardiac conditions (`superdiagnostic`/`subdiagnostic`/`rhythm`) CBM/CEM (`100/500 Hz`, 12–87 concepts) | `8044` |

---

## References

- **PTB-XL Dataset**: Wagner et al., *PTB-XL, a large publicly available electrocardiography dataset*, Scientific Data (2020).
- **PTB-XL Soft Segmentations**: Wagner, Mehari et al., [Zenodo 7610236](https://zenodo.org/records/7610236) (U-Net distilled from [KIT-IBT/ECGdeli](https://github.com/KIT-IBT/ECGdeli)).
- **PTB-XL Data Exploration & Audits**: [explainable-ecg-learning/ecg-data-repo](https://github.com/explainable-ecg-learning/ecg-data-repo).
- **Concept Embedding Models**: Espinosa Zarlenga et al., *Concept Embedding Models: Beyond the Accuracy-Explainability Trade-Off*, NeurIPS (2022).
