"""
experiments/audit_nk2_failures.py — Benchmark our 100 Hz Dense Concept Encoders
(DenseCBM Detached & DenseCEM) against all 4 NeuroKit2 delineation methods
(`dwt`, `cwt`, `peak`, `prominence`) on unseen PTB-XL Test Fold 10 records.

Outputs:
  1. Per-method F1 (@50ms, @150ms), MAE, AFIB spurious-P hallucination rate,
     and crash/failure rates against Zenodo 7610236 reference wave centers.
  2. DenseCEM per-timestamp uncertainty σ(t) enrichment on segmentation errors
     and on NeuroKit2-vs-encoder disagreement regions (expert triage).
  3. Concrete exemplar ECG records where our learned encoder succeeds while
     NeuroKit2 methods fail, plus `assets/nk2_failure_cases.png`.

Usage:
  .venv_new/bin/python experiments/audit_nk2_failures.py \
      --n-records 300 --out-json experiments/results/nk2_failure_audit.json \
      --out-fig assets/nk2_failure_cases.png
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import math
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
import torch
import wfdb
import yaml
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import bandpass_filter, z_normalize
from dense_seg import build_dense_model, collapse_soft_seg_targets
from external_data import extract_wave_spans_and_intervals
from soft_seg import SoftSegArchive

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("audit_nk2")

NK2_METHODS: Tuple[str, ...] = ("dwt", "cwt", "peak", "prominence")

WAVE_COLORS = {
    "P":   "#4c8bf5",
    "PQ":  "#88b7d5",
    "QRS": "#d95f43",
    "ST":  "#f0a830",
    "T":   "#3ca675",
}


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats to None and numpy scalars to Python primitives."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _load_dense_model(run_name: str, device: str) -> torch.nn.Module:
    run_dir = REPO_ROOT / "models" / run_name
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = build_dense_model(cfg)
    state = torch.load(run_dir / "checkpoints" / "best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    return model


def _match_peaks_1to1(
    pred_centers: List[float],
    gt_peaks: List[float] | np.ndarray,
    tol_samples: float,
) -> Tuple[int, int, int, List[float]]:
    """Greedy closest-pair 1-to-1 matching in 100 Hz samples."""
    n_p = len(pred_centers)
    n_g = len(gt_peaks)
    if n_p == 0 or n_g == 0:
        return 0, n_p, n_g, []
    pairs = []
    for i, pc in enumerate(pred_centers):
        for j, gp in enumerate(gt_peaks):
            d = abs(float(pc) - float(gp))
            if d <= tol_samples:
                pairs.append((d, i, j))
    pairs.sort(key=lambda x: x[0])
    used_p, used_g = set(), set()
    errs_ms = []
    for d, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            errs_ms.append(d * 10.0)
    return len(errs_ms), n_p, n_g, errs_ms


def _f1_from_counts(tp: int, n_p: int, n_g: int) -> float:
    if n_p == 0 and n_g == 0:
        return 1.0
    if tp == 0 or n_p == 0 or n_g == 0:
        return 0.0
    prec = tp / n_p
    rec = tp / n_g
    return float((2.0 * prec * rec) / max(1e-8, prec + rec))


def _score_nk2_multilead_candidate(
    n_r: int,
    n_p: int,
    n_t: int,
    lead_name: str,
) -> Tuple[int, float, int, int]:
    """Score a candidate lead for multi-lead NK2 DWT delineation without favoring >25-beat burst noise."""
    is_plausible = 1 if 4 <= n_r <= 25 else 0
    cov = (min(n_t, n_r) + min(n_p, n_r)) / max(1.0, 2.0 * n_r)
    return (is_plausible, float(cov), min(int(n_r), 25), 1 if lead_name == "II" else 0)


def _delineate_nk2_worker(task: Tuple[int, str]) -> Dict[str, Any]:
    """Run ecg_peaks + all 4 nk.ecg_delineate methods on Lead II @ 500 Hz."""
    ecg_id, rec_500_path = task
    out: Dict[str, Any] = {"ecg_id": int(ecg_id), "r_peaks_ok": False, "methods": {}}
    try:
        raw, fields = wfdb.rdsamp(rec_500_path)
        fs = int(fields.get("fs", 500))
        sig_names = [str(s).upper() for s in fields.get("sig_name", [])]
        lead_idx = sig_names.index("II") if "II" in sig_names else 1
        lead2 = np.nan_to_num(raw[:, lead_idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        scale = 100.0 / float(fs)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cleaned = nk.ecg_clean(lead2, sampling_rate=fs)
            _, rinfo = nk.ecg_peaks(cleaned, sampling_rate=fs)
            r_peaks = np.array([int(p) for p in rinfo.get("ECG_R_Peaks", []) if p is not None and not np.isnan(p)], dtype=int)

        if len(r_peaks) < 3:
            for m in NK2_METHODS:
                out["methods"][m] = {"ok": False, "error": f"too_few_r_peaks ({len(r_peaks)})"}
            return out

        out["r_peaks_ok"] = True
        r_100 = (r_peaks.astype(np.float32) * scale).tolist()

        def _pts(vals) -> List[float]:
            if vals is None:
                return []
            return [float(v) * scale for v in vals if v is not None and not np.isnan(v)]

        def _mask_from_bounds(onsets, offsets, center_pts) -> List[int]:
            mask = np.zeros(1000, dtype=bool)
            if onsets is not None and offsets is not None:
                for a, b in zip(onsets, offsets):
                    if a is None or b is None or np.isnan(a) or np.isnan(b):
                        continue
                    ia = max(0, int(round(float(a) * scale)))
                    ib = min(1000, int(round(float(b) * scale)) + 1)
                    if ib > ia:
                        mask[ia:ib] = True
            if not mask.any() and center_pts:
                for c in center_pts:
                    ic = int(round(c))
                    mask[max(0, ic - 3):min(1000, ic + 4)] = True
            return np.where(mask)[0].tolist()

        for m in NK2_METHODS:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _, waves = nk.ecg_delineate(cleaned, r_peaks, sampling_rate=fs, method=m)
                p_pts = _pts(waves.get("ECG_P_Peaks"))
                t_pts = _pts(waves.get("ECG_T_Peaks"))
                q_pts = _pts(waves.get("ECG_Q_Peaks"))
                s_pts = _pts(waves.get("ECG_S_Peaks"))

                # QRS bounds: prefer R_Onsets/Offsets if present, else Q..S, else R ± 40 ms
                qrs_on = waves.get("ECG_R_Onsets")
                qrs_off = waves.get("ECG_R_Offsets")
                raw_q = waves.get("ECG_Q_Peaks")
                raw_s = waves.get("ECG_S_Peaks")
                if qrs_on is not None and qrs_off is not None:
                    qrs_idx = _mask_from_bounds(qrs_on, qrs_off, r_100)
                elif raw_q is not None and raw_s is not None:
                    qrs_idx = _mask_from_bounds(raw_q, raw_s, r_100)
                else:
                    qrs_idx = _mask_from_bounds(None, None, r_100)

                p_idx = _mask_from_bounds(waves.get("ECG_P_Onsets"), waves.get("ECG_P_Offsets"), p_pts)
                t_idx = _mask_from_bounds(waves.get("ECG_T_Onsets"), waves.get("ECG_T_Offsets"), t_pts)

                out["methods"][m] = {
                    "ok": True,
                    "P": p_pts,
                    "QRS": r_100,
                    "T": t_pts,
                    "p_mask_idx": p_idx,
                    "qrs_mask_idx": qrs_idx,
                    "t_mask_idx": t_idx,
                }
            except Exception as exc:
                out["methods"][m] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:120]}"}

        # Multi-lead NK2 DWT control across 4 canonical leads (I, II, V2, V5):
        # pick the lead yielding the highest plausible beat coverage without burst inflation.
        best_ml: Dict[str, Any] = {"ok": False, "error": "no_valid_lead", "lead": None}
        best_score: Tuple[int, float, int, int] = (-1, -1.0, -1, -1)
        for cname in ("II", "I", "V2", "V5"):
            if cname not in sig_names:
                continue
            li = sig_names.index(cname)
            sig_l = np.nan_to_num(raw[:, li].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cl_l = nk.ecg_clean(sig_l, sampling_rate=fs)
                    _, ri_l = nk.ecg_peaks(cl_l, sampling_rate=fs)
                    rp_l = np.array([int(p) for p in ri_l.get("ECG_R_Peaks", []) if p is not None and not np.isnan(p)], dtype=int)
                    if len(rp_l) < 3:
                        continue
                    _, wv_l = nk.ecg_delineate(cl_l, rp_l, sampling_rate=fs, method="dwt")
                p_l = _pts(wv_l.get("ECG_P_Peaks"))
                t_l = _pts(wv_l.get("ECG_T_Peaks"))
                r_l = (rp_l.astype(np.float32) * scale).tolist()
                sc = _score_nk2_multilead_candidate(len(r_l), len(p_l), len(t_l), cname)
                if sc > best_score:
                    best_score = sc
                    best_ml = {"ok": True, "lead": cname, "P": p_l, "QRS": r_l, "T": t_l}
            except Exception:
                continue
        out["dwt_multilead"] = best_ml
        return out
    except Exception as exc:
        for m in NK2_METHODS:
            out["methods"][m] = {"ok": False, "error": f"load_fail: {type(exc).__name__}: {str(exc)[:100]}"}
        out["dwt_multilead"] = {"ok": False, "error": f"load_fail: {type(exc).__name__}"}
        return out


def _select_stratified_fold10(
    meta: pd.DataFrame,
    archive: SoftSegArchive,
    n_records: int,
    seed: int,
) -> pd.DataFrame:
    f10 = meta[meta["strat_fold"] == 10].copy()
    f10 = f10[[int(i) in archive for i in f10.index]].copy()

    def _parse_codes(s: str) -> Dict[str, float]:
        try:
            return ast.literal_eval(s)
        except Exception:
            return {}

    f10["codes_dict"] = f10["scp_codes"].apply(_parse_codes)
    f10["is_af"] = f10["codes_dict"].apply(lambda d: any(k in d for k in ("AFIB", "AFLT")))
    f10["is_bbb"] = f10["codes_dict"].apply(lambda d: any(k in d for k in ("CLBBB", "CRBBB", "ILBBB", "IRBBB", "IVCD", "1AVB")))
    f10["is_stt"] = f10["codes_dict"].apply(lambda d: any(k in d for k in ("STTC", "NST_", "NDT", "INVT", "AMI", "IMI", "ASMI", "LVH", "ISC_")))
    f10["is_norm"] = f10["codes_dict"].apply(lambda d: ("NORM" in d and len(d) <= 2))

    rng = np.random.default_rng(seed)
    chosen: List[int] = []
    quota = max(1, n_records // 4)
    for col in ("is_af", "is_bbb", "is_stt", "is_norm"):
        pool = [int(i) for i in f10[f10[col]].index if i not in chosen]
        rng.shuffle(pool)
        chosen.extend(pool[: min(quota, len(pool))])

    if len(chosen) < n_records:
        rem = [int(i) for i in f10.index if i not in chosen]
        rng.shuffle(rem)
        chosen.extend(rem[: n_records - len(chosen)])

    return f10.loc[chosen[:n_records]].copy()


def _aggregate_delineator_stats(
    per_rec_entries: List[Dict[str, Any]],
    key: str,
    is_method_nk2: bool = False,
    nk2_dict_key: str = "nk2",
    gt_count_prefix: str = "gt_",
) -> Dict[str, Any]:
    n_tot = len(per_rec_entries)
    n_ok = 0
    afib_p_counts: List[int] = []
    res: Dict[str, Any] = {}

    gt_key_map = {
        "QRS": f"{gt_count_prefix}qrs_count",
        "P":   f"{gt_count_prefix}p_count",
        "T":   f"{gt_count_prefix}t_count",
    }

    for wname in ("QRS", "P", "T"):
        w_dict: Dict[str, Any] = {}
        for tol_ms in (50, 150):
            tp_sum = np_sum = ng_sum = 0
            errs_all: List[float] = []
            rec_f1s: List[float] = []
            for rec in per_rec_entries:
                if wname == "P" and rec["is_af"]:
                    continue
                m_entry = rec[nk2_dict_key][key] if is_method_nk2 else rec["models" if nk2_dict_key == "nk2" else nk2_dict_key][key]
                if not m_entry.get("ok", True):
                    # Crashed records count honestly as false negatives against GT waves
                    ng_sum += int(rec[gt_key_map[wname]])
                    rec_f1s.append(0.0)
                    continue
                w_m = m_entry["waves"][wname][f"tol_{tol_ms}ms"]
                tp_sum += w_m["tp"]
                np_sum += w_m["pred_total"]
                ng_sum += w_m["gt_total"]
                errs_all.extend(w_m["errs_ms"])
                rec_f1s.append(w_m["f1"])
            w_dict[f"tol_{tol_ms}ms"] = {
                "micro_f1": _f1_from_counts(tp_sum, np_sum, ng_sum),
                "precision": float(tp_sum / max(1, np_sum)),
                "recall": float(tp_sum / max(1, ng_sum)),
                "mean_rec_f1": float(np.mean(rec_f1s)) if rec_f1s else 0.0,
                "mae_ms": float(np.mean(errs_all)) if errs_all else None,
                "tp": int(tp_sum),
                "pred_total": int(np_sum),
                "gt_total": int(ng_sum),
            }
        res[wname] = w_dict

    for rec in per_rec_entries:
        m_entry = rec[nk2_dict_key][key] if is_method_nk2 else rec["models" if nk2_dict_key == "nk2" else nk2_dict_key][key]
        if m_entry.get("ok", True):
            n_ok += 1
            if rec["is_af"]:
                afib_p_counts.append(int(m_entry["n_p_pred"]))

    res["n_total"] = int(n_tot)
    res["n_ok"] = int(n_ok)
    res["failure_rate"] = float(1.0 - n_ok / max(1, n_tot))
    res["afib_mean_spurious_p"] = float(np.mean(afib_p_counts)) if afib_p_counts else None
    return res


def _plot_failure_cases(
    cases: List[Tuple[str, str, str, Dict[str, Any]]],
    signals_100: Dict[int, np.ndarray],
    gt_cls_map: Dict[int, np.ndarray],
    cbm_cls_map: Dict[int, np.ndarray],
    cem_cls_map: Dict[int, np.ndarray],
    cem_std_map: Dict[int, np.ndarray],
    nk2_raw_map: Dict[int, Dict[str, Any]],
    out_fig: Path,
) -> None:
    plt.rcParams.update({
        "figure.dpi":        150,
        "font.size":         8.8,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.edgecolor":    "#cfcfcf",
        "axes.grid":         True,
        "grid.color":        "#e6e6e6",
        "grid.linestyle":    "--",
        "figure.facecolor":  "#ffffff",
        "axes.facecolor":    "#ffffff",
    })

    n_panels = len(cases)
    fig = plt.figure(figsize=(15.0, 2.9 * n_panels + 1.0))
    outer = gridspec.GridSpec(n_panels, 1, hspace=0.44, top=0.90, bottom=0.06, left=0.06, right=0.97)
    fig.suptitle(
        "PTB-XL Fold 10: Learned 12-Lead Dense Encoder vs. NeuroKit2 Failure Cases & Uncertainty σ(t)",
        fontsize=13.0, fontweight="bold", y=0.965, color="#1a1a1a",
    )

    nk_styles = {
        "dwt":        ("o", "#1e5bbf", "NK2 DWT"),
        "cwt":        ("s", "#7c3aed", "NK2 CWT"),
        "peak":       ("^", "#b83b2a", "NK2 Peak"),
        "prominence": ("D", "#0f766e", "NK2 Prominence"),
    }

    for idx, (cat_title, subtitle, wave_focus, rec) in enumerate(cases):
        eid = rec["ecg_id"]
        sub_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[idx], height_ratios=[2.3, 1.0], hspace=0.08)
        ax_w = fig.add_subplot(sub_gs[0])
        ax_u = fig.add_subplot(sub_gs[1], sharex=ax_w)

        sig_l2 = signals_100[eid][1]  # canonical Lead II
        gt_cls = gt_cls_map[eid]
        cem_cls = cem_cls_map[eid]
        cbm_cls = cbm_cls_map[eid]
        cem_std = cem_std_map[eid]
        nk_rec = nk2_raw_map[eid]

        t_start, t_end = 100, 500
        t_sec = np.arange(t_start, t_end) / 100.0

        info_cbm = extract_wave_spans_and_intervals(cbm_cls, fs=100)
        for wname, wcol in WAVE_COLORS.items():
            for s, e, _ in info_cbm["spans"][wname]:
                if e <= t_start or s >= t_end:
                    continue
                ax_w.axvspan(max(s, t_start) / 100.0, min(e, t_end) / 100.0, color=wcol, alpha=0.22, lw=0)

        ax_w.plot(t_sec, sig_l2[t_start:t_end], color="#1f2933", lw=1.2, zorder=3)

        # Plot wave-specific NK2 markers matching the failure panel (or P/R/T on triage)
        y_lo, y_hi = np.percentile(sig_l2[t_start:t_end], [0.5, 99.5])
        pad_y = max(0.45, 0.25 * (y_hi - y_lo))
        y_top_band = y_hi + 0.55 * pad_y

        crashed_methods = [m for m in NK2_METHODS if not nk_rec["methods"].get(m, {}).get("ok")]
        if wave_focus == "ALL":
            dwt_raw = nk_rec["methods"].get("dwt", {})
            if dwt_raw.get("ok"):
                for w_key, mk, cl, row_off in (("P", "o", "#1e5bbf", 0), ("QRS", "^", "#b83b2a", 1), ("T", "s", "#227a52", 2)):
                    pts = np.array(dwt_raw.get(w_key, []), dtype=np.float32)
                    pts = pts[(pts >= t_start) & (pts < t_end)]
                    if len(pts):
                        y_pos = np.full_like(pts, y_top_band - row_off * (0.14 * pad_y))
                        ax_w.scatter(pts / 100.0, y_pos, marker=mk, s=22, color=cl, zorder=5, edgecolors="white", linewidths=0.4)
        else:
            for m_idx, m in enumerate(NK2_METHODS):
                m_raw = nk_rec["methods"].get(m, {})
                if not m_raw.get("ok"):
                    continue
                marker, col, _ = nk_styles[m]
                pts = np.array(m_raw.get(wave_focus, []), dtype=np.float32)
                pts = pts[(pts >= t_start) & (pts < t_end)]
                if len(pts):
                    y_pos = np.full_like(pts, y_top_band - m_idx * (0.14 * pad_y))
                    ax_w.scatter(pts / 100.0, y_pos, marker=marker, s=24, color=col, zorder=5, edgecolors="white", linewidths=0.4)

        if crashed_methods:
            ax_w.text(
                0.012, 0.92, f"NK2 crashed: {', '.join(crashed_methods)}",
                transform=ax_w.transAxes, fontsize=7.8, fontweight="bold", color="#991b1b",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#fee2e2", edgecolor="#fca5a5", alpha=0.92),
            )

        ax_w.set_ylim(y_lo - 0.5 * pad_y, y_hi + 0.9 * pad_y)
        ax_w.set_xlim(t_start / 100.0, (t_end - 1) / 100.0)
        ax_w.set_ylabel("Lead II (z)", fontsize=8.2)
        ax_w.set_title(f"{cat_title} — PTB-XL #{eid} ({rec['scp_summary']})", loc="left", fontsize=9.8, fontweight="bold", pad=5)
        ax_w.set_title(subtitle, loc="right", fontsize=8.4, fontweight="bold", color="#374151", pad=5)
        plt.setp(ax_w.get_xticklabels(), visible=False)

        if idx == 0:
            handles = [mpatches.Patch(color=c, alpha=0.38, label=w) for w, c in WAVE_COLORS.items()]
            handles.extend([
                plt.Line2D([0], [0], marker=mk, color="w", markerfacecolor=cl, markersize=5.5, label=lb)
                for (_, (mk, cl, lb)) in nk_styles.items()
            ])
            ax_w.legend(
                handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.24),
                ncol=9, frameon=False, fontsize=8.2, columnspacing=1.0, handletextpad=0.35,
            )

        # Uncertainty strip + error markers
        err_mask = (cem_cls[t_start:t_end] != gt_cls[t_start:t_end])
        u_seg = cem_std[t_start:t_end]
        ax_u.plot(t_sec, u_seg, color="#b83b2a", lw=1.1, label="DenseCEM σ(t)")
        ax_u.fill_between(t_sec, 0, u_seg, color="#b83b2a", alpha=0.14)
        if err_mask.any():
            ax_u.fill_between(t_sec, 0, np.max(u_seg) * 1.05, where=err_mask, color="#64748b", alpha=0.14, label="Seg mismatch vs Zenodo")
        ax_u.set_ylabel("σ(t)", fontsize=8.2)
        if idx == n_panels - 1:
            ax_u.set_xlabel("Time (s)", fontsize=9.0)
        if idx == 0:
            ax_u.legend(loc="upper right", frameon=False, fontsize=7.8, ncol=2)

    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    logger.info(f"Saved failure-case figure → {out_fig}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit NeuroKit2 multi-method failure cases vs Dense Encoder & σ(t)")
    parser.add_argument("--n-records", type=int, default=300, help="Number of Fold-10 records to audit")
    parser.add_argument("--seed", type=int, default=42, help="Stratified sampling seed")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=8, help="Process workers for NeuroKit2 delineation")
    parser.add_argument("--n-mc-epistemic", type=int, default=8, help="MC-Dropout passes for DenseCEM σ(t)")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "experiments" / "results" / "nk2_failure_audit.json")
    parser.add_argument("--out-fig", type=Path, default=REPO_ROOT / "assets" / "nk2_failure_cases.png")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text())
    data_dir = Path(cfg["data"]["data_dir"])
    ptb_dir = data_dir / cfg["data"]["data_path"]
    ss_path = data_dir / cfg["data"]["soft_seg_path"]

    meta = pd.read_csv(ptb_dir / "ptbxl_database.csv", index_col="ecg_id", dtype={"scp_codes": str})
    archive = SoftSegArchive(ss_path)
    sample_df = _select_stratified_fold10(meta, archive, args.n_records, args.seed)
    logger.info(
        f"Selected {len(sample_df)} Fold-10 records | "
        f"AF={int(sample_df['is_af'].sum())} BBB={int(sample_df['is_bbb'].sum())} "
        f"STT={int(sample_df['is_stt'].sum())} NORM={int(sample_df['is_norm'].sum())}"
    )

    # Load 100 Hz 12-lead signals + Zenodo reference wave6 masks (12-lead & Lead-II control)
    signals_100: Dict[int, np.ndarray] = {}
    gt_probs_map: Dict[int, np.ndarray] = {}
    gt_cls_map: Dict[int, np.ndarray] = {}
    gt_l2_cls_map: Dict[int, np.ndarray] = {}
    nk2_tasks: List[Tuple[int, str]] = []
    valid_ids: List[int] = []

    try:
        for ecg_id, row in sample_df.iterrows():
            eid = int(ecg_id)
            try:
                raw100, _ = wfdb.rdsamp(str(ptb_dir / str(row["filename_lr"])))
                sig = z_normalize(bandpass_filter(raw100.T.astype(np.float32), sampling_rate=100))
                if sig.shape != (12, 1000):
                    continue
                ss = archive.load(eid)
                gt_p = collapse_soft_seg_targets(ss, "wave6")
                gt_p_l2 = collapse_soft_seg_targets(ss, "wave6", lead_idx=1)
                signals_100[eid] = sig
                gt_probs_map[eid] = gt_p
                gt_cls_map[eid] = gt_p.argmax(axis=0).astype(np.uint8)
                gt_l2_cls_map[eid] = gt_p_l2.argmax(axis=0).astype(np.uint8)
                nk2_tasks.append((eid, str(ptb_dir / str(row["filename_hr"]))))
                valid_ids.append(eid)
            except Exception as exc:
                logger.warning(f"Skipping ecg_id={eid}: {exc}")
    finally:
        archive.close()

    # Run all 4 NeuroKit2 methods across 500 Hz Lead II
    logger.info(f"Running NeuroKit2 ({', '.join(NK2_METHODS)}) across {len(nk2_tasks)} records…")
    nk2_raw_map: Dict[int, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for res in pool.map(_delineate_nk2_worker, nk2_tasks):
            nk2_raw_map[res["ecg_id"]] = res

    # Run GPU inference for DenseCBM (Detached) & DenseCEM
    cbm_model = _load_dense_model("dense_cbm_detached_s42", args.device)
    cem_model = _load_dense_model("dense_cem_s42", args.device)

    sig_batch = np.stack([signals_100[eid] for eid in valid_ids], axis=0)
    cbm_cls_map: Dict[int, np.ndarray] = {}
    cem_cls_map: Dict[int, np.ndarray] = {}
    cem_std_map: Dict[int, np.ndarray] = {}

    bs = 32
    for start in range(0, len(valid_ids), bs):
        end = min(len(valid_ids), start + bs)
        xb = torch.from_numpy(sig_batch[start:end]).to(args.device)
        with torch.no_grad():
            out_cbm = cbm_model(xb)
            u_cem = cem_model.predict_with_uncertainty(xb, n_mc_epistemic=args.n_mc_epistemic, n_mc_aleatoric=16)
        cbm_c = out_cbm["concept_probs"].float().argmax(dim=1).cpu().numpy().astype(np.uint8)
        cem_p = u_cem["concept_probs_mean"].float()
        cem_c = cem_p.argmax(dim=1).cpu().numpy().astype(np.uint8)
        # Timestamp uncertainty aggregated across all 6 simplex channels (RMS std)
        cem_s = u_cem["concept_total_std"].float().pow(2).mean(dim=1).sqrt().cpu().numpy().astype(np.float32)

        for k_i, eid in enumerate(valid_ids[start:end]):
            cbm_cls_map[eid] = cbm_c[k_i]
            cem_cls_map[eid] = cem_c[k_i]
            cem_std_map[eid] = cem_s[k_i]

    # Per-record evaluation & σ(t) enrichment
    per_rec_entries: List[Dict[str, Any]] = []
    err_sigmas: List[float] = []
    ok_sigmas: List[float] = []
    nk_disagree_sigmas: List[float] = []
    nk_agree_sigmas: List[float] = []
    all_ts_err: List[np.ndarray] = []
    all_ts_std: List[np.ndarray] = []

    cls_idx = {"P": 0, "QRS": 2, "T": 4}

    for eid in valid_ids:
        row = sample_df.loc[eid]
        codes = list(row["codes_dict"].keys())
        gt_cls = gt_cls_map[eid]
        gt_spans = extract_wave_spans_and_intervals(gt_cls, fs=100)["spans"]
        gt_centers = {w: [sp[2] for sp in gt_spans[w]] for w in ("P", "QRS", "T")}

        gt_l2_cls = gt_l2_cls_map[eid]
        gt_l2_spans = extract_wave_spans_and_intervals(gt_l2_cls, fs=100)["spans"]
        gt_l2_centers = {w: [sp[2] for sp in gt_l2_spans[w]] for w in ("P", "QRS", "T")}

        def _score_centers(pred_centers: Dict[str, List[float]], ref_centers: Dict[str, List[float]] = gt_centers) -> Dict[str, Any]:
            w_out: Dict[str, Any] = {}
            for w in ("QRS", "P", "T"):
                t_out: Dict[str, Any] = {}
                for tol_ms, tol_samp in ((50, 5.0), (150, 15.0)):
                    tp, n_p, n_g, errs = _match_peaks_1to1(pred_centers[w], ref_centers[w], tol_samp)
                    t_out[f"tol_{tol_ms}ms"] = {
                        "tp": int(tp),
                        "pred_total": int(n_p),
                        "gt_total": int(n_g),
                        "f1": _f1_from_counts(tp, n_p, n_g),
                        "errs_ms": errs,
                    }
                w_out[w] = t_out
            return w_out

        models_eval: Dict[str, Any] = {}
        l2_control_eval: Dict[str, Any] = {}
        for mname, cls_arr in (("dense_cbm_detached_s42", cbm_cls_map[eid]), ("dense_cem_s42", cem_cls_map[eid])):
            sp = extract_wave_spans_and_intervals(cls_arr, fs=100)["spans"]
            pc = {w: [x[2] for x in sp[w]] for w in ("P", "QRS", "T")}
            dice_vals = []
            for k_c in range(6):
                pm = (cls_arr == k_c)
                gm = (gt_cls == k_c)
                if pm.any() or gm.any():
                    dice_vals.append(float((2.0 * np.logical_and(pm, gm).sum()) / max(1, pm.sum() + gm.sum())))
            models_eval[mname] = {
                "ok": True,
                "n_p_pred": len(pc["P"]),
                "macro_hard_dice": float(np.mean(dice_vals)) if dice_vals else 1.0,
                "waves": _score_centers(pc),
            }
            l2_control_eval[mname] = {"ok": True, "n_p_pred": len(pc["P"]), "waves": _score_centers(pc, gt_l2_centers)}

        nk2_eval: Dict[str, Any] = {}
        nk_raw = nk2_raw_map[eid]
        for m in NK2_METHODS:
            mr = nk_raw["methods"][m]
            if not mr.get("ok"):
                nk2_eval[m] = {"ok": False, "error": mr.get("error", "unknown"), "n_p_pred": 0}
            else:
                pc = {w: mr[w] for w in ("P", "QRS", "T")}
                nk2_eval[m] = {
                    "ok": True,
                    "n_p_pred": len(pc["P"]),
                    "waves": _score_centers(pc),
                }
        if nk2_eval["dwt"]["ok"]:
            mr_dwt = nk_raw["methods"]["dwt"]
            l2_control_eval["nk2_dwt_lead2"] = {
                "ok": True, "n_p_pred": len(mr_dwt["P"]),
                "waves": _score_centers({w: mr_dwt[w] for w in ("P", "QRS", "T")}, gt_l2_centers),
            }
        else:
            l2_control_eval["nk2_dwt_lead2"] = {"ok": False, "n_p_pred": 0}

        ml_raw = nk_raw.get("dwt_multilead", {})
        if ml_raw.get("ok"):
            pc_ml = {w: ml_raw[w] for w in ("P", "QRS", "T")}
            multilead_entry = {"ok": True, "n_p_pred": len(pc_ml["P"]), "waves": _score_centers(pc_ml)}
            l2_control_eval["nk2_dwt_multilead"] = {"ok": True, "n_p_pred": len(pc_ml["P"]), "waves": _score_centers(pc_ml, gt_l2_centers)}
        else:
            multilead_entry = {"ok": False, "n_p_pred": 0}
            l2_control_eval["nk2_dwt_multilead"] = {"ok": False, "n_p_pred": 0}

        # σ(t) on errors & NK2-vs-encoder disagreement
        cem_cls = cem_cls_map[eid]
        cem_std = cem_std_map[eid]
        err_mask = (cem_cls != gt_cls)
        all_ts_err.append(err_mask.astype(np.uint8))
        all_ts_std.append(cem_std)
        if err_mask.any():
            err_sigmas.append(float(cem_std[err_mask].mean()))
        if (~err_mask).any():
            ok_sigmas.append(float(cem_std[~err_mask].mean()))

        # Compare DenseCEM wave masks (P/QRS/T) vs NK2 DWT wave masks
        nk_dwt = nk_raw["methods"].get("dwt", {})
        disagree_frac = float("nan")
        if nk_dwt.get("ok"):
            nk_active = np.zeros(1000, dtype=bool)
            for mk in ("p_mask_idx", "qrs_mask_idx", "t_mask_idx"):
                idx_list = nk_dwt.get(mk, [])
                if idx_list:
                    nk_active[idx_list] = True
            enc_active = np.isin(cem_cls, [cls_idx["P"], cls_idx["QRS"], cls_idx["T"]])
            dis = (enc_active != nk_active)
            disagree_frac = float(dis.mean())
            if dis.any():
                nk_disagree_sigmas.append(float(cem_std[dis].mean()))
            if (~dis).any():
                nk_agree_sigmas.append(float(cem_std[~dis].mean()))

        per_rec_entries.append({
            "ecg_id": eid,
            "scp_codes": codes,
            "scp_summary": ", ".join(codes[:4]),
            "is_af": bool(row["is_af"]),
            "is_bbb": bool(row["is_bbb"]),
            "is_stt": bool(row["is_stt"]),
            "is_norm": bool(row["is_norm"]),
            "gt_p_count": len(gt_centers["P"]),
            "gt_qrs_count": len(gt_centers["QRS"]),
            "gt_t_count": len(gt_centers["T"]),
            "gt_l2_p_count": len(gt_l2_centers["P"]),
            "gt_l2_qrs_count": len(gt_l2_centers["QRS"]),
            "gt_l2_t_count": len(gt_l2_centers["T"]),
            "cem_mean_std": float(cem_std.mean()),
            "cem_p95_std": float(np.percentile(cem_std, 95)),
            "nk2_dwt_disagree_frac": disagree_frac,
            "models": models_eval,
            "nk2": nk2_eval,
            "nk2_multilead": {"dwt_multilead": multilead_entry},
            "lead2_gt_eval": l2_control_eval,
        })

    # Aggregate benchmark table across all methods and our two dense models
    summary_models = {
        mname: _aggregate_delineator_stats(per_rec_entries, mname, is_method_nk2=False)
        for mname in ("dense_cbm_detached_s42", "dense_cem_s42")
    }
    summary_nk2 = {
        m: _aggregate_delineator_stats(per_rec_entries, m, is_method_nk2=True)
        for m in NK2_METHODS
    }
    summary_controls = {
        "nk2_dwt_multilead_vs_12lead_gt": _aggregate_delineator_stats(
            per_rec_entries, "dwt_multilead", is_method_nk2=True, nk2_dict_key="nk2_multilead"
        ),
        "lead2_zenodo_gt": {
            key: _aggregate_delineator_stats(
                per_rec_entries, key, is_method_nk2=True, nk2_dict_key="lead2_gt_eval", gt_count_prefix="gt_l2_"
            )
            for key in ("dense_cbm_detached_s42", "dense_cem_s42", "nk2_dwt_lead2", "nk2_dwt_multilead")
        },
    }

    ts_err_flat = np.concatenate(all_ts_err)
    ts_std_flat = np.concatenate(all_ts_std)
    ts_err_auroc = float(roc_auc_score(ts_err_flat, ts_std_flat))
    err_mean_s = float(np.mean(err_sigmas))
    ok_mean_s = float(np.mean(ok_sigmas))
    dis_mean_s = float(np.mean(nk_disagree_sigmas)) if nk_disagree_sigmas else float("nan")
    agr_mean_s = float(np.mean(nk_agree_sigmas)) if nk_agree_sigmas else float("nan")

    # Mine concrete failure cases where our encoder beats NeuroKit2
    def _mean_nk_f1(rec: Dict[str, Any], wave: str, tol: str = "tol_150ms") -> float:
        vals = []
        for m in NK2_METHODS:
            me = rec["nk2"][m]
            vals.append(me["waves"][wave][tol]["f1"] if me["ok"] else 0.0)
        return float(np.mean(vals))

    def _dwt_f1(rec: Dict[str, Any], wave: str, tol: str = "tol_150ms") -> float:
        me = rec["nk2"]["dwt"]
        return float(me["waves"][wave][tol]["f1"]) if me["ok"] else 0.0

    def _enc_f1(rec: Dict[str, Any], wave: str, tol: str = "tol_150ms") -> float:
        return float(rec["models"]["dense_cbm_detached_s42"]["waves"][wave][tol]["f1"])

    def _compact(rec: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ecg_id": rec["ecg_id"],
            "scp_codes": rec["scp_codes"],
            "scp_summary": rec["scp_summary"],
            "is_af": rec["is_af"],
            "is_bbb": rec["is_bbb"],
            "is_stt": rec["is_stt"],
            "cem_mean_std": round(rec["cem_mean_std"], 4),
            "cem_p95_std": round(rec["cem_p95_std"], 4),
            "cbm_dice": round(rec["models"]["dense_cbm_detached_s42"]["macro_hard_dice"], 4),
            "cbm_f1_150ms": {w: round(_enc_f1(rec, w), 3) for w in ("QRS", "P", "T")},
            "cem_f1_150ms": {w: round(rec["models"]["dense_cem_s42"]["waves"][w]["tol_150ms"]["f1"], 3) for w in ("QRS", "P", "T")},
            "nk2_f1_150ms": {
                m: ({w: round(rec["nk2"][m]["waves"][w]["tol_150ms"]["f1"], 3) for w in ("QRS", "P", "T")}
                    if rec["nk2"][m]["ok"] else {"error": rec["nk2"][m]["error"]})
                for m in NK2_METHODS
            },
            "afib_p_counts": {
                "gt": rec["gt_p_count"],
                "dense_cbm": rec["models"]["dense_cbm_detached_s42"]["n_p_pred"],
                "dense_cem": rec["models"]["dense_cem_s42"]["n_p_pred"],
                **{f"nk2_{m}": rec["nk2"][m]["n_p_pred"] for m in NK2_METHODS},
            },
        }

    # 1. T-wave failures (all 4 NK2 methods struggle or crash, our encoder succeeds)
    t_cands = [
        r for r in per_rec_entries
        if r["gt_t_count"] >= 4 and _enc_f1(r, "T") >= 0.85 and _mean_nk_f1(r, "T") <= 0.50
    ]
    t_cands.sort(key=lambda r: (_enc_f1(r, "T") - _mean_nk_f1(r, "T"), r["models"]["dense_cbm_detached_s42"]["macro_hard_dice"]), reverse=True)

    # 2. P-wave failures in non-AF (missing P-waves in NK2)
    p_cands = [
        r for r in per_rec_entries
        if (not r["is_af"]) and r["gt_p_count"] >= 4 and _enc_f1(r, "P") >= 0.85 and _mean_nk_f1(r, "P") <= 0.55
    ]
    p_cands.sort(key=lambda r: (_enc_f1(r, "P") - _mean_nk_f1(r, "P"), r["models"]["dense_cbm_detached_s42"]["macro_hard_dice"]), reverse=True)

    # 3. AFIB atrial / spurious P-wave hallucination
    af_cands = [
        r for r in per_rec_entries
        if r["is_af"] and r["gt_p_count"] == 0 and r["models"]["dense_cbm_detached_s42"]["n_p_pred"] <= 1
        and np.mean([r["nk2"][m]["n_p_pred"] for m in NK2_METHODS if r["nk2"][m]["ok"]] or [0]) >= 5.0
    ]
    af_cands.sort(
        key=lambda r: (np.mean([r["nk2"][m]["n_p_pred"] for m in NK2_METHODS if r["nk2"][m]["ok"]] or [0]) - r["models"]["dense_cbm_detached_s42"]["n_p_pred"]),
        reverse=True,
    )

    # 4. QRS / BBB or NK2 crash failures
    qrs_cands = [
        r for r in per_rec_entries
        if r["gt_qrs_count"] >= 4 and _enc_f1(r, "QRS") >= 0.90
        and (_mean_nk_f1(r, "QRS") <= 0.75 or any(not r["nk2"][m]["ok"] for m in NK2_METHODS))
    ]
    qrs_cands.sort(key=lambda r: (_enc_f1(r, "QRS") - _mean_nk_f1(r, "QRS")), reverse=True)

    # 5. Expert-review triage: high DenseCEM σ(t) + high NK2-vs-encoder disagreement (e.g. T/P ambiguity)
    triage_cands = [
        r for r in per_rec_entries
        if not np.isnan(r["nk2_dwt_disagree_frac"])
    ]
    triage_cands.sort(
        key=lambda r: r["cem_mean_std"] * (0.5 + r["nk2_dwt_disagree_frac"]),
        reverse=True,
    )

    audit_payload = {
        "n_records": len(per_rec_entries),
        "seed": args.seed,
        "cohort_counts": {
            "af_aflt": int(sum(1 for r in per_rec_entries if r["is_af"])),
            "bbb_cd": int(sum(1 for r in per_rec_entries if r["is_bbb"])),
            "stt_mi_hyp": int(sum(1 for r in per_rec_entries if r["is_stt"])),
            "norm": int(sum(1 for r in per_rec_entries if r["is_norm"])),
        },
        "models": summary_models,
        "neurokit2_methods": summary_nk2,
        "controls": summary_controls,
        "methodology_notes": (
            "Primary reference targets are 12-lead Zenodo 7610236 (ECGdeli) wave6 spans; "
            "Crashed NK2 records count as false negatives in micro-F1; `controls` additionally "
            "evaluates Lead-II-only Zenodo GT and multi-lead NK2 DWT (best of I, II, V2, V5)."
        ),
        "uncertainty_advantage": {
            "dense_cem_ts_error_detection_auroc": ts_err_auroc,
            "mean_sigma_on_seg_error": err_mean_s,
            "mean_sigma_on_seg_correct": ok_mean_s,
            "error_vs_correct_sigma_ratio": float(err_mean_s / max(1e-8, ok_mean_s)),
            "mean_sigma_on_nk2_disagree": dis_mean_s,
            "mean_sigma_on_nk2_agree": agr_mean_s,
            "nk2_disagree_vs_agree_sigma_ratio": float(dis_mean_s / max(1e-8, agr_mean_s)),
        },
        "failure_case_counts": {
            "t_wave_failures_enc_ge_085_nk_le_050": len(t_cands),
            "p_wave_non_af_failures_enc_ge_085_nk_le_055": len(p_cands),
            "afib_spurious_p_hallucinations": len(af_cands),
            "qrs_bbb_or_crash_failures": len(qrs_cands),
        },
        "exemplars": {
            "t_wave_failures": [_compact(r) for r in t_cands[:8]],
            "p_wave_failures": [_compact(r) for r in p_cands[:8]],
            "afib_spurious_p_failures": [_compact(r) for r in af_cands[:8]],
            "qrs_bbb_or_crash_failures": [_compact(r) for r in qrs_cands[:8]],
            "expert_review_triage": [_compact(r) for r in triage_cands[:10]],
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(_sanitize_json(audit_payload), indent=2, allow_nan=False))
    logger.info(f"Saved NeuroKit2 failure audit JSON → {args.out_json}")

    # Build 4-panel figure from top distinct exemplars with wave-specific markers
    used_eids = set()
    fig_cases: List[Tuple[str, str, str, Dict[str, Any]]] = []

    def _pick(cands: List[Dict[str, Any]], title: str, wave_focus: str, make_sub):
        for r in cands:
            if r["ecg_id"] not in used_eids:
                used_eids.add(r["ecg_id"])
                fig_cases.append((title, make_sub(r), wave_focus, r))
                return

    _pick(
        t_cands,
        "1. T-Wave Failure in NeuroKit2",
        "T",
        lambda r: f"T-F1@150: Ours {_enc_f1(r, 'T'):.2f} vs NK2 mean {_mean_nk_f1(r, 'T'):.2f} (DWT {_dwt_f1(r, 'T'):.2f})",
    )
    _pick(
        p_cands,
        "2. P-Wave Failure (Non-AF) in NeuroKit2",
        "P",
        lambda r: f"P-F1@150: Ours {_enc_f1(r, 'P'):.2f} vs NK2 mean {_mean_nk_f1(r, 'P'):.2f} (DWT {_dwt_f1(r, 'P'):.2f})",
    )
    _pick(
        af_cands if af_cands else qrs_cands,
        "3. AFIB Spurious Atrial/P-Wave Hallucination" if af_cands else "3. QRS / BBB Failure in NeuroKit2",
        "P" if af_cands else "QRS",
        (lambda r: f"AFIB P-count: GT {r['gt_p_count']} · Ours {r['models']['dense_cbm_detached_s42']['n_p_pred']} · NK2 DWT {r['nk2']['dwt']['n_p_pred']}")
        if af_cands else
        (lambda r: f"QRS-F1@150: Ours {_enc_f1(r, 'QRS'):.2f} vs NK2 mean {_mean_nk_f1(r, 'QRS'):.2f}"),
    )
    _pick(
        triage_cands,
        "4. High-σ(t) Disagreement (Expert Review Triage)",
        "ALL",
        lambda r: f"DenseCEM σ̄={r['cem_mean_std']:.3f} · DWT disagree={r['nk2_dwt_disagree_frac']*100:.1f}%",
    )

    if fig_cases:
        _plot_failure_cases(
            fig_cases,
            signals_100=signals_100,
            gt_cls_map=gt_cls_map,
            cbm_cls_map=cbm_cls_map,
            cem_cls_map=cem_cls_map,
            cem_std_map=cem_std_map,
            nk2_raw_map=nk2_raw_map,
            out_fig=args.out_fig,
        )

    # Concise console summary
    print("\n=== Fold-10 NeuroKit2 Multi-Method Audit Summary ===")
    for name, st in {**summary_models, **summary_nk2, "dwt_multilead": summary_controls["nk2_dwt_multilead_vs_12lead_gt"]}.items():
        af_p = f"{st['afib_mean_spurious_p']:.1f}" if st['afib_mean_spurious_p'] is not None else "—"
        print(
            f"  {name:24s} | fail={st['failure_rate']*100:4.1f}% | "
            f"QRS@150={st['QRS']['tol_150ms']['micro_f1']:.3f} | "
            f"P@150={st['P']['tol_150ms']['micro_f1']:.3f} | "
            f"T@150={st['T']['tol_150ms']['micro_f1']:.3f} | "
            f"AFIB P/rec={af_p}"
        )
    print("  Lead-II Zenodo GT control:", {k: round(np.mean([v[w]["tol_150ms"]["micro_f1"] for w in ("QRS", "P", "T")]), 3) for k, v in summary_controls["lead2_zenodo_gt"].items()})
    print(
        f"  DenseCEM σ(t) advantage  | Seg Err-Det AUROC={ts_err_auroc:.4f} | "
        f"Err/OK σ={err_mean_s/max(1e-8, ok_mean_s):.2f}× | "
        f"NK2-Disagree/Agree σ={dis_mean_s/max(1e-8, agr_mean_s):.2f}×"
    )
    print("  Failure-case counts:", audit_payload["failure_case_counts"])


if __name__ == "__main__":
    main()
