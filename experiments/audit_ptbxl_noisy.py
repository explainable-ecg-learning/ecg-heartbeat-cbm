"""
experiments/audit_ptbxl_noisy.py — Full PTB-XL Test Fold 10 (n=2,198) evaluation
comparing our 100 Hz Dense Concept Encoders (DenseCBM Detached & DenseCEM)
against all 4 NeuroKit2 delineation methods (`dwt`, `cwt`, `peak`, `prominence`)
across audited signal-quality severity tiers (`0_clean` .. `3_severe_error`) and
artifact subtypes (`static_noise`, `baseline_drift`, `burst_noise`, `pacemaker`,
`electrodes_problem`, `seg_high_uncertainty`).

Writes:
  - experiments/results/ptbxl_noisy_audit.json
  - assets/ptbxl_noisy_comparison.png
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
EXP_DIR = REPO_ROOT / "experiments"
for p in (SRC_DIR, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from audit_nk2_failures import (
    NK2_METHODS,
    WAVE_COLORS,
    _delineate_nk2_worker,
    _f1_from_counts,
    _load_dense_model,
    _match_peaks_1to1,
    _sanitize_json,
)
from external_data import extract_wave_spans_and_intervals

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("audit_ptbxl_noisy")

DEFAULT_ERROR_LABELS = Path("/nfs/data8/schlegel/git/ecg-data-repo/ptbxl/quality/error_labels.csv")
PTBXL_TEST_NPZ = REPO_ROOT / "checkpoints" / "dense_softseg_cache" / "wave6_all_sr100" / "test.npz"

SEVERITY_TIERS = ("0_clean", "1_minor_warning", "2_moderate_anomaly", "3_severe_error")
ARTIFACT_COLS = (
    "err_art_static_noise",
    "err_art_baseline_drift",
    "err_art_burst_noise",
    "err_art_pacemaker",
    "err_art_electrodes_problem",
    "err_seg_high_uncertainty",
)


def _score_wave_centers(
    pred_centers: Dict[str, List[float]],
    gt_centers: Dict[str, List[float]],
    is_af: bool,
) -> Tuple[Dict[str, Any], float]:
    w_out: Dict[str, Any] = {}
    f1_150_list: List[float] = []
    for w in ("QRS", "P", "T"):
        t_out: Dict[str, Any] = {}
        for tol_ms, tol_samp in ((50, 5.0), (150, 15.0)):
            tp, n_p, n_g, errs = _match_peaks_1to1(pred_centers[w], gt_centers[w], tol_samp)
            f1_val = _f1_from_counts(tp, n_p, n_g)
            t_out[f"tol_{tol_ms}ms"] = {
                "tp": int(tp),
                "pred_total": int(n_p),
                "gt_total": int(n_g),
                "f1": f1_val,
                "errs_ms": errs,
            }
            if tol_ms == 150 and not (w == "P" and is_af):
                f1_150_list.append(f1_val)
        w_out[w] = t_out
    return w_out, float(np.mean(f1_150_list)) if f1_150_list else 0.0


def _summarize_subset(
    records: List[Dict[str, Any]],
    clean_baselines: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n_records": 0}

    def _agg_method(key: str, is_nk2: bool) -> Dict[str, Any]:
        n_ok = 0
        out: Dict[str, Any] = {}
        wave_f1s: List[float] = []
        for w in ("QRS", "P", "T"):
            tp_150 = np_150 = ng_150 = 0
            tp_50 = np_50 = ng_50 = 0
            errs_150: List[float] = []
            for r in records:
                if w == "P" and r["is_af"]:
                    continue
                me = r["nk2"][key] if is_nk2 else r["models"][key]
                if not me.get("ok", True):
                    # Crashed records count honestly as false negatives against GT waves
                    ng_150 += int(r["gt_counts"][w])
                    ng_50  += int(r["gt_counts"][w])
                    continue
                m150 = me["waves"][w]["tol_150ms"]
                m50 = me["waves"][w]["tol_50ms"]
                tp_150 += m150["tp"]; np_150 += m150["pred_total"]; ng_150 += m150["gt_total"]
                tp_50 += m50["tp"]; np_50 += m50["pred_total"]; ng_50 += m50["gt_total"]
                errs_150.extend(m150["errs_ms"])
            f1_150 = _f1_from_counts(tp_150, np_150, ng_150)
            f1_50 = _f1_from_counts(tp_50, np_50, ng_50)
            wave_f1s.append(f1_150)
            out[w] = {
                "f1_150ms": f1_150,
                "f1_50ms": f1_50,
                "mae_150ms": float(np.mean(errs_150)) if errs_150 else None,
            }

        rec_means: List[float] = []
        dices: List[float] = []
        canons: List[float] = []
        for r in records:
            me = r["nk2"][key] if is_nk2 else r["models"][key]
            if me.get("ok", True):
                n_ok += 1
                rec_means.append(me["mean_f1_150ms"])
                if not is_nk2:
                    dices.append(me["macro_hard_dice"])
                    canons.append(me["canonical_transition_rate"])
            else:
                rec_means.append(0.0)

        macro_3wave = float(np.mean(wave_f1s))
        out["macro_3wave_f1_150ms"] = macro_3wave
        out["mean_rec_f1_150ms"] = float(np.mean(rec_means))
        out["failure_rate"] = float(1.0 - n_ok / n)
        out["n_ok"] = int(n_ok)
        if clean_baselines and key in clean_baselines:
            out["delta_vs_clean"] = float(macro_3wave - clean_baselines[key])
        if not is_nk2:
            out["macro_hard_dice"] = float(np.mean(dices))
            out["canonical_transition_rate"] = float(np.mean(canons))
        return out

    models_agg = {m: _agg_method(m, False) for m in ("dense_cbm_detached_s42", "dense_cem_s42")}
    nk2_agg = {m: _agg_method(m, True) for m in NK2_METHODS}

    # Head-to-head per-record wins (tie margin ±0.02)
    def _h2h(ref_fn) -> Dict[str, Any]:
        wins = ties = losses = 0
        diffs: List[float] = []
        for r in records:
            ours = r["models"]["dense_cbm_detached_s42"]["mean_f1_150ms"]
            theirs = ref_fn(r)
            d = ours - theirs
            diffs.append(d)
            if d > 0.02:
                wins += 1
            elif d < -0.02:
                losses += 1
            else:
                ties += 1
        return {
            "wins": int(wins),
            "ties": int(ties),
            "losses": int(losses),
            "win_rate": float(wins / n),
            "loss_rate": float(losses / n),
            "mean_f1_diff": float(np.mean(diffs)),
        }

    return {
        "n_records": int(n),
        "n_af": int(sum(1 for r in records if r["is_af"])),
        "cem_mean_sigma": float(np.mean([r["cem_mean_std"] for r in records])),
        "cem_p95_sigma": float(np.mean([r["cem_p95_std"] for r in records])),
        "models": models_agg,
        "neurokit2_methods": nk2_agg,
        "head_to_head_cbm_vs": {
            "dwt": _h2h(lambda r: r["nk2"]["dwt"]["mean_f1_150ms"] if r["nk2"]["dwt"]["ok"] else 0.0),
            "best_nk2_per_record": _h2h(
                lambda r: max(
                    (r["nk2"][m]["mean_f1_150ms"] if r["nk2"][m]["ok"] else 0.0)
                    for m in NK2_METHODS
                )
            ),
        },
    }


def _plot_noisy_comparison(
    audit: Dict[str, Any],
    showcase_cases: List[Tuple[str, str, Dict[str, Any]]],
    signals_100: Dict[int, np.ndarray],
    cbm_cls_map: Dict[int, np.ndarray],
    cem_cls_map: Dict[int, np.ndarray],
    gt_cls_map: Dict[int, np.ndarray],
    cem_std_map: Dict[int, np.ndarray],
    nk2_raw_map: Dict[int, Dict[str, Any]],
    out_fig: Path,
) -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "font.size": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cfcfcf",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linestyle": "--",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    })

    fig = plt.figure(figsize=(15.5, 11.2))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.15, 2.55], hspace=0.34, top=0.915, bottom=0.055, left=0.06, right=0.98)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.25)
    bot_gs = gridspec.GridSpecFromSubplotSpec(len(showcase_cases), 1, subplot_spec=outer[1], hspace=0.44)

    fig.suptitle(
        "Unclean / Noisy PTB-XL Fold 10 Robustness (n=2,198): Learned Dense Encoders vs. NeuroKit2",
        fontsize=13.2, fontweight="bold", y=0.97, color="#1a1a1a",
    )

    series_cfg = [
        ("dense_cbm_detached_s42", False, "DenseCBM (Det.)", "#1f77b4", "o", "-"),
        ("dense_cem_s42",          False, "DenseCEM",        "#d95f43", "s", "-"),
        ("dwt",                    True,  "NK2 DWT",         "#4b5563", "^", "--"),
        ("peak",                   True,  "NK2 Peak",        "#7c3aed", "v", ":"),
        ("prominence",             True,  "NK2 Prom.",       "#0f766e", "D", "--"),
        ("cwt",                    True,  "NK2 CWT",         "#9ca3af", "x", ":"),
    ]

    # Top-Left: Macro 3-wave F1 across severity tiers
    ax_a = fig.add_subplot(top_gs[0])
    tiers_lbl = ["0_clean", "1_minor", "2_moderate", "3_severe"]
    x_t = np.arange(len(SEVERITY_TIERS))
    for key, is_nk, lbl, col, mk, ls in series_cfg:
        vals = []
        for t in SEVERITY_TIERS:
            sub = audit["by_severity_tier"][t]
            src = sub["neurokit2_methods"] if is_nk else sub["models"]
            vals.append(src[key]["macro_3wave_f1_150ms"])
        ax_a.plot(x_t, vals, marker=mk, linestyle=ls, color=col, lw=1.6, markersize=5.0, label=lbl)
    ax_a.set_xticks(x_t)
    ax_a.set_xticklabels(tiers_lbl, fontsize=8.2)
    ax_a.set_ylim(0.70, 1.01)
    ax_a.set_ylabel("Macro 3-Wave F1 (@150 ms)")
    ax_a.set_title("A. Quality Tier Degradation (0 → 3)", fontweight="bold", fontsize=9.8)
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.4, ncol=2)

    # Top-Mid: Artifact subtypes
    ax_b = fig.add_subplot(top_gs[1])
    art_keys = [
        ("0_clean", "tier", "Clean\n(1296)"),
        ("err_art_static_noise", "art", "Static\nNoise"),
        ("err_art_baseline_drift", "art", "Baseline\nDrift"),
        ("err_art_burst_noise", "art", "Burst\nNoise"),
        ("err_art_pacemaker", "art", "Pace-\nmaker"),
        ("err_seg_high_uncertainty", "art", "High\nUncert."),
    ]
    x_b = np.arange(len(art_keys))
    bar_models = [
        ("dense_cbm_detached_s42", False, "DenseCBM", "#1f77b4"),
        ("dense_cem_s42",          False, "DenseCEM", "#d95f43"),
        ("dwt",                    True,  "NK2 DWT",  "#6b7280"),
        ("cwt",                    True,  "NK2 CWT",  "#9ca3af"),
    ]
    w_bar = 0.20
    for idx_m, (key, is_nk, lbl, col) in enumerate(bar_models):
        vals = []
        for ak, kind, _ in art_keys:
            sub = audit["by_severity_tier"][ak] if kind == "tier" else audit["by_artifact"][ak]
            src = sub["neurokit2_methods"] if is_nk else sub["models"]
            vals.append(src[key]["macro_3wave_f1_150ms"])
        ax_b.bar(x_b + (idx_m - 1.5) * w_bar, vals, width=w_bar, color=col, alpha=0.9, label=lbl)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([x[2] for x in art_keys], fontsize=7.8)
    ax_b.set_ylim(0.50, 1.01)
    ax_b.set_title("B. Artifact Subtype Robustness", fontweight="bold", fontsize=9.8)
    ax_b.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.4, ncol=2)

    # Top-Right: DenseCEM σ(t) across tiers & burst noise
    ax_c = fig.add_subplot(top_gs[2])
    sig_groups = [
        ("0_clean", "tier", "0_clean"),
        ("1_minor_warning", "tier", "1_minor"),
        ("2_moderate_anomaly", "tier", "2_mod."),
        ("3_severe_error", "tier", "3_severe"),
        ("err_art_burst_noise", "art", "Burst"),
        ("err_seg_high_uncertainty", "art", "High-U"),
    ]
    sig_means = [
        (audit["by_severity_tier"][k] if kind == "tier" else audit["by_artifact"][k])["cem_mean_sigma"]
        for k, kind, _ in sig_groups
    ]
    sig_p95 = [
        (audit["by_severity_tier"][k] if kind == "tier" else audit["by_artifact"][k])["cem_p95_sigma"]
        for k, kind, _ in sig_groups
    ]
    x_c = np.arange(len(sig_groups))
    ax_c.bar(x_c - 0.18, sig_means, width=0.34, color="#d95f43", alpha=0.88, label="Mean σ(t)")
    ax_c.bar(x_c + 0.18, sig_p95,   width=0.34, color="#7f1d1d", alpha=0.80, label="P95 σ(t)")
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([g[2] for g in sig_groups], fontsize=8.0)
    ax_c.set_ylabel("DenseCEM Uncertainty σ(t)")
    ax_c.set_title("C. Uncertainty Escalation on Noisy ECGs", fontweight="bold", fontsize=9.8)
    ax_c.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.8)

    # Bottom row: 3 concrete noisy/unclean exemplars with distinct DWT P/R/T + crash badges
    dwt_wave_styles = (
        ("P",   "o", "#1e5bbf", "NK2 DWT P"),
        ("QRS", "^", "#b83b2a", "NK2 DWT R"),
        ("T",   "s", "#227a52", "NK2 DWT T"),
    )
    for idx, (cat_title, subtitle, rec) in enumerate(showcase_cases):
        eid = rec["ecg_id"]
        sub_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=bot_gs[idx], height_ratios=[2.2, 1.0], hspace=0.08)
        ax_w = fig.add_subplot(sub_gs[0])
        ax_u = fig.add_subplot(sub_gs[1], sharex=ax_w)

        sig_l2 = signals_100[eid][1]
        cbm_cls = cbm_cls_map[eid]
        cem_cls = cem_cls_map[eid]
        gt_cls = gt_cls_map[eid]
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
        y_lo, y_hi = np.percentile(sig_l2[t_start:t_end], [0.5, 99.5])
        pad_y = max(0.45, 0.25 * (y_hi - y_lo))
        y_top_band = y_hi + 0.55 * pad_y

        dwt_raw = nk_rec["methods"].get("dwt", {})
        crashed = [m for m in NK2_METHODS if not nk_rec["methods"].get(m, {}).get("ok")]
        if dwt_raw.get("ok"):
            for row_off, (wk, mk, cl, _) in enumerate(dwt_wave_styles):
                pts = np.array(dwt_raw.get(wk, []), dtype=np.float32)
                pts = pts[(pts >= t_start) & (pts < t_end)]
                if len(pts):
                    y_pos = np.full_like(pts, y_top_band - row_off * (0.14 * pad_y))
                    ax_w.scatter(pts / 100.0, y_pos, marker=mk, s=22, color=cl, zorder=5, edgecolors="white", linewidths=0.4)
        if crashed:
            ax_w.text(
                0.012, 0.90, f"NK2 crashed: {', '.join(crashed)}",
                transform=ax_w.transAxes, fontsize=7.8, fontweight="bold", color="#991b1b",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#fee2e2", edgecolor="#fca5a5", alpha=0.92),
            )

        ax_w.set_ylim(y_lo - 0.5 * pad_y, y_hi + 0.9 * pad_y)
        ax_w.set_xlim(t_start / 100.0, (t_end - 1) / 100.0)
        ax_w.set_ylabel("Lead II (z)", fontsize=8.2)
        ax_w.set_title(f"{cat_title} — PTB-XL #{eid} [{rec['severity_tier']}] ({rec['scp_summary']})", loc="left", fontsize=9.6, fontweight="bold", pad=5)
        ax_w.set_title(subtitle, loc="right", fontsize=8.3, fontweight="bold", color="#374151", pad=5)
        plt.setp(ax_w.get_xticklabels(), visible=False)

        if idx == 0:
            handles = [mpatches.Patch(color=c, alpha=0.38, label=w) for w, c in WAVE_COLORS.items()]
            handles.extend([
                plt.Line2D([0], [0], marker=mk, color="w", markerfacecolor=cl, markersize=5.2, label=lb)
                for (_, mk, cl, lb) in dwt_wave_styles
            ])
            ax_w.legend(
                handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.24),
                ncol=8, frameon=False, fontsize=8.0, columnspacing=1.0, handletextpad=0.35,
            )

        err_mask = (cem_cls[t_start:t_end] != gt_cls[t_start:t_end])
        u_seg = cem_std[t_start:t_end]
        ax_u.plot(t_sec, u_seg, color="#b83b2a", lw=1.1, label="DenseCEM σ(t)")
        ax_u.fill_between(t_sec, 0, u_seg, color="#b83b2a", alpha=0.14)
        if err_mask.any():
            ax_u.fill_between(t_sec, 0, np.max(u_seg) * 1.05, where=err_mask, color="#64748b", alpha=0.14)
        ax_u.set_ylabel("σ(t)", fontsize=8.2)
        if idx == len(showcase_cases) - 1:
            ax_u.set_xlabel("Time (s)", fontsize=9.0)

    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    logger.info(f"Saved noisy PTB-XL comparison figure → {out_fig}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit all 2,198 PTB-XL Fold-10 records across quality tiers vs NeuroKit2")
    parser.add_argument("--error-labels", type=Path, default=DEFAULT_ERROR_LABELS)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--n-mc-epistemic", type=int, default=8)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "experiments" / "results" / "ptbxl_noisy_audit.json")
    parser.add_argument("--out-fig", type=Path, default=REPO_ROOT / "assets" / "ptbxl_noisy_comparison.png")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text())
    ptb_dir = Path(cfg["data"]["data_dir"]) / cfg["data"]["data_path"]

    meta = pd.read_csv(ptb_dir / "ptbxl_database.csv", index_col="ecg_id", dtype={"scp_codes": str})
    err_df = pd.read_csv(args.error_labels).set_index("ecg_id")

    test_npz = np.load(PTBXL_TEST_NPZ)
    test_ids = [int(i) for i in test_npz["ecg_ids"]]
    signals_arr = test_npz["signals"].astype(np.float32)  # (2198, 12, 1000)
    seg_u8 = test_npz["seg_u8"]                            # (2198, 6, 1000)
    gt_cls_arr = seg_u8.argmax(axis=1).astype(np.uint8)
    logger.info(f"Loaded {len(test_ids)} PTB-XL Fold-10 cached records from {PTBXL_TEST_NPZ}")

    # Run all 4 NeuroKit2 methods on 500 Hz Lead II in parallel
    nk2_tasks = [(eid, str(ptb_dir / str(meta.loc[eid, "filename_hr"]))) for eid in test_ids]
    logger.info(f"Running NeuroKit2 ({', '.join(NK2_METHODS)}) across {len(nk2_tasks)} Fold-10 records…")
    nk2_raw_map: Dict[int, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for res in pool.map(_delineate_nk2_worker, nk2_tasks, chunksize=16):
            nk2_raw_map[res["ecg_id"]] = res

    # Run DenseCBM (Detached) & DenseCEM GPU inference + uncertainty
    cbm_model = _load_dense_model("dense_cbm_detached_s42", args.device)
    cem_model = _load_dense_model("dense_cem_s42", args.device)

    n_rec = len(test_ids)
    cbm_cls_arr = np.empty((n_rec, 1000), dtype=np.uint8)
    cem_cls_arr = np.empty((n_rec, 1000), dtype=np.uint8)
    cem_std_arr = np.empty((n_rec, 1000), dtype=np.float32)

    bs = 64
    for start in range(0, n_rec, bs):
        end = min(n_rec, start + bs)
        xb = torch.from_numpy(signals_arr[start:end]).to(args.device)
        with torch.no_grad():
            out_cbm = cbm_model(xb)
            u_cem = cem_model.predict_with_uncertainty(xb, n_mc_epistemic=args.n_mc_epistemic, n_mc_aleatoric=16)
        cbm_cls_arr[start:end] = out_cbm["concept_probs"].float().argmax(dim=1).cpu().numpy().astype(np.uint8)
        cem_cls_arr[start:end] = u_cem["concept_probs_mean"].float().argmax(dim=1).cpu().numpy().astype(np.uint8)
        cem_std_arr[start:end] = u_cem["concept_total_std"].float().pow(2).mean(dim=1).sqrt().cpu().numpy().astype(np.float32)

    # Score all 2,198 records
    records: List[Dict[str, Any]] = []
    signals_100: Dict[int, np.ndarray] = {}
    cbm_cls_map: Dict[int, np.ndarray] = {}
    cem_cls_map: Dict[int, np.ndarray] = {}
    gt_cls_map: Dict[int, np.ndarray] = {}
    cem_std_map: Dict[int, np.ndarray] = {}

    for i, eid in enumerate(test_ids):
        signals_100[eid] = signals_arr[i]
        cbm_cls_map[eid] = cbm_cls_arr[i]
        cem_cls_map[eid] = cem_cls_arr[i]
        gt_cls_map[eid] = gt_cls_arr[i]
        cem_std_map[eid] = cem_std_arr[i]

        try:
            codes_dict = ast.literal_eval(str(meta.loc[eid, "scp_codes"]))
        except Exception:
            codes_dict = {}
        codes = list(codes_dict.keys())
        is_af = any(k in codes_dict for k in ("AFIB", "AFLT"))

        er = err_df.loc[eid]
        tier = str(er["severity_tier"])
        flags = {col: bool(int(er[col]) != 0) for col in ARTIFACT_COLS}
        n_sig_art = sum(int(flags[c]) for c in ARTIFACT_COLS[:5])

        gt_cls = gt_cls_arr[i]
        gt_spans = extract_wave_spans_and_intervals(gt_cls, fs=100)["spans"]
        gt_centers = {w: [sp[2] for sp in gt_spans[w]] for w in ("P", "QRS", "T")}

        models_eval: Dict[str, Any] = {}
        for mname, cls_seq in (("dense_cbm_detached_s42", cbm_cls_arr[i]), ("dense_cem_s42", cem_cls_arr[i])):
            info = extract_wave_spans_and_intervals(cls_seq, fs=100)
            pc = {w: [sp[2] for sp in info["spans"][w]] for w in ("P", "QRS", "T")}
            waves_m, mean_f1 = _score_wave_centers(pc, gt_centers, is_af=is_af)
            dices = []
            for kc in range(6):
                pm = (cls_seq == kc); gm = (gt_cls == kc)
                if pm.any() or gm.any():
                    dices.append(float((2.0 * np.logical_and(pm, gm).sum()) / max(1, pm.sum() + gm.sum())))
            models_eval[mname] = {
                "ok": True,
                "waves": waves_m,
                "mean_f1_150ms": mean_f1,
                "macro_hard_dice": float(np.mean(dices)) if dices else 1.0,
                "canonical_transition_rate": float(info["canonical_transition_rate"]),
            }

        nk2_eval: Dict[str, Any] = {}
        nk_raw = nk2_raw_map[eid]
        for m in NK2_METHODS:
            mr = nk_raw["methods"][m]
            if not mr.get("ok"):
                nk2_eval[m] = {"ok": False, "error": mr.get("error", "unknown"), "mean_f1_150ms": 0.0}
            else:
                pc = {w: mr[w] for w in ("P", "QRS", "T")}
                waves_m, mean_f1 = _score_wave_centers(pc, gt_centers, is_af=is_af)
                nk2_eval[m] = {"ok": True, "waves": waves_m, "mean_f1_150ms": mean_f1}

        cem_std = cem_std_arr[i]
        records.append({
            "ecg_id": eid,
            "scp_summary": ", ".join(codes[:4]),
            "is_af": is_af,
            "gt_counts": {w: len(gt_centers[w]) for w in ("QRS", "P", "T")},
            "severity_tier": tier,
            "error_tags": str(er.get("error_tags", "")),
            "flags": flags,
            "n_sig_artifacts": int(n_sig_art),
            "cem_mean_std": float(cem_std.mean()),
            "cem_p95_std": float(np.percentile(cem_std, 95)),
            "models": models_eval,
            "nk2": nk2_eval,
        })

    # Clean baselines for degradation Δ calculation
    clean_recs = [r for r in records if r["severity_tier"] == "0_clean"]
    clean_sum = _summarize_subset(clean_recs)
    clean_baselines = {
        **{m: clean_sum["models"][m]["macro_3wave_f1_150ms"] for m in ("dense_cbm_detached_s42", "dense_cem_s42")},
        **{m: clean_sum["neurokit2_methods"][m]["macro_3wave_f1_150ms"] for m in NK2_METHODS},
    }

    by_tier = {
        t: _summarize_subset([r for r in records if r["severity_tier"] == t], clean_baselines if t != "0_clean" else None)
        for t in SEVERITY_TIERS
    }
    by_tier["unclean_mod_severe"] = _summarize_subset(
        [r for r in records if r["severity_tier"] in ("2_moderate_anomaly", "3_severe_error")],
        clean_baselines,
    )
    by_tier["all_fold10"] = _summarize_subset(records, clean_baselines)

    by_artifact = {
        col: _summarize_subset([r for r in records if r["flags"][col]], clean_baselines)
        for col in ARTIFACT_COLS
    }
    by_artifact["any_signal_artifact"] = _summarize_subset(
        [r for r in records if r["n_sig_artifacts"] >= 1], clean_baselines
    )
    by_artifact["multi_artifact_ge2"] = _summarize_subset(
        [r for r in records if r["n_sig_artifacts"] >= 2], clean_baselines
    )

    # Uncertainty escalation AUROC for flagging severe/noisy records
    sev_mask = np.array([r["severity_tier"] == "3_severe_error" for r in records])
    cln_mask = np.array([r["severity_tier"] == "0_clean" for r in records])
    m_sub = sev_mask | cln_mask
    sig_mean_arr = np.array([r["cem_mean_std"] for r in records])
    sig_p95_arr = np.array([r["cem_p95_std"] for r in records])
    high_u_mask = np.array([r["flags"]["err_seg_high_uncertainty"] for r in records])
    burst_mask = np.array([r["flags"]["err_art_burst_noise"] for r in records])
    b_sub = burst_mask | cln_mask

    uncertainty_tier_metrics = {
        "auroc_3_severe_vs_0_clean_mean_sigma": float(roc_auc_score(sev_mask[m_sub], sig_mean_arr[m_sub])),
        "auroc_3_severe_vs_0_clean_p95_sigma": float(roc_auc_score(sev_mask[m_sub], sig_p95_arr[m_sub])),
        "auroc_seg_high_uncertainty_mean_sigma": float(roc_auc_score(high_u_mask, sig_mean_arr)),
        "auroc_burst_noise_vs_0_clean_mean_sigma": float(roc_auc_score(burst_mask[b_sub], sig_mean_arr[b_sub])),
    }

    # Exemplars on unclean/noisy records (both where we win and where NK2 wins)
    unclean_recs = [r for r in records if r["severity_tier"] in ("2_moderate_anomaly", "3_severe_error") or r["n_sig_artifacts"] >= 1]

    def _compact(r: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ecg_id": r["ecg_id"],
            "severity_tier": r["severity_tier"],
            "scp_summary": r["scp_summary"],
            "error_tags": r["error_tags"],
            "cem_mean_std": round(r["cem_mean_std"], 4),
            "cbm_mean_f1": round(r["models"]["dense_cbm_detached_s42"]["mean_f1_150ms"], 3),
            "cem_mean_f1": round(r["models"]["dense_cem_s42"]["mean_f1_150ms"], 3),
            "nk2_mean_f1": {
                m: (round(r["nk2"][m]["mean_f1_150ms"], 3) if r["nk2"][m]["ok"] else f"ERR:{r['nk2'][m]['error'][:40]}")
                for m in NK2_METHODS
            },
        }

    def _best_nk(r: Dict[str, Any]) -> float:
        return max((r["nk2"][m]["mean_f1_150ms"] if r["nk2"][m]["ok"] else 0.0) for m in NK2_METHODS)

    our_wins = sorted(
        [r for r in unclean_recs if r["models"]["dense_cbm_detached_s42"]["mean_f1_150ms"] - _best_nk(r) >= 0.20],
        key=lambda r: (r["models"]["dense_cbm_detached_s42"]["mean_f1_150ms"] - _best_nk(r)),
        reverse=True,
    )
    nk2_wins = sorted(
        [r for r in unclean_recs if _best_nk(r) - r["models"]["dense_cbm_detached_s42"]["mean_f1_150ms"] >= 0.15],
        key=lambda r: (_best_nk(r) - r["models"]["dense_cbm_detached_s42"]["mean_f1_150ms"]),
        reverse=True,
    )

    audit = {
        "n_records": len(records),
        "by_severity_tier": by_tier,
        "by_artifact": by_artifact,
        "uncertainty_escalation": uncertainty_tier_metrics,
        "exemplars": {
            "unclean_our_wins_ge_020_over_best_nk2": [_compact(r) for r in our_wins[:12]],
            "unclean_nk2_wins_ge_015_over_cbm": [_compact(r) for r in nk2_wins[:12]],
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(_sanitize_json(audit), indent=2, allow_nan=False))
    logger.info(f"Saved unclean/noisy PTB-XL audit → {args.out_json}")

    # Pick 3 distinct noisy/unclean showcase records (non-PACE burst, PACE, non-PACE severe)
    showcase: List[Tuple[str, str, Dict[str, Any]]] = []
    used = set()

    def _pick_case(pool: List[Dict[str, Any]], title: str):
        for r in pool:
            if r["ecg_id"] not in used:
                used.add(r["ecg_id"])
                dwt_s = f"{r['nk2']['dwt']['mean_f1_150ms']:.2f}" if r["nk2"]["dwt"]["ok"] else "CRASH"
                sub = (
                    f"Mean F1@150: Ours {r['models']['dense_cbm_detached_s42']['mean_f1_150ms']:.2f} "
                    f"vs Best NK2 {_best_nk(r):.2f} (DWT {dwt_s}) · σ̄={r['cem_mean_std']:.3f}"
                )
                showcase.append((title, sub, r))
                return

    burst_wins = (
        [r for r in our_wins if r["flags"]["err_art_burst_noise"] and not r["flags"]["err_art_pacemaker"]]
        or [r for r in records if r["flags"]["err_art_burst_noise"] and not r["flags"]["err_art_pacemaker"]]
        or [r for r in records if r["flags"]["err_art_burst_noise"]]
    )
    pace_wins = [r for r in our_wins if r["flags"]["err_art_pacemaker"]] or [r for r in records if r["flags"]["err_art_pacemaker"]]
    sev_wins = (
        [r for r in our_wins if r["severity_tier"] == "3_severe_error" and not r["flags"]["err_art_pacemaker"]]
        or [r for r in records if r["severity_tier"] == "3_severe_error" and not r["flags"]["err_art_pacemaker"]]
        or our_wins
    )

    _pick_case(burst_wins, "1. Burst Noise Artifact")
    _pick_case(pace_wins, "2. Pacemaker / Artifact Case")
    _pick_case(sev_wins, "3. Severe Error Tier (3_severe_error)")

    _plot_noisy_comparison(
        audit=audit,
        showcase_cases=showcase,
        signals_100=signals_100,
        cbm_cls_map=cbm_cls_map,
        cem_cls_map=cem_cls_map,
        gt_cls_map=gt_cls_map,
        cem_std_map=cem_std_map,
        nk2_raw_map=nk2_raw_map,
        out_fig=args.out_fig,
    )

    print("\n=== Unclean / Noisy PTB-XL Fold 10 Summary (n=2,198) ===")
    for t in (*SEVERITY_TIERS, "unclean_mod_severe"):
        s = by_tier[t]
        cbm_f = s["models"]["dense_cbm_detached_s42"]["macro_3wave_f1_150ms"]
        cem_f = s["models"]["dense_cem_s42"]["macro_3wave_f1_150ms"]
        dwt_f = s["neurokit2_methods"]["dwt"]["macro_3wave_f1_150ms"]
        cwt_f = s["neurokit2_methods"]["cwt"]["macro_3wave_f1_150ms"]
        pk_f = s["neurokit2_methods"]["peak"]["macro_3wave_f1_150ms"]
        pr_f = s["neurokit2_methods"]["prominence"]["macro_3wave_f1_150ms"]
        h2h = s["head_to_head_cbm_vs"]["dwt"]
        print(
            f"  {t:20s} (n={s['n_records']:4d}) | CBM={cbm_f:.3f} CEM={cem_f:.3f} | "
            f"DWT={dwt_f:.3f} CWT={cwt_f:.3f} Peak={pk_f:.3f} Prom={pr_f:.3f} | "
            f"σ̄={s['cem_mean_sigma']:.4f} | CBM vs DWT W/T/L={h2h['wins']}/{h2h['ties']}/{h2h['losses']}"
        )


if __name__ == "__main__":
    main()
