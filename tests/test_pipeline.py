"""Unit & smoke tests for Heartbeat CBM/CEM/BlackBox, Pathology CBM/CEM, Faithfulness/OIS, and Explorer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from data import CONCEPT_COLUMNS, HeartbeatDataset, get_concept_labels  # noqa: E402
from evaluate import (  # noqa: E402
    evaluate,
    evaluate_faithfulness_and_leakage,
    evaluate_interventions,
    evaluate_uncertainty_quality,
)
from losses import CombinedCBMLoss  # noqa: E402
from models import build_model  # noqa: E402
from pathology import ConceptNormalizer, build_pathology_model  # noqa: E402
from dense_seg import (  # noqa: E402
    WAVE6_NAMES,
    DenseSoftSegLoss,
    build_dense_model,
    collapse_soft_seg_targets,
    evaluate_dense,
    evaluate_dense_leakage_probe,
    evaluate_dense_task_uncertainty,
)
from external_data import (  # noqa: E402
    CANONICAL_LEADS,
    canonicalize_leads,
    extract_wave_spans_and_intervals,
    map_snomed_to_superclasses,
    preprocess_to_dense_100hz,
)
from utils import bootstrap_multilabel_auroc, set_seed  # noqa: E402


class TestECGModelsAndPipeline(unittest.TestCase):
    def _base_cfg(self, model_type: str = "cbm") -> dict:
        return {
            "data": {"t_fixed": 120, "batch_size": 4, "num_workers": 0},
            "model": {
                "type": model_type,
                "encoder": {"in_channels": 12, "base_channels": 16, "dropout": 0.2},
                "concept_layer": {"num_concepts": 10, "emb_size": 8, "rand_int_prob": 0.5},
                "classifier": {"use_uncertainty": True, "detach_uncertainty": True},
                "mc_dropout_rate": 0.2,
            },
        }

    def test_cbm_cem_blackbox_forward_backward_randint_and_interventions(self) -> None:
        criterion = CombinedCBMLoss()
        x = torch.randn(4, 12, 120)
        y_task = torch.tensor([1, 0, 1, 0])
        y_conc = torch.randint(0, 2, (4, 10)).float()
        w_conc = torch.ones(4, 10)
        w_conc[:, 5] = 0.0

        for mtype in ("cbm", "cem", "blackbox"):
            model = build_model(self._base_cfg(mtype))
            model.train()
            tp, cp, clv, clog = model.forward_with_logits(
                x, concept_labels=y_conc, concept_weights=w_conc
            )
            self.assertEqual(tp.shape, (4, 1))
            self.assertEqual(cp.shape, (4, 10))
            losses = criterion(
                tp, cp, clv, clog, y_task, y_conc, w_conc,
                epoch=5, compute_concepts=(mtype != "blackbox"),
            )
            losses["total"].backward()

            # Partial intervention uncertainty propagation via mc_task_from_z
            if mtype in ("cbm", "cem"):
                model.eval()
                z = model.encoder(x)
                mask_p = torch.zeros(4, 10)
                mask_p[:, 0] = 1.0
                tm, ts, _, cp_eff, cv = model.mc_task_from_z(
                    z, n_mc=10, intervene_labels=torch.ones(4, 10), intervene_mask=mask_p
                )
                self.assertEqual(tm.shape, (4,))
                self.assertTrue(torch.allclose(cp_eff[:, 0], torch.ones(4)))
                self.assertTrue(torch.allclose(cv[:, 0], torch.zeros(4), atol=1e-6))

                # Full intervention flips prediction
                mask_all = torch.ones(4, 10)
                tp_zeros = model.intervene(x, torch.zeros(4, 10), mask_all)
                tp_ones  = model.intervene(x, torch.ones(4, 10), mask_all)
                self.assertFalse(torch.allclose(tp_zeros, tp_ones))

    def test_mc_dropout_preserves_batchnorm_and_supports_batch_size_1(self) -> None:
        for mtype in ("cbm", "cem", "blackbox"):
            model = build_model(self._base_cfg(mtype))
            model.eval()
            bn = model.encoder.stem[1]
            rm_before = bn.running_mean.clone()
            rv_before = bn.running_var.clone()

            x1 = torch.randn(1, 12, 120)
            unc = model.predict_with_uncertainty(x1, n_mc_epistemic=4, n_mc_aleatoric=6)
            self.assertEqual(unc["task_prob_mean"].shape, (1,))
            self.assertTrue(torch.equal(bn.running_mean, rm_before))
            self.assertTrue(torch.equal(bn.running_var, rv_before))
            self.assertFalse(model.training)

    def test_beat_level_concept_weights(self) -> None:
        r_peaks = np.array([100, 600])
        delin = {
            "ECG_P_Peaks":   np.array([60.0, np.nan]),
            "ECG_Q_Peaks":   np.array([90.0, 590.0]),
            "ECG_S_Peaks":   np.array([110.0, 610.0]),
            "ECG_T_Peaks":   np.array([200.0, 700.0]),
            "ECG_P_Onsets":  np.array([40.0, np.nan]),
            "ECG_R_Onsets":  np.array([85.0, 585.0]),
            "ECG_R_Offsets": np.array([115.0, 615.0]),
            "ECG_T_Offsets": np.array([230.0, np.nan]),
        }
        c1, w1 = get_concept_labels(450, 850, delin, r_peaks, np.array([np.nan, np.nan]))
        self.assertEqual(c1[0], 0)
        self.assertEqual(w1[0], 0)
        self.assertEqual(w1[5], 0)
        self.assertEqual(c1[2], 1)
        self.assertEqual(w1[2], 1)

    def test_evaluate_interventions_faithfulness_and_ois(self) -> None:
        rng = np.random.default_rng(0)
        samples = [
            {
                "signal": rng.standard_normal((12, 120)).astype(np.float32),
                "task_label": i % 2,
                "concept_labels": [int(v) for v in rng.integers(0, 2, size=10)],
                "concept_weights": [1, 1, 1, 1, 1, 0, 1, 1, 1, 1],
                "record_id": i,
            }
            for i in range(60)
        ]
        ds = HeartbeatDataset(samples)
        loader = DataLoader(ds, batch_size=16)
        model = build_model(self._base_cfg("cem"))

        metrics = evaluate(model, loader, device="cpu", criterion=CombinedCBMLoss())
        self.assertIn("val/loss_total", metrics)
        self.assertIn("task/ece", metrics)
        self.assertNotIn("concept/U/f1", metrics)

        int_res = evaluate_interventions(model, loader, device="cpu", n_random_trials=2)
        self.assertEqual(len(int_res["uncertainty_acc"]), 11)

        faith_res = evaluate_faithfulness_and_leakage(model, loader, device="cpu", max_ois_samples=60)
        self.assertIn("faithfulness/counterfactual_flip_rate", faith_res)
        self.assertIn("leakage/ois", faith_res)

        unc_res = evaluate_uncertainty_quality(model, loader, device="cpu", n_mc_epistemic=3, n_mc_aleatoric=4)
        self.assertIn("uncertainty/error_detection_auroc", unc_res)

    def test_pathology_models_and_outlier_normalizer(self) -> None:
        # Simulate extreme delineation outliers like -9338 / +8636 in concepts.parquet
        rng = np.random.default_rng(7)
        mat = rng.standard_normal((50, len(CONCEPT_COLUMNS))).astype(np.float32)
        mat[0, 7] = -9338.0
        mat[1, 15] = 8636.0
        df = pd.DataFrame(mat, index=list(range(50)), columns=CONCEPT_COLUMNS)
        norm = ConceptNormalizer(q_lo=0.02, q_hi=0.98, clip_z=4.0).fit(df, list(range(50)))

        raw_t = torch.from_numpy(mat[:4])
        mask_t = torch.ones_like(raw_t)
        normed = norm.transform_tensor(raw_t, mask_t)
        self.assertTrue(torch.all(normed.abs() <= 4.0 + 1e-5))

        x = torch.randn(4, 12, 200)
        for mtype in ("cbm", "cem", "blackbox"):
            m = build_pathology_model(model_type=mtype, base_channels=16, emb_size=8)
            logits, c_pred = m(x, concept_targets=normed, concept_mask=mask_t)
            self.assertEqual(logits.shape, (4, 5))
            self.assertEqual(c_pred.shape, (4, len(CONCEPT_COLUMNS)))

    def test_dense_per_timestamp_cbm_and_cem(self) -> None:
        raw_ss = np.random.default_rng(1).random((200, 12, 24)).astype(np.float32)
        seg_t = collapse_soft_seg_targets(raw_ss, concept_mode="wave6")
        self.assertEqual(seg_t.shape, (len(WAVE6_NAMES), 200))
        self.assertTrue(np.allclose(seg_t.sum(axis=0), 1.0, atol=1e-5))

        x = torch.randn(3, 12, 200)
        y_seg = torch.from_numpy(seg_t).unsqueeze(0).expand(3, -1, -1).clone()
        y_task = torch.randint(0, 2, (3, 5)).float()
        crit = DenseSoftSegLoss(n_mc_samples=2)

        for mtype in ("dense_cbm", "dense_cem"):
            cfg = {"model": {"type": mtype, "base_channels": 16, "num_concepts": 6, "emb_size": 8, "rand_int_prob": 0.5}}
            model = build_dense_model(cfg)
            model.train()
            out = model(x, concept_targets=y_seg)
            self.assertEqual(out["concept_probs"].shape, (3, 6, 200))
            self.assertEqual(out["task_logits"].shape, (3, 5))
            self.assertTrue(torch.allclose(out["concept_probs"].sum(dim=1), torch.ones(3, 200), atol=1e-5))
            losses = crit(out, y_seg, y_task)
            losses["total"].backward()

            # Span-level per-timestamp intervention & BatchNorm-safe MC-Dropout
            model.eval()
            bn = model.unet.stem[1]
            rm_before = bn.running_mean.clone()
            span_mask = torch.zeros(3, 1, 200)
            span_mask[:, :, 40:90] = 1.0
            span_lbl = torch.zeros(3, 6, 200)
            span_lbl[:, 2, 40:90] = 1.0  # force QRS=1 on [40:90]
            int_out = model.intervene(x, span_lbl, span_mask)
            self.assertTrue(torch.allclose(int_out["concept_probs"][:, 2, 40:90], torch.ones(3, 50), atol=1e-5))

            unc = model.predict_with_uncertainty(x[:1], n_mc_epistemic=3, n_mc_aleatoric=4, use_bf16=False)
            self.assertEqual(unc["concept_probs_mean"].shape, (1, 6, 200))
            self.assertEqual(unc["concept_total_std"].shape, (1, 6, 200))
            self.assertTrue(torch.equal(bn.running_mean, rm_before))

    def test_legacy_checkpoint_compatibility(self) -> None:
        legacy_run = REPO_ROOT / "models" / "20260423_064742"
        ckpt_path = legacy_run / "checkpoints" / "best_model.pt"
        if not ckpt_path.exists():
            self.skipTest("Legacy checkpoint not present on disk")
        with open(legacy_run / "config.yaml") as f:
            cfg = yaml.safe_load(f)
        model = build_model(cfg)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)

    def test_inactive_concept_masking_blocks_unsupervised_leakage(self) -> None:
        x = torch.randn(4, 12, 120)
        for mtype in ("cbm", "cem"):
            cfg = self._base_cfg(mtype)
            cfg["data"]["delineator"] = "soft_seg"
            cfg["model"]["concept_layer"]["mask_unsupervised_concepts"] = True
            model = build_model(cfg)
            self.assertEqual(model.inactive_concepts, (5,))

            # Task-only backward pass must send zero gradient into inactive concept weights
            model.train()
            tp, _, _, _ = model.forward_with_logits(x)
            tp.sum().backward()
            if mtype == "cbm":
                # Classifier weight for inactive U concept (idx 5) receives zero gradient
                self.assertAlmostEqual(float(model.classifier.linear.weight.grad[0, 5].item()), 0.0, places=7)
            else:
                # CEM classifier columns for U (slice 5*8 : 6*8) receive zero gradient
                w_grad = model.classifier.linear.weight.grad[0, 5 * 8 : 6 * 8]
                self.assertTrue(torch.allclose(w_grad, torch.zeros_like(w_grad)))

    def test_dense_baselines_detach_and_leakage_probe(self) -> None:
        set_seed(123)
        x = torch.randn(4, 12, 200)
        y_seg = torch.softmax(torch.randn(4, 6, 200), dim=1)
        y_task = torch.randint(0, 2, (4, 5)).float()

        # 1. DenseBlackBox & DenseMultiTask forward/backward + MC uncertainty
        for mtype, comp_seg in (("dense_blackbox", False), ("dense_multitask", True)):
            cfg = {"model": {"type": mtype, "base_channels": 16, "num_concepts": 6}}
            m = build_dense_model(cfg)
            m.train()
            out = m(x, concept_targets=y_seg)
            self.assertEqual(out["task_logits"].shape, (4, 5))
            crit = DenseSoftSegLoss(n_mc_samples=2, compute_seg=comp_seg, use_heteroscedastic=False)
            losses = crit(out, y_seg, y_task)
            losses["total"].backward()

            m.eval()
            bn_m = m.unet.stem[1]
            rm_before = bn_m.running_mean.clone()
            unc_m = m.predict_with_uncertainty(x[:2], n_mc_epistemic=3, use_bf16=False)
            self.assertEqual(unc_m["task_probs_mean"].shape, (2, 5))
            self.assertEqual(unc_m["task_probs_std"].shape, (2, 5))
            self.assertTrue(torch.equal(bn_m.running_mean, rm_before))

        # 2. DenseSoftSegCBM with detach_concepts=True blocks task gradient into concept_proj
        cfg_det = {"model": {"type": "dense_cbm", "base_channels": 16, "num_concepts": 6, "detach_concepts": True}}
        m_det = build_dense_model(cfg_det)
        m_det.train()
        out_det = m_det(x, concept_targets=y_seg)
        out_det["task_logits"].sum().backward()
        self.assertIsNone(m_det.concept_proj.weight.grad)

        # 3. Leakage probe & bootstrap CI smoke test
        class _DummyDenseDS(torch.utils.data.Dataset):
            def __init__(self, n: int = 24):
                g = np.random.default_rng(7)
                self.x = g.standard_normal((n, 12, 100)).astype(np.float32)
                raw = g.random((n, 6, 100)).astype(np.float32)
                self.seg = raw / raw.sum(axis=1, keepdims=True)
                self.y = np.zeros((n, 5), dtype=np.float32)
                for c in range(5):
                    self.y[c::2, c] = 1.0
            def __len__(self): return len(self.x)
            def __getitem__(self, i):
                return {"signal": torch.from_numpy(self.x[i]), "seg": torch.from_numpy(self.seg[i]),
                        "pathology": torch.from_numpy(self.y[i]), "record_id": i}

        dl = DataLoader(_DummyDenseDS(24), batch_size=8)
        m_cem = build_dense_model({"model": {"type": "dense_cem", "base_channels": 16, "num_concepts": 6, "emb_size": 4}})
        ev = evaluate_dense(m_cem, dl, "cpu", WAVE6_NAMES, use_bf16=False, compute_bootstrap=True)
        self.assertIn("pathology/macro_auroc_ci95_lo", ev)
        self.assertIn("pathology/macro_ece", ev)
        self.assertIn("pathology/macro_brier", ev)
        tunc = evaluate_dense_task_uncertainty(m_cem, dl, "cpu", n_mc_epistemic=3, use_bf16=False)
        self.assertIn("uncertainty/task_error_detection_auroc", tunc)
        self.assertIn("pathology/mc_ece", tunc)
        lk = evaluate_dense_leakage_probe(m_cem, dl, dl, "cpu", use_bf16=False)
        self.assertIn("leakage/bottleneck_excess_auroc", lk)

        # 4. PathologyCBM with detach_concepts=True blocks task gradient into concept_head
        pm = build_pathology_model("cbm", base_channels=16, detach_concepts=True)
        pm.train()
        plog, _ = pm(torch.randn(4, 12, 200))
        plog.sum().backward()
        self.assertIsNone(pm.concept_head.weight.grad)

        # 5. Bootstrap helper sanity
        yt = np.tile(np.array([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], dtype=np.float32), (10, 1))
        yp = np.clip(yt * 0.8 + 0.1, 0.0, 1.0)
        bci = bootstrap_multilabel_auroc(yt, yp, ["NORM", "MI", "STTC", "CD", "HYP"], n_boot=50, seed=0)
        self.assertAlmostEqual(bci["pathology/macro_auroc_ci95_lo"], 1.0, places=5)

    def test_external_georgia_preprocessing_and_intervals(self) -> None:
        # 1. Lead canonicalization
        perm_names = ["v6", "II", "aVR", "I", "III", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5"]
        raw = np.arange(12 * 100, dtype=np.float32).reshape(12, 100)
        canon = canonicalize_leads(raw, perm_names)
        self.assertEqual(canon.shape, (12, 100))
        self.assertTrue(np.allclose(canon[0], raw[3]))  # I
        self.assertTrue(np.allclose(canon[1], raw[1]))  # II
        self.assertTrue(np.allclose(canon[3], raw[2]))  # aVR
        with self.assertRaises(ValueError):
            canonicalize_leads(raw[:11], CANONICAL_LEADS[:11])

        # 2. 500 Hz -> 100 Hz preprocessing + 60 Hz suppression + edge-pad for short signals
        fs = 500
        t = np.arange(fs * 10, dtype=np.float32) / fs
        ecg_like = np.sin(2.0 * np.pi * 1.2 * t) + 0.5 * np.sin(2.0 * np.pi * 60.0 * t)
        sig_500 = np.tile(ecg_like, (12, 1)).astype(np.float32)
        sig_500[0, 100] = np.nan
        out_100 = preprocess_to_dense_100hz(sig_500, fs=500, target_sr=100, target_sec=10.0)
        self.assertEqual(out_100.shape, (12, 1000))
        self.assertTrue(np.isfinite(out_100).all())
        self.assertAlmostEqual(float(out_100[1].mean()), 0.0, places=4)
        self.assertAlmostEqual(float(out_100[1].std()), 1.0, delta=0.05)

        short_100 = preprocess_to_dense_100hz(sig_500[:, :2500], fs=500, target_sr=100, target_sec=10.0)
        self.assertEqual(short_100.shape, (12, 1000))

        # 3. SNOMED-CT -> PTB-XL 5-superclass mapping
        self.assertEqual(map_snomed_to_superclasses(["426783006"]).tolist(), [1, 0, 0, 0, 0])         # NSR only -> NORM
        self.assertEqual(map_snomed_to_superclasses(["426783006", "164889003"]).tolist(), [0, 0, 0, 0, 0])  # AF excludes NORM
        self.assertEqual(map_snomed_to_superclasses(["164909002"]).tolist(), [0, 0, 0, 1, 0])         # LBBB -> CD
        self.assertEqual(map_snomed_to_superclasses(["164873001", "59931005"]).tolist(), [0, 0, 1, 0, 1])  # LVH + TInv -> STTC+HYP

        # 4. Wave-span clinical interval extraction on synthetic periodic wave6 cycle (60 bpm)
        cycle = np.array(
            [0] * 10 + [1] * 6 + [2] * 10 + [3] * 10 + [4] * 20 + [5] * 44,
            dtype=np.int64,
        )  # 100 samples = 1.0 s -> PR=160ms, QRS=100ms, QT=400ms
        seq = np.tile(cycle, 10)[:1000]
        info = extract_wave_spans_and_intervals(seq, fs=100)
        self.assertEqual(info["n_beats"], 10)
        self.assertAlmostEqual(info["pred_hr_bpm"], 60.0, delta=1.0)
        self.assertAlmostEqual(info["qrs_ms"], 100.0, delta=1.0)
        self.assertAlmostEqual(info["pr_ms"], 160.0, delta=1.0)
        self.assertAlmostEqual(info["qt_ms"], 400.0, delta=1.0)
        self.assertAlmostEqual(info["p_present_beat_frac"], 1.0, places=5)
        self.assertAlmostEqual(info["canonical_transition_rate"], 1.0, places=5)

    def test_explorer_georgia_and_ptbxl_endpoints(self) -> None:
        exp_dir = REPO_ROOT / "explorer"
        if str(exp_dir) not in sys.path:
            sys.path.insert(0, str(exp_dir))
        import app as exp_app  # noqa: E402

        if not exp_app._has_georgia():
            self.skipTest("Georgia dataset symlink not present")

        ds_payload = exp_app.list_datasets()
        ds_ids = [d["id"] for d in ds_payload["datasets"]]
        self.assertIn("ptbxl", ds_ids)
        self.assertIn("georgia", ds_ids)

        rec_list = exp_app.list_records(limit=10, fold="0_clean", dataset="georgia")
        self.assertEqual(rec_list["dataset"], "georgia")
        self.assertGreater(rec_list["total"], 8000)
        self.assertEqual(rec_list["record_ids"][:3], ["E00021", "E00005", "E10019"])

        rec_ga = exp_app.get_record("E00021", dataset="georgia")
        self.assertEqual(rec_ga["dataset"], "georgia")
        self.assertFalse(rec_ga["has_soft_seg_gt"])
        self.assertEqual(len(rec_ga["signal"]), 12)

        dense_runs = exp_app.discover_dense_runs()
        if "dense_cem_s42" in dense_runs:
            dreq = exp_app.DenseInferRequest(
                ecg_id="E10019",
                dataset="georgia",
                model_id="dense_cem_s42",
                compare_model_id="dense_cbm_detached_s42" if "dense_cbm_detached_s42" in dense_runs else None,
                blackbox_model_id="dense_blackbox_s42" if "dense_blackbox_s42" in dense_runs else None,
            )
            dres = exp_app.dense_infer(dreq)
            self.assertEqual(dres["dataset"], "georgia")
            self.assertIsNone(dres["gt_probs"])
            self.assertIn("qrs_ms", dres["intervals"])
            self.assertGreater(dres["intervals"]["qrs_ms"], 120.0)

    def test_vercel_exact_intervention_math(self) -> None:
        exp_dir = REPO_ROOT / "explorer"
        if str(exp_dir) not in sys.path:
            sys.path.insert(0, str(exp_dir))
        import build_vercel  # noqa: E402

        torch.manual_seed(0)
        x = torch.randn(2, 12, 120)
        int_dict = {0: 1.0, 2: 0.0, 4: 1.0, 7: 0.0}
        int_labels = torch.zeros(2, 10)
        int_mask = torch.zeros(2, 10)
        for k, v in int_dict.items():
            int_labels[:, k] = v
            int_mask[:, k] = 1.0

        for mtype in ("cem", "cbm"):
            cfg = self._base_cfg(mtype)
            cfg["data"]["delineator"] = "soft_seg"
            cfg["model"]["concept_layer"]["mask_unsupervised_concepts"] = True
            model = build_model(cfg).eval()
            head = build_vercel._export_window_head(model)
            sw_entry, xb_np = build_vercel._compute_window_sweep_with_export(model, cfg, x.numpy(), "cpu")

            with torch.no_grad():
                pt_out = model.intervene(torch.from_numpy(xb_np), int_labels, int_mask)

            inactive = set(head.get("inactive_concepts", []))
            for bi in range(2):
                logit = float(head["bias"])
                c_probs = sw_entry["concept_probs"][bi]
                if mtype == "cem":
                    for k in range(10):
                        p_eff = 0.0 if k in inactive else int_dict.get(k, c_probs[k])
                        logit += p_eff * sw_entry["a_pos"][bi][k] + (1.0 - p_eff) * sw_entry["a_neg"][bi][k]
                else:
                    v_zero = float(np.exp(-20.0))
                    for k in range(10):
                        if k in inactive:
                            p_eff, v_eff = 0.0, 0.0
                        elif k in int_dict:
                            p_eff, v_eff = int_dict[k], v_zero
                        else:
                            p_eff, v_eff = c_probs[k], sw_entry["c_vars"][bi][k]
                        logit += head["w_prob"][k] * p_eff + (head["w_var"][k] * v_eff if head["use_uncertainty"] else 0.0)
                exp_prob = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -30.0, 30.0))))
                self.assertAlmostEqual(float(pt_out[bi, 0].item()), exp_prob, delta=5e-3)

    def test_explorer_precalc_fastpath_and_georgia_fallback(self) -> None:
        exp_dir = REPO_ROOT / "explorer"
        if str(exp_dir) not in sys.path:
            sys.path.insert(0, str(exp_dir))
        import app as exp_app  # noqa: E402

        pre_dir = REPO_ROOT / "explorer" / "vercel" / "data"
        self.assertTrue((pre_dir / "manifest.json").exists())

        # Verify pre-calculated fast path works on curated PTB-XL & Georgia records
        sw_ga = exp_app.sweep(exp_app.SweepRequest(ecg_id="E10019", dataset="georgia", stride=25))
        self.assertEqual(sw_ga["dataset"], "georgia")
        self.assertEqual(sw_ga["stride"], 25)
        self.assertIn("seg_spans", exp_app.dense_infer(
            exp_app.DenseInferRequest(ecg_id="9", dataset="ptbxl", model_id="dense_cem_s42")
        ))

        # Verify full Georgia fallback when raw ECG_GEORGIA_DIR is absent
        orig_root = exp_app.GEORGIA_ROOT
        try:
            exp_app.GEORGIA_ROOT = REPO_ROOT / "_nonexistent_georgia_dir"
            self.assertFalse(exp_app._has_georgia_raw())
            self.assertTrue(exp_app._has_georgia_precalc())
            self.assertIn("georgia", [d["id"] for d in exp_app.list_datasets()["datasets"]])
            self.assertEqual(exp_app.health()["georgia_mode"], "precalc")

            recs = exp_app.list_records(dataset="georgia", fold="0_clean")
            self.assertGreaterEqual(len(recs["record_ids"]), 3)
            rec = exp_app.get_record("E00021", dataset="georgia")
            self.assertEqual(rec["dataset"], "georgia")
            self.assertEqual(len(rec["signal"]), 12)

            inf = exp_app.infer(
                exp_app.InferRequest(
                    ecg_id="E00021", dataset="georgia", start=1000,
                    model_id="cem_softseg", compare_model_id="cbm_softseg_masked",
                    interventions={0: 1.0}, include_epistemic=True,
                )
            )
            self.assertEqual(inf["dataset"], "georgia")
            self.assertIn("compare", inf)

            dres = exp_app.dense_infer(
                exp_app.DenseInferRequest(
                    ecg_id="E10019", dataset="georgia", model_id="dense_cem_s42",
                    compare_model_id="dense_cbm_detached_s42", blackbox_model_id="dense_blackbox_s42",
                    include_epistemic=True, intervene_mode="ablate", intervene_concepts=["QRS"],
                )
            )
            self.assertEqual(dres["dataset"], "georgia")
            self.assertIn("pathology", dres)
            self.assertTrue(exp_app.get_external_benchmark()["available"])
        finally:
            exp_app.GEORGIA_ROOT = orig_root

    def test_numpy_converter_and_custom_dataset_explorer(self) -> None:
        import json
        import shutil
        import tempfile

        exp_dir = REPO_ROOT / "explorer"
        if str(exp_dir) not in sys.path:
            sys.path.insert(0, str(exp_dir))
        import app as exp_app  # noqa: E402
        import convert_numpy as cnp  # noqa: E402

        rng = np.random.default_rng(7)
        t_500 = np.linspace(0.0, 10.0, 5000, endpoint=False, dtype=np.float32)
        beat_500 = 0.08 * np.sin(2 * np.pi * 1.2 * t_500) + 0.01 * rng.standard_normal(5000).astype(np.float32)
        arr_3d = np.broadcast_to(beat_500[None, :, None], (2, 5000, 12)).copy()

        t_250 = np.linspace(0.0, 10.0, 2500, endpoint=False, dtype=np.float32)
        arr_2d_250 = np.broadcast_to(np.sin(2 * np.pi * 1.1 * t_250)[None, :], (12, 2500)).copy()
        arr_1d = beat_500.copy()

        tmpdir = Path(tempfile.mkdtemp(prefix="ecg_numpy_conv_"))
        orig_precalc = exp_app.PRECALC_DIR
        try:
            npy_3d = tmpdir / "batch.npy"
            np.save(npy_3d, arr_3d)
            meta_csv = tmpdir / "meta.csv"
            meta_csv.write_text("ecg_id,dx,age,sex,split\ncase_a,NORM,52,M,cohort1\ncase_b,MI,64,F,cohort2\n")

            res1 = cnp.convert_numpy_to_explorer(
                npy_3d,
                dataset_id="my_numpy",
                dataset_label="My NumPy Cohort",
                out_dir=tmpdir / "out",
                fs=500,
                channel_axis="auto",
                meta_path=meta_csv,
                run_mc=False,
                device="cpu",
            )
            self.assertEqual(res1["n_converted"], 2)
            self.assertEqual(res1["record_ids"], ["case_a", "case_b"])

            npz_2d = tmpdir / "sub.npz"
            np.savez(npz_2d, signal=arr_2d_250)
            res2 = cnp.convert_numpy_to_explorer(
                npz_2d,
                dataset_id="my_numpy",
                out_dir=tmpdir / "out",
                fs=250,
                append=True,
                run_mc=False,
                device="cpu",
            )
            self.assertEqual(res2["n_converted"], 1)

            npy_1d = tmpdir / "lead2.npy"
            np.save(npy_1d, arr_1d)
            res3 = cnp.convert_numpy_to_explorer(
                npy_1d,
                dataset_id="my_numpy",
                out_dir=tmpdir / "out",
                fs=500,
                single_lead="II",
                append=True,
                run_mc=False,
                device="cpu",
            )
            self.assertEqual(res3["n_converted"], 1)

            exp_json = json.loads((tmpdir / "out" / "records" / "my_numpy_case_a.json").read_text())
            self.assertEqual(exp_json["record"]["downsample"], 4)
            self.assertEqual(exp_json["record"]["n_samples_ds"], 1250)
            self.assertIn("cem_softseg", exp_json["sweeps"])
            self.assertIn("dense_cem_s42", exp_json["dense"])
            self.assertEqual(len(exp_json["dense"]["dense_cem_s42"]["interventions_win"]["ablate:QRS"]), 10)

            exp_app.PRECALC_DIR = tmpdir / "out"
            ds_ids = [d["id"] for d in exp_app.list_datasets()["datasets"]]
            self.assertIn("my_numpy", ds_ids)
            self.assertIn("my_numpy", exp_app.health()["datasets"])

            lst = exp_app.list_records(dataset="my_numpy", fold="cohort1")
            self.assertEqual(lst["record_ids"], ["case_a"])
            rec = exp_app.get_record("case_a", dataset="my_numpy")
            self.assertEqual(rec["dataset"], "my_numpy")
            self.assertEqual(len(rec["signal"]), 12)

            sw = exp_app.sweep(exp_app.SweepRequest(ecg_id="case_a", dataset="my_numpy", stride=25))
            self.assertEqual(sw["dataset"], "my_numpy")
            inf = exp_app.infer(
                exp_app.InferRequest(
                    ecg_id="case_a", dataset="my_numpy", start=1000,
                    model_id="cem_softseg", interventions={0: 1.0},
                )
            )
            self.assertEqual(inf["dataset"], "my_numpy")
            dres = exp_app.dense_infer(
                exp_app.DenseInferRequest(
                    ecg_id="case_a", dataset="my_numpy", model_id="dense_cem_s42",
                    intervene_mode="ablate", intervene_concepts=["QRS"],
                )
            )
            self.assertEqual(dres["dataset"], "my_numpy")

            removed = cnp.remove_dataset_from_explorer("my_numpy", tmpdir / "out")
            self.assertEqual(removed, 4)
            self.assertNotIn("my_numpy", [d["id"] for d in exp_app.list_datasets()["datasets"]])
        finally:
            exp_app.PRECALC_DIR = orig_precalc
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_explorer_two_part_slider_and_segmentation_figures(self) -> None:
        import re
        exp_dir = REPO_ROOT / "explorer"
        if str(exp_dir) not in sys.path:
            sys.path.insert(0, str(exp_dir))
        import app as exp_app  # noqa: E402

        html = (exp_dir / "index.html").read_text(encoding="utf-8")
        # Visual Introduction (Act 00: Clinical ECG, CBM vs. CEM, Gap & RQ1-RQ4)
        for marker in (
            'id="act-intro"', 'id="intro-tabs"', 'data-intro-panel="clinical"',
            'data-intro-panel="cbm-cem"', 'data-intro-panel="gap-rqs"',
        ):
            self.assertIn(marker, html)
        # Stage 1 (Founding Task): Window-level Heartbeat Completeness CBM/CEM & Slider
        for marker in ('id="part-traditional-cbm"', 'id="signal-section"', 'id="window-slider"', 'id="slider-concept-strip"', 'id="pipeline-section"'):
            self.assertIn(marker, html)
        # Stage 2 (Primary Paradigm): 10 ms Dense Soft-Segmentation + Pathology + vs. NeuroKit2
        for marker in (
            'id="part-dense-seg"', 'id="act-segment"', 'id="dense-seg-section"',
            'id="act-nk2"', 'id="nk2-audit-table"', 'id="seg-show-nk2"',
            'id="figures-section"', 'id="seg-figures-gallery"', 'id="figure-lightbox"',
        ):
            self.assertIn(marker, html)
        self.assertLess(html.index('id="act-intro"'), html.index('id="part-traditional-cbm"'))
        self.assertLess(html.index('id="part-traditional-cbm"'), html.index('id="part-dense-seg"'))
        self.assertLess(html.index('id="window-slider"'), html.index('id="act-segment"'))
        self.assertLess(html.index('id="part-dense-seg"'), html.index('id="act-nk2"'))

        # Verify GET /nk2-audits serves both fold-10 audits cleanly
        nk2_res = exp_app.get_nk2_audits()
        self.assertTrue(nk2_res["available"])
        self.assertIn("nk2_failure_audit", nk2_res)
        self.assertIn("ptbxl_noisy_audit", nk2_res)

        # Verify FastAPI mounts /assets and all 8 figure images (including NK2/noisy audits) exist
        mount_paths = {getattr(r, "path", "") for r in exp_app.app.routes}
        self.assertIn("/assets", mount_paths)
        asset_srcs = re.findall(r'src="/assets/([^"]+)"', html)
        self.assertGreaterEqual(len(asset_srcs), 8)
        self.assertIn("nk2_failure_cases.png", asset_srcs)
        self.assertIn("ptbxl_noisy_comparison.png", asset_srcs)
        for fname in asset_srcs:
            self.assertTrue((REPO_ROOT / "assets" / fname).is_file(), f"Missing asset {fname}")

        # Verify static Vercel HTML rewrites /assets/ -> ./assets/, bundles all 8 images + nk2_audits.json
        v_html = (exp_dir / "vercel" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('src="/assets/', v_html)
        v_srcs = re.findall(r'src="\./assets/([^"]+)"', v_html)
        self.assertEqual(set(v_srcs), set(asset_srcs))
        for fname in v_srcs:
            self.assertTrue((exp_dir / "vercel" / "assets" / fname).is_file(), f"Missing vercel asset {fname}")
        self.assertTrue((exp_dir / "vercel" / "data" / "nk2_audits.json").is_file())
        self.assertTrue((exp_dir / "vercel" / "data" / "records" / "ptbxl_3582.json").is_file())
        self.assertTrue((exp_dir / "vercel" / "data" / "records" / "ptbxl_8263.json").is_file())

    def test_dense_concept_simplex_and_mutual_exclusivity_constraints(self) -> None:
        from dense_seg import (
            DenseSoftSegCBM,
            DenseSoftSegCEM,
            DenseSoftSegLoss,
            WAVE6_NAMES,
            _apply_dense_intervention,
            compute_mutual_exclusivity_loss,
            compute_mutual_exclusivity_metrics,
        )

        torch.manual_seed(7)
        B, K, T = 2, 6, 40
        x = torch.randn(B, 12, T)
        seg = torch.softmax(torch.randn(B, K, T) * 2.5, dim=1)
        y = torch.randint(0, 2, (B, 5)).float()

        # 1. Simplex constraint & temperature sharpening on both DenseSoftSegCBM & DenseSoftSegCEM
        for cls in (DenseSoftSegCBM, DenseSoftSegCEM):
            m_std = cls(in_channels=12, base_channels=16, num_concepts=K, concept_temperature=1.0).eval()
            m_sharp = cls(in_channels=12, base_channels=16, num_concepts=K, concept_temperature=0.5).eval()
            m_sharp.load_state_dict(m_std.state_dict())  # verifies 100% state_dict compatibility

            out_std = m_std(x)
            out_sharp = m_sharp(x)
            for out in (out_std, out_sharp):
                p = out["concept_probs"]
                self.assertTrue(torch.all(p >= 0.0) and torch.all(p <= 1.0))
                self.assertTrue(torch.allclose(p.sum(dim=1), torch.ones(B, T), atol=1e-5))

            m_std_aud = compute_mutual_exclusivity_metrics(out_std["concept_probs"], "wave6")
            m_sharp_aud = compute_mutual_exclusivity_metrics(out_sharp["concept_probs"], "wave6")
            self.assertLess(m_std_aud["seg/simplex_max_err"], 1e-5)
            self.assertLessEqual(m_sharp_aud["seg/mutex_coactivation"], m_std_aud["seg/mutex_coactivation"] + 1e-6)

            # 2. Single-channel HARD force (P=1.0) MUST zero all 5 mutually exclusive concepts
            il = torch.zeros(B, K, T)
            im = torch.zeros(B, K, T)
            il[:, 0, 5:15] = 1.0
            im[:, 0, 5:15] = 1.0
            forced = m_std.intervene(x, il, im)["concept_probs"]
            self.assertTrue(torch.allclose(forced[:, 0, 5:15], torch.ones(B, 10), atol=1e-6))
            self.assertTrue(torch.allclose(forced[:, 1:, 5:15], torch.zeros(B, K - 1, 10), atol=1e-6))
            self.assertTrue(torch.allclose(forced.sum(dim=1), torch.ones(B, T), atol=1e-5))

            # 3. Single-channel PARTIAL intervention (P=0.7) keeps P=0.7 and redistributes 0.3 over other concepts
            il_p = torch.zeros(B, K, T)
            im_p = torch.zeros(B, K, T)
            il_p[:, 0, 15:25] = 0.7
            im_p[:, 0, 15:25] = 1.0
            part = m_std.intervene(x, il_p, im_p)["concept_probs"]
            self.assertTrue(torch.allclose(part[:, 0, 15:25], torch.full((B, 10), 0.7), atol=1e-5))
            self.assertTrue(torch.allclose(part[:, 1:, 15:25].sum(dim=1), torch.full((B, 10), 0.3), atol=1e-5))
            self.assertTrue(torch.allclose(part.sum(dim=1), torch.ones(B, T), atol=1e-5))

            # 4. Single-channel ABLATION (QRS=0.0) zeroes QRS and preserves simplex
            il_a = torch.zeros(B, K, T)
            im_a = torch.zeros(B, K, T)
            im_a[:, 2, 25:35] = 1.0
            abl = m_std.intervene(x, il_a, im_a)["concept_probs"]
            self.assertTrue(torch.allclose(abl[:, 2, 25:35], torch.zeros(B, 10), atol=1e-6))
            self.assertTrue(torch.allclose(abl.sum(dim=1), torch.ones(B, T), atol=1e-5))

        # 5. Fallback to baseline TP when ablating the only active (1.0) wave
        c_only_qrs = torch.zeros(1, K, 4)
        c_only_qrs[:, 2, :] = 1.0
        lv_dummy = torch.zeros(1, K, 4)
        im_qrs = torch.zeros(1, K, 4)
        im_qrs[:, 2, :] = 1.0
        p_fb, _ = _apply_dense_intervention(c_only_qrs, lv_dummy, torch.zeros_like(c_only_qrs), im_qrs)
        self.assertTrue(torch.allclose(p_fb[:, 2, :], torch.zeros(1, 4), atol=1e-6))
        self.assertTrue(torch.allclose(p_fb[:, 5, :], torch.ones(1, 4), atol=1e-6))

        # 6. Differentiable mutual-exclusivity & disjoint-wave loss
        p_onehot = torch.zeros(1, K, 4)
        p_onehot[:, 0, :] = 1.0
        p_disjoint = torch.zeros(1, K, 4)
        p_disjoint[:, 0, :] = 0.5  # P
        p_disjoint[:, 2, :] = 0.5  # QRS (physiologically disjoint with P)
        self.assertAlmostEqual(float(compute_mutual_exclusivity_loss(p_onehot).item()), 0.0, places=6)
        self.assertGreater(float(compute_mutual_exclusivity_loss(p_disjoint).item()), 0.5)

        m_train = DenseSoftSegCEM(in_channels=12, base_channels=16, num_concepts=K).train()
        crit = DenseSoftSegLoss(lambda_mutex=0.1, lambda_disjoint=0.2, concept_mode="wave6")
        out_tr = m_train(x, concept_targets=seg)
        losses = crit(out_tr, seg, y)
        self.assertIn("seg_mutex", losses)
        self.assertGreaterEqual(float(losses["seg_mutex"].item()), 0.0)
        losses["total"].backward()

    def test_dense_background_blank_concept_and_aliases(self) -> None:
        from dense_seg import (
            BACKGROUND_CONCEPT_IDX,
            BACKGROUND_CONCEPT_NAME,
            WAVE6_DISPLAY_LABELS,
            WAVE6_NAMES,
            get_dense_concept_names,
            resolve_background_concept_idx,
            resolve_dense_concept_name,
        )

        self.assertEqual(BACKGROUND_CONCEPT_NAME, "TP")
        self.assertEqual(BACKGROUND_CONCEPT_IDX, 5)
        self.assertEqual(WAVE6_NAMES[BACKGROUND_CONCEPT_IDX], "TP")
        self.assertIn("Blank", WAVE6_DISPLAY_LABELS["TP"])

        fid24 = get_dense_concept_names("fiducial24")
        self.assertEqual(resolve_background_concept_idx(WAVE6_NAMES), 5)
        self.assertEqual(resolve_background_concept_idx(fid24), 23)
        for alias in ("TP", "tp", "BG", "background", "blank", "baseline", "isoelectric"):
            self.assertEqual(resolve_dense_concept_name(alias, WAVE6_NAMES), "TP")
            self.assertEqual(resolve_dense_concept_name(alias, fid24), "tp")

        exp_dir = REPO_ROOT / "explorer"
        if str(exp_dir) not in sys.path:
            sys.path.insert(0, str(exp_dir))
        import app as exp_app  # noqa: E402

        # Verify Explorer HTML + Vercel HTML expose Blank/BG (TP) toggle and labels
        for p in (exp_dir / "index.html", exp_dir / "vercel" / "index.html"):
            h = p.read_text(encoding="utf-8")
            self.assertIn('id="seg-show-bg"', h)
            self.assertIn("Blank/BG", h)
        js = (exp_dir / "static" / "main.js").read_text(encoding="utf-8")
        self.assertIn("TP (Blank/BG)", js)
        self.assertIn("TP (BG)", js)

        # Verify dense_infer accepts "blank" / "BG" aliases cleanly and enforces strict mutual exclusivity
        dres = exp_app.dense_infer(
            exp_app.DenseInferRequest(
                ecg_id="9", dataset="ptbxl", model_id="dense_cem_s42",
                intervene_mode="force", intervene_concepts=["blank"],
            )
        )
        self.assertIn("concept_display_labels", dres)
        self.assertIn("Blank", dres["concept_display_labels"]["TP"])
        self.assertTrue(all(v == 1.0 for v in dres["concept_probs"]["TP"]))
        for w in ("P", "PQ", "QRS", "ST", "T"):
            self.assertTrue(all(v == 0.0 for v in dres["concept_probs"][w]))

    def test_dense_linear_task_head_ablation(self) -> None:
        from dense_seg import (
            DenseLinearCEMTaskHead,
            DenseLinearLatentTaskHead,
            DenseLinearMaskTaskHead,
            DenseMaskTaskHead,
            build_dense_model,
        )

        x = torch.randn(2, 12, 128)
        il = torch.zeros(2, 6, 128)
        il[:, 2, :] = 1.0
        im = torch.zeros(2, 6, 128)
        im[:, 2, :20] = 1.0

        for mtype, expected_cls in (
            ("dense_cbm", DenseLinearMaskTaskHead),
            ("dense_cem", DenseLinearCEMTaskHead),
            ("dense_multitask", DenseLinearLatentTaskHead),
            ("dense_blackbox", DenseLinearLatentTaskHead),
        ):
            cfg = {"model": {"type": mtype, "base_channels": 16, "num_concepts": 6, "emb_size": 8, "task_head": "linear"}}
            m = build_dense_model(cfg).eval()
            self.assertIsInstance(m.task_head, expected_cls)
            # Strictly a single nn.Linear module with zero Conv1d / non-linear activations inside task_head
            submods = [mod for mod in m.task_head.modules() if mod is not m.task_head]
            self.assertEqual(len(submods), 1)
            self.assertIsInstance(submods[0], torch.nn.Linear)

            out = m(x)
            self.assertEqual(out["task_logits"].shape, (2, 5))
            unc = m.predict_with_uncertainty(x, n_mc_epistemic=3, n_mc_aleatoric=4, use_bf16=False)
            self.assertEqual(unc["task_probs_mean"].shape, (2, 5))
            if mtype in ("dense_cbm", "dense_cem"):
                io = m.intervene(x, il, im)
                self.assertEqual(io["task_logits"].shape, (2, 5))

        # Default task_head preserves non-linear DenseMaskTaskHead
        m_def = build_dense_model({"model": {"type": "dense_cbm", "base_channels": 16}}).eval()
        self.assertIsInstance(m_def.task_head, DenseMaskTaskHead)

    def test_revision_bug_regressions_temp_loss_uncertainty_and_multiforce(self) -> None:
        from dense_seg import DenseSoftSegCBM, DenseSoftSegCEM, DenseSoftSegLoss

        # 1. DenseSoftSegLoss scales CE logits by concept_temperature
        logits = torch.tensor([[[2.0, -1.0], [0.5, 1.5], [-1.0, 0.2]]])  # (1, 3, 2)
        seg_tgt = torch.tensor([[[0.8, 0.1], [0.15, 0.7], [0.05, 0.2]]])
        out = {
            "task_logits": torch.zeros(1, 5),
            "concept_logits": logits,
            "concept_probs": torch.softmax(logits / 0.5, dim=1),
            "concept_log_vars": torch.zeros_like(logits),
        }
        crit_t1 = DenseSoftSegLoss(use_heteroscedastic=False, lambda_mutex=0.0, lambda_disjoint=0.0, concept_temperature=1.0)
        crit_t05 = DenseSoftSegLoss(use_heteroscedastic=False, lambda_mutex=0.0, lambda_disjoint=0.0, concept_temperature=0.5)
        l1 = crit_t1(out, seg_tgt, torch.zeros(1, 5))["seg_ce"].item()
        l05 = crit_t05(out, seg_tgt, torch.zeros(1, 5))["seg_ce"].item()
        self.assertNotAlmostEqual(l1, l05, places=3)
        expected_ce = float(-(seg_tgt * torch.log_softmax(logits / 0.5, dim=1)).sum(dim=1).mean().item())
        self.assertAlmostEqual(l05, expected_ce, places=5)

        # 2. predict_with_uncertainty accepts 2D (B, T) mask, zeros all channels on hard force,
        #    and zeroes ablated channel aleatoric std while keeping unmasked variance valid
        x = torch.randn(1, 12, 64)
        il_force = torch.zeros(1, 6, 64)
        il_force[:, 2, :] = 1.0
        im_2d = torch.ones(1, 64)

        il_ablate = torch.zeros(1, 6, 64)
        im_ablate = torch.zeros(1, 6, 64)
        im_ablate[:, 3, :] = 1.0  # ablate ST -> 0

        for m in (
            DenseSoftSegCBM(in_channels=12, base_channels=16, num_concepts=6).eval(),
            DenseSoftSegCEM(in_channels=12, base_channels=16, num_concepts=6, emb_size=8).eval(),
        ):
            u_force = m.predict_with_uncertainty(
                x, n_mc_epistemic=3, n_mc_aleatoric=8,
                intervene_labels=il_force, intervene_mask=im_2d, use_bf16=False,
            )
            self.assertEqual(float(u_force["concept_aleatoric"].max().item()), 0.0)
            self.assertEqual(float(u_force["concept_epistemic"].max().item()), 0.0)

            u_abl = m.predict_with_uncertainty(
                x, n_mc_epistemic=3, n_mc_aleatoric=8,
                intervene_labels=il_ablate, intervene_mask=im_ablate, use_bf16=False,
            )
            self.assertEqual(float(u_abl["concept_aleatoric"][:, 3, :].max().item()), 0.0)
            self.assertGreater(float(u_abl["concept_aleatoric"][:, 2, :].max().item()), 0.0)

        # 3. Explorer multi-concept force splits simplex evenly instead of dropping earlier concepts
        exp_dir = REPO_ROOT / "explorer"
        if str(exp_dir) not in sys.path:
            sys.path.insert(0, str(exp_dir))
        import app as exp_app  # noqa: E402

        dres = exp_app.dense_infer(
            exp_app.DenseInferRequest(
                ecg_id="9", dataset="ptbxl", model_id="dense_cem_s42",
                intervene_mode="force", intervene_concepts=["P", "QRS"],
            )
        )
        self.assertTrue(all(abs(v - 0.5) < 1e-3 for v in dres["concept_probs"]["P"]))
        self.assertTrue(all(abs(v - 0.5) < 1e-3 for v in dres["concept_probs"]["QRS"]))
        for w in ("PQ", "ST", "T", "TP"):
            self.assertTrue(all(v == 0.0 for v in dres["concept_probs"][w]))

        # 4. DenseMultiTask.predict_with_uncertainty safely handles n_mc_aleatoric <= 0
        from dense_seg import DenseMultiTask
        mt = DenseMultiTask(in_channels=12, base_channels=16, num_concepts=6).eval()
        u_mt = mt.predict_with_uncertainty(x, n_mc_epistemic=2, n_mc_aleatoric=0, use_bf16=False)
        self.assertTrue(torch.isfinite(u_mt["concept_aleatoric"]).all())
        self.assertEqual(float(u_mt["concept_aleatoric"].max().item()), 0.0)

        # 5. Explorer _build_precalc_dense_entry handles multi-concept force/ablate and updates std_line
        synthetic_precalc = {
            "dense": {
                "dense_cem_s42": {
                    "model_type": "dense_cem",
                    "has_seg": True,
                    "supports_interventions": True,
                    "concept_names": ["P", "PQ", "QRS", "ST", "T", "TP"],
                    "concept_probs": {
                        "P":   [0.4, 0.2],
                        "PQ":  [0.1, 0.1],
                        "QRS": [0.3, 0.4],
                        "ST":  [0.1, 0.1],
                        "T":   [0.05, 0.1],
                        "TP":  [0.05, 0.1],
                    },
                    "concept_stds": {k: [0.06, 0.06] for k in ("P", "PQ", "QRS", "ST", "T", "TP")},
                    "mean_std_timeline": [0.06, 0.06],
                    "base_pathology": {"NORM": 0.5, "MI": 0.1, "STTC": 0.1, "CD": 0.1, "HYP": 0.1},
                    "pathology_std":  {"NORM": 0.01, "MI": 0.01, "STTC": 0.01, "CD": 0.01, "HYP": 0.01},
                    "interventions": {"force:P": {"NORM": 0.9}},
                }
            }
        }
        pf = exp_app._build_precalc_dense_entry(
            synthetic_precalc, "dense_cem_s42", True, "force", ["P", "QRS"], None
        )
        self.assertEqual(pf["concept_probs"]["P"], [0.5, 0.5])
        self.assertEqual(pf["concept_probs"]["QRS"], [0.5, 0.5])
        self.assertEqual(pf["mean_std_timeline"], [0.0, 0.0])
        self.assertEqual(pf["pathology"]["NORM"], 0.5)  # multi-concept skips single-concept shift

        pa = exp_app._build_precalc_dense_entry(
            synthetic_precalc, "dense_cem_s42", True, "ablate", ["P", "QRS"], None
        )
        self.assertEqual(pa["concept_probs"]["P"], [0.0, 0.0])
        self.assertEqual(pa["concept_probs"]["QRS"], [0.0, 0.0])
        for t_idx in (0, 1):
            self.assertAlmostEqual(sum(pa["concept_probs"][k][t_idx] for k in pa["concept_names"]), 1.0, places=2)
        self.assertEqual(pa["mean_std_timeline"], [0.04, 0.04])  # 4 remaining channels * 0.06 / 6

        # 6. Helper regressions: NK2 multi-lead candidate scoring & Georgia family-key resolver
        exp_dir = REPO_ROOT / "experiments"
        if str(exp_dir) not in sys.path:
            sys.path.insert(0, str(exp_dir))
        import audit_nk2_failures as nk_aud  # noqa: E402
        import plot_external_georgia as peg  # noqa: E402

        self.assertGreater(
            nk_aud._score_nk2_multilead_candidate(12, 12, 12, "II"),
            nk_aud._score_nk2_multilead_candidate(40, 40, 40, "V5"),
        )
        self.assertEqual(peg._resolve_family_key({"dense_cem_s43": {}}, "dense_cem"), "dense_cem_s43")


if __name__ == "__main__":
    unittest.main()
