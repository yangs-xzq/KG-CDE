"""Target-domain evaluator for KG-CDE checkpoints (Houston, Pavia, HyRANK)."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from compile_rs_dikg import array_sha256
from hsi_data_loader import DATASET_DEFAULTS, HSIPatchCube
from model import KGCDEModel


def fast_roc_auc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_bin, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(s, kind="mergesort")
    s_s, y_s = s[order], y[order]
    n = len(s_s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_s[j] == s_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y_s == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_full_metrics(truth: np.ndarray, logits: np.ndarray, dataset: str):
    ds_cfg = DATASET_DEFAULTS[dataset]
    no_w_idx = ds_cfg["no_water_idx"]
    auc_pairs = ds_cfg["auc_pairs"]
    n_cls = int(logits.shape[1])

    pred = logits.argmax(axis=1)
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(cm, (truth, pred), 1)
    tp = cm.diagonal().astype(np.float64)
    fp, fn = cm.sum(axis=0) - tp, cm.sum(axis=1) - tp

    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)

    oa = float((pred == truth).mean())
    aa_all = float(rec.mean())
    aa_bal = float(rec[no_w_idx].mean())
    mf1_all = float(f1.mean())
    mf1_bal = float(f1[no_w_idx].mean())

    total = float(cm.sum())
    observed = float(np.trace(cm)) / total
    expected = float(np.dot(cm.sum(1).astype(np.float64), cm.sum(0).astype(np.float64))) / (total * total)
    kappa = (observed - expected) / (1.0 - expected) if expected < 1.0 else 0.0

    def pair_auc(a: int, b: int) -> float:
        m = (truth == a) | (truth == b)
        return fast_roc_auc((truth[m] == b).astype(np.int64), logits[m, b] - logits[m, a])

    return {
        "oa": oa,
        "aa_all": aa_all,
        "aa_bal": aa_bal,
        "mf1_all": mf1_all,
        "mf1_bal": mf1_bal,
        "kappa": kappa,
        "auc_p0": pair_auc(auc_pairs[0][0], auc_pairs[0][1]),
        "auc_p1": pair_auc(auc_pairs[1][0], auc_pairs[1][1]),
        "auc_p2": pair_auc(auc_pairs[2][0], auc_pairs[2][1]),
        "per_class_recall": rec.tolist(),
        "per_class_f1": f1.tolist(),
        "confusion_matrix": cm.tolist(),
    }


def eval_one_checkpoint(
    ckpt_path: Path,
    kg_npz: Path,
    target_cube: HSIPatchCube,
    dataset: str,
    device: torch.device,
    batch_size: int = 4096,
    eval_evid_scale_override: float = None,
):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ck["metadata"]
    backbone = meta["backbone"]
    seed = int(meta["seed"])
    patch_size = int(meta["patch_size"])
    n_bands = int(meta["n_bands"])
    assert patch_size == target_cube.patch_size
    assert n_bands == target_cube.n_bands

    eval_evid_scale = (
        eval_evid_scale_override if eval_evid_scale_override is not None else meta.get("eval_evid_scale", None)
    )
    model = KGCDEModel(
        kg_npz_path=str(kg_npz),
        backbone=backbone,
        n_bands=n_bands,
        patch_size=patch_size,
        embed_dim=512,
        token_dim=96,
        deterministic_pool=False,
        spec_head_mode=meta["spec_head_mode"],
        sph_moe_alpha=float(meta["sph_moe_alpha"]),
        use_scene_albedo=bool(meta.get("use_scene_albedo", True)),
        eval_evid_scale=eval_evid_scale,
        force_r_local=bool(meta.get("force_r_local", False)),
        enable_cf_evid=bool(meta.get("enable_cf_evid", False)),
        cf_js_weight=float(meta.get("cf_js_weight", 0.50)),
        cf_inv_weight=float(meta.get("cf_inv_weight", 0.25)),
        chan_scale=float(meta.get("chan_scale", 1.3)),
    )
    model.load_state_dict(ck["state_dict"])
    for key, buf_name in (
        ("m_evid_sha256", "M_evid"),
        ("a_pos_sha256", "A_pos"),
        ("a_conf_sha256", "A_conf"),
        ("c_conf_sha256", "C_conf"),
        ("r_mod_sha256", "r_mod"),
    ):
        if meta.get(key) is not None:
            assert array_sha256(getattr(model, buf_name).detach().cpu().numpy()) == meta[key]
    model.to(device).eval()

    n_pix = len(target_cube.y_np)
    all_idx = torch.arange(n_pix, device=device)
    logits_list, logits3d_list, logitskg_list, logitssph_list, a_evid_list, r_spec_list = [], [], [], [], [], []
    with torch.inference_mode():
        for start in range(0, n_pix, batch_size):
            xb, rn_b, _ = target_cube.get_batch_by_indices(all_idx[start : start + batch_size])
            out = model(xb, rn_b)
            logits_list.append(out["logits"].cpu().numpy())
            logits3d_list.append(out["logits_3d"].cpu().numpy())
            if out["logits_kg"] is not None:
                logitskg_list.append(out["logits_kg"].cpu().numpy())
            if out["logits_sph"] is not None:
                logitssph_list.append(out["logits_sph"].cpu().numpy())
            if out["a_evid"] is not None:
                a_evid_list.append(out["a_evid"].cpu().numpy())
            if out["r_spec"] is not None:
                r_spec_list.append(out["r_spec"].cpu().numpy())

    logits = np.concatenate(logits_list, axis=0)
    logits_3d = np.concatenate(logits3d_list, axis=0)
    truth = target_cube.y_np
    m = compute_full_metrics(truth, logits, dataset=dataset)
    m["oa_3d"] = float((logits_3d.argmax(axis=1) == truth).mean())
    m["oa_kg"] = float((np.concatenate(logitskg_list, axis=0).argmax(axis=1) == truth).mean()) if logitskg_list else None
    m["oa_sph"] = float((np.concatenate(logitssph_list, axis=0).argmax(axis=1) == truth).mean()) if logitssph_list else None

    kg_audit = None
    if a_evid_list:
        A_ev = np.concatenate(a_evid_list, axis=0)
        M_ev = model.M_evid.detach().cpu().numpy()
        pos_mask = M_ev[truth] > 0.5
        pos_mean = float(A_ev[pos_mask].mean()) if np.any(pos_mask) else 0.0
        neg_mean = float(A_ev[~pos_mask].mean()) if np.any(~pos_mask) else 0.0
        kg_audit = {
            "target_pos_evid_act": pos_mean,
            "target_neg_evid_act": neg_mean,
            "target_evid_gap": pos_mean - neg_mean,
            "sat_hi_frac": float((A_ev > 0.99).mean()),
            "sat_lo_frac": float((A_ev < 0.01).mean()),
            "r_spec_all": None,
            "r_spec_spec_nodes": None,
            "r_spec_spat_nodes": None,
        }
        if r_spec_list:
            R_sp = np.concatenate(r_spec_list, axis=0)
            with np.load(kg_npz, allow_pickle=False) as kd:
                r_mod_orig = kd["r_mod"].astype(np.float32)
            spec_idx = r_mod_orig > 0.75
            spat_idx = r_mod_orig < 0.50
            kg_audit["r_spec_all"] = float(R_sp.mean())
            kg_audit["r_spec_spec_nodes"] = float(R_sp[:, spec_idx].mean()) if np.any(spec_idx) else None
            kg_audit["r_spec_spat_nodes"] = float(R_sp[:, spat_idx].mean()) if np.any(spat_idx) else None

    return {
        "dataset": dataset,
        "backbone": backbone,
        "norm_mode": target_cube.norm_mode,
        "seed": seed,
        "split_protocol": meta.get("split_protocol"),
        "split_sha256": meta.get("split_sha256"),
        "n_train": meta.get("n_train"),
        "checkpoint": str(ckpt_path),
        "trainable_params": meta.get("trainable_params"),
        "dynamic_gates": meta.get("dynamic_gates"),
        "kg_audit": kg_audit,
        **m,
    }


def write_reports(results, out_dir: Path, dataset: str) -> str:
    ds_cfg = DATASET_DEFAULTS[dataset]
    short_names = ds_cfg["short_names"]
    auc_labels = [x[2] for x in ds_cfg["auc_pairs"]]

    seen = set()
    split_sha_by_seed = defaultdict(set)
    for r in results:
        sd = int(r["seed"])
        if sd in seen:
            raise ValueError(f"Duplicate checkpoint for seed={sd}")
        seen.add(sd)
        if r.get("split_sha256"):
            split_sha_by_seed[sd].add(r["split_sha256"])
    for sd, shas in sorted(split_sha_by_seed.items()):
        assert len(shas) == 1, f"Split SHA mismatch on seed={sd}: {shas}"

    rs = sorted(results, key=lambda x: x["seed"])
    bb = rs[0]["backbone"]
    sp_lbl = rs[0].get("split_protocol", "stratified_80_20")

    metric_keys = ["oa", "oa_3d", "aa_all", "aa_bal", "mf1_all", "mf1_bal", "kappa", "auc_p0", "auc_p1", "auc_p2"]
    summary = {"model": "KG-CDE", "n_seeds": len(rs), "params": rs[0]["trainable_params"]}
    for k in metric_keys:
        vals = np.array([x[k] for x in rs], dtype=np.float64) * 100.0
        summary[f"{k}_mean"] = float(vals.mean())
        summary[f"{k}_std"] = float(vals.std(ddof=0))
    for opt_k in ("oa_kg", "oa_sph"):
        ovals = [x[opt_k] * 100.0 for x in rs if x.get(opt_k) is not None]
        summary[f"{opt_k}_mean"] = float(np.mean(ovals)) if ovals else None
        summary[f"{opt_k}_std"] = float(np.std(ovals, ddof=0)) if ovals else None
    summary["per_class_recall_mean"] = (np.array([x["per_class_recall"] for x in rs]) * 100.0).mean(axis=0).tolist()
    summary["per_class_f1_mean"] = (np.array([x["per_class_f1"] for x in rs]) * 100.0).mean(axis=0).tolist()
    summary["cm_mean"] = np.mean([x["confusion_matrix"] for x in rs], axis=0).tolist()

    auds = [x["kg_audit"] for x in rs if x.get("kg_audit") is not None]
    if auds:
        def _opt_mean(key):
            vals = [a[key] for a in auds if a.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        summary["kg_audit_mean"] = {
            "target_pos_evid_act": float(np.mean([a["target_pos_evid_act"] for a in auds])),
            "target_neg_evid_act": float(np.mean([a["target_neg_evid_act"] for a in auds])),
            "target_evid_gap": float(np.mean([a["target_evid_gap"] for a in auds])),
            "sat_hi_frac": _opt_mean("sat_hi_frac"),
            "sat_lo_frac": _opt_mean("sat_lo_frac"),
            "r_spec_all": _opt_mean("r_spec_all"),
            "r_spec_spec_nodes": _opt_mean("r_spec_spec_nodes"),
            "r_spec_spat_nodes": _opt_mean("r_spec_spat_nodes"),
        }
    else:
        summary["kg_audit_mean"] = None

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{dataset}_eval_full.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "dataset": dataset,
                "backbone": bb,
                "norm_mode": "pixel_l2",
                "summary": summary,
                "runs": rs,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    with (out_dir / f"{dataset}_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model", "n_seeds", "params",
                "OA_mean", "OA_std", "AA_all_mean", "AA_all_std", "AA_bal_mean", "AA_bal_std",
                "mF1_all_mean", "mF1_all_std", "mF1_bal_mean", "mF1_bal_std", "Kappa_mean", "Kappa_std",
                auc_labels[0], auc_labels[1], auc_labels[2],
            ]
            + [f"Rec_{c}" for c in short_names]
            + [f"F1_{c}" for c in short_names]
        )
        w.writerow(
            [
                "KG-CDE", summary["n_seeds"], summary["params"],
                f"{summary['oa_mean']:.2f}", f"{summary['oa_std']:.2f}",
                f"{summary['aa_all_mean']:.2f}", f"{summary['aa_all_std']:.2f}",
                f"{summary['aa_bal_mean']:.2f}", f"{summary['aa_bal_std']:.2f}",
                f"{summary['mf1_all_mean']:.2f}", f"{summary['mf1_all_std']:.2f}",
                f"{summary['mf1_bal_mean']:.2f}", f"{summary['mf1_bal_std']:.2f}",
                f"{summary['kappa_mean']:.2f}", f"{summary['kappa_std']:.2f}",
                f"{summary['auc_p0_mean']:.2f}", f"{summary['auc_p1_mean']:.2f}", f"{summary['auc_p2_mean']:.2f}",
            ]
            + [f"{v:.2f}" for v in summary["per_class_recall_mean"]]
            + [f"{v:.2f}" for v in summary["per_class_f1_mean"]]
        )

    title_ds = {
        "houston": "Houston 2013 -> 2018",
        "pavia": "Pavia University -> Pavia Centre",
        "hyrank": "HyRANK Dioni -> Loukia",
    }[dataset]
    kg_s = f"{summary['oa_kg_mean']:.2f}+/-{summary['oa_kg_std']:.2f}" if summary["oa_kg_mean"] is not None else "-"
    sph_s = f"{summary['oa_sph_mean']:.2f}+/-{summary['oa_sph_std']:.2f}" if summary["oa_sph_mean"] is not None else "-"
    md = [
        f"# {title_ds} KG-CDE Evaluation (backbone=`{bb}`, split=`{sp_lbl}`, seeds={len(rs)})",
        "",
        f"| Model | Seeds | Params | 3D-Only OA | KG-Only OA | Sph-Only OA | OA (%) | AA (%) | mF1 (%) | Kappa (%) | {auc_labels[0]} | {auc_labels[1]} | {auc_labels[2]} |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| KG-CDE | {summary['n_seeds']} | {summary['params']:,} | "
        f"{summary['oa_3d_mean']:.2f}+/-{summary['oa_3d_std']:.2f} | {kg_s} | {sph_s} | "
        f"{summary['oa_mean']:.2f}+/-{summary['oa_std']:.2f} | "
        f"{summary['aa_bal_mean']:.2f}+/-{summary['aa_bal_std']:.2f} | "
        f"{summary['mf1_bal_mean']:.2f}+/-{summary['mf1_bal_std']:.2f} | "
        f"{summary['kappa_mean']:.2f}+/-{summary['kappa_std']:.2f} | "
        f"{summary['auc_p0_mean']:.2f} | {summary['auc_p1_mean']:.2f} | {summary['auc_p2_mean']:.2f} |",
        "",
        "## Per-Seed Metrics (%)",
        "",
        "| Seed | OA | AA | mF1 | Kappa |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rs:
        md.append(
            f"| {r['seed']} | {r['oa']*100:.2f} | {r['aa_bal']*100:.2f} | {r['mf1_bal']*100:.2f} | {r['kappa']*100:.2f} |"
        )
    md += [
        "",
        "## Per-Class Mean Recall / F1 (%)",
        "",
        "| " + " | ".join(short_names) + " |",
        "| " + " | ".join([":---:"] * len(short_names)) + " |",
        "| " + " | ".join(f"{rec:.1f}/{f1:.1f}" for rec, f1 in zip(summary["per_class_recall_mean"], summary["per_class_f1_mean"])) + " |",
    ]
    md_text = "\n".join(md) + "\n"
    (out_dir / f"{dataset}_summary.md").write_text(md_text, encoding="utf-8")
    return md_text


def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluate KG-CDE checkpoints on a target HSI scene.")
    p.add_argument("--dataset", choices=["houston", "pavia", "hyrank"], required=True)
    p.add_argument("--exp-root", type=Path, required=True)
    p.add_argument("--target-image", type=Path, required=True)
    p.add_argument("--target-label", type=Path, required=True)
    p.add_argument("--kg-npz", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--eval-evid-scale", type=float, default=None)
    args = p.parse_args(argv)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device(args.device)

    ckpts = sorted(args.exp_root.rglob("model.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No model.pt found under {args.exp_root}")

    first_meta = torch.load(ckpts[0], map_location="cpu", weights_only=False)["metadata"]
    patch_size = int(first_meta.get("patch_size", 13))
    pad_mode = str(first_meta.get("pad_mode", "symmetric"))
    exclude_water_norm = bool(first_meta.get("exclude_water_norm", args.dataset in ("pavia", "hyrank")))
    equalize_toa = bool(first_meta.get("equalize_toa", args.dataset == "hyrank"))
    expected_bands = int(DATASET_DEFAULTS[args.dataset]["n_bands"])

    print(f"Loading target {args.dataset} (patch={patch_size}, ckpts={len(ckpts)}) ...", flush=True)
    target_cube = HSIPatchCube(
        image_path=args.target_image,
        label_path=args.target_label,
        patch_size=patch_size,
        pad_mode=pad_mode,
        expected_bands=expected_bands,
        device=device,
        exclude_water_norm=exclude_water_norm,
        equalize_toa=equalize_toa,
    )

    results = []
    for ck in ckpts:
        r = eval_one_checkpoint(
            ck,
            args.kg_npz,
            target_cube,
            args.dataset,
            device,
            batch_size=args.batch_size,
            eval_evid_scale_override=args.eval_evid_scale,
        )
        results.append(r)
        gap_s = f" | gap={r['kg_audit']['target_evid_gap']:+.3f}" if r["kg_audit"] is not None else ""
        print(
            f"[KG-CDE | s={r['seed']:3d}] OA={r['oa']*100:5.2f}%  AA={r['aa_bal']*100:5.2f}%  "
            f"mF1={r['mf1_bal']*100:5.2f}%  Kappa={r['kappa']*100:5.2f}%{gap_s}",
            flush=True,
        )

    md_text = write_reports(results, args.out_dir, dataset=args.dataset)
    print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()
