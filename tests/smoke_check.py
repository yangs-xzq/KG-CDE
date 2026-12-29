"""Offline CPU smoke checks for the KG-CDE training and evaluation pipeline.

Uses synthetic data and deterministic SHA-256 mock text embeddings so it runs without
CLIP downloads or benchmark .mat files. Passing these checks verifies code wiring,
shapes, gradients, and invariants, NOT benchmark accuracy.
"""
import py_compile
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.io import savemat
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compile_rs_dikg import compile_rs_dikg_to_npz
import evaluate_target
from hsi_data_loader import compute_scaled_raw_norm, equalize_toa_pseudo_reflectance
from model import KGCausalDisentangler, KGCDEModel, compute_scale_invariant_field_and_cache
import run_suite
import train as train_mod


def _make_batch(n=7, b=48, p=13, scale=1.0, seed=0, num_classes=7):
    g = torch.Generator().manual_seed(seed)
    raw = torch.rand((n, b, p, p), generator=g) * scale + 0.05 * scale
    raw[:, :, : p // 2, : p // 2] *= 0.12
    raw[:, :, 0, :] = 0.0
    raw[:, :, :, 0] = 0.0
    rn = torch.linalg.vector_norm(raw, dim=1, keepdim=True)
    x_l2 = torch.where(rn > 0, raw / rn.clamp(min=1e-12), torch.zeros_like(raw))
    rn = torch.where(rn > 0, rn / float(rn[rn > 0].median().item()), torch.zeros_like(rn))
    return x_l2, rn, torch.arange(n) % num_classes


def main():
    t0 = time.time()

    # 1. Byte-compile all public Python modules
    for pyf in sorted(ROOT.glob("*.py")):
        py_compile.compile(str(pyf), doraise=True)
    print("[OK 1] Syntax check passed for all top-level modules.")

    with tempfile.TemporaryDirectory(prefix="kg_cde_smoke_") as td:
        tmp = Path(td)
        npz_map = {}
        for ds in ("houston", "pavia", "hyrank"):
            out_npz = tmp / f"rs_dikg_{ds}.npz"
            compile_rs_dikg_to_npz(ROOT / "rs_dikg.json", out_npz, dataset=ds, mock_encoder=True)
            npz_map[ds] = out_npz

        # 2. Parameter counts, shapes, gradients, and conv1 BN isolation across all 3 datasets
        specs = [
            ("houston", "ms_3d", 48, "conv1d", 7, 1369077),
            ("pavia", "d_res3d", 102, "spherical", 7, 2627948),
            ("hyrank", "ms_3d", 176, "conv1d", 12, 3950348),
        ]
        for ds, bb, nb, sm, nc, exp_params in specs:
            recipe = train_mod.DATASET_RECIPES[ds]
            m = KGCDEModel(
                str(npz_map[ds]),
                backbone=bb,
                n_bands=nb,
                spec_head_mode=sm,
                sph_moe_alpha=recipe["sph_moe_alpha"],
                eval_evid_scale=recipe["eval_evid_scale"],
                force_r_local=recipe["force_r_local"],
                enable_cf_evid=recipe["enable_cf_evid"],
                chan_scale=recipe["chan_scale"],
            )
            p_cnt = sum(p.numel() for p in m.parameters() if p.requires_grad)
            assert p_cnt == exp_params, f"{ds} param mismatch: got={p_cnt}, expected={exp_params}"

            xb, rnb, yb = _make_batch(nc, nb, scale=2000.0 if ds != "houston" else 1.0, seed=11, num_classes=nc)
            if ds == "hyrank":
                m.set_bce_pos_weight(torch.full((m.n_evid,), 2.0))
            m.train()
            o1 = m(xb, rnb, return_mid=True)
            o2 = m(xb, rnb)
            bns = [mod for mod in m.visual.conv1.modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)]
            snap = [(mod.running_mean.clone(), mod.running_var.clone()) for mod in bns]
            assert o1["logits"].shape == (nc, nc)
            assert o1["m_sup"].shape == (nc, 16)
            assert float((o1["m_sup"].detach().sum(dim=-1) - 1.0).abs().max()) < 1e-5
            l_sup, _ = m.compute_supervised_loss(o1, yb)
            l_cons = m.compute_consistency_loss(o1, o2)
            l_cf, _ = m.compute_cfde_loss(xb, rnb, o1, yb, adv_eps=0.05)
            loss = l_sup + 0.5 * l_cons + 0.25 * l_cf
            if m.sph_head is not None:
                loss = loss + torch.nn.functional.cross_entropy(m.sph_head(xb, raw_norm=rnb), yb)
            loss.backward()
            for mod, (rm0, rv0) in zip(bns, snap):
                assert torch.equal(mod.running_mean, rm0) and torch.equal(mod.running_var, rv0)
            for name, param in m.named_parameters():
                if param.requires_grad:
                    assert param.grad is not None and torch.isfinite(param.grad).all(), f"Non-finite grad: {ds}/{name}"
            print(f"[OK 2] {ds}/{bb}/{sm}: params={p_cnt:,}, shapes, grads, and BN isolation verified.")

        # 3. Scale invariance, preprocessing invariance, aff_cache equivalence, and M_kg==1 zero-adv-leak
        x1, rn1, _ = _make_batch(7, 48, scale=1.0, seed=17)
        x8k, rn8k, _ = _make_batch(7, 48, scale=8000.0, seed=17)
        m_inv = KGCDEModel(str(npz_map["houston"]), backbone="ms_3d", n_bands=48).eval()
        with torch.inference_mode():
            err_scale = float((m_inv(x1, rn1)["logits"] - m_inv(x8k, rn8k)["logits"]).abs().max())
            assert err_scale < 1e-4
            _, cache = compute_scale_invariant_field_and_cache(x1, rn1)
            hm = m_inv.visual.forward_mid(x1)
            zv = torch.nn.functional.normalize(m_inv.visual.forward_head(hm), dim=-1)
            assert torch.equal(
                m_inv.center_affinity(x1, hm, zv, raw_norm=rn1, aff_cache=cache),
                m_inv.center_affinity(x1, hm, zv, raw_norm=rn1, aff_cache=None),
            )
        hm_s = torch.randn(7, 16, 12, 4, 4)
        mk = torch.full_like(hm_s, 0.5)
        mk[:, :, :, 1:3, 1:3] = 1.0
        y_mix = torch.tensor([0, 0, 1, 1, 2, 2, 3])
        c_conf = torch.zeros((7, 7))
        c_conf[0, 1] = c_conf[1, 0] = 1.0
        torch.manual_seed(0)
        _, h_no = KGCausalDisentangler.expand_domain_sensitive(
            hm_s, mk, y=y_mix, grad_h=torch.randn_like(hm_s), adv_eps=0.0, c_conf=c_conf
        )
        torch.manual_seed(0)
        _, h_ad = KGCausalDisentangler.expand_domain_sensitive(
            hm_s, mk, y=y_mix, grad_h=torch.randn_like(hm_s), adv_eps=0.1, c_conf=c_conf
        )
        assert float((h_ad[mk == 1.0] - h_no[mk == 1.0]).abs().max()) == 0.0
        rng = np.random.default_rng(7)
        c_hy = rng.uniform(400.0, 4000.0, size=(24, 24, 176)).astype(np.float32)
        assert float(np.max(np.abs(equalize_toa_pseudo_reflectance(c_hy) - equalize_toa_pseudo_reflectance(c_hy * 1.6)))) < 1e-5
        assert float(np.max(np.abs(compute_scaled_raw_norm(c_hy, exclude_water=True) - compute_scaled_raw_norm(c_hy * 0.2, exclude_water=True)))) < 1e-5
        print(f"[OK 3] Scale invariance (err={err_scale:.2e}), aff_cache exactness, and M_kg adversarial isolation verified.")

        # 4. End-to-end synthetic Houston and Pavia training (--smoke) + evaluation report generation
        for ds, nb, nc in (("houston", 48, 7), ("pavia", 102, 7)):
            cube_np = rng.uniform(0.1, 1.0, size=(28, 28, nb)).astype(np.float32)
            gt = np.zeros((28, 28), dtype=np.int64)
            idx = 0
            for c in range(1, nc + 1):
                for _ in range(15):
                    gt[2 + idx // 20, 2 + idx % 20] = c
                    idx += 1
            s_img, s_gt = tmp / f"{ds}_src.mat", tmp / f"{ds}_src_gt.mat"
            t_img, t_gt = tmp / f"{ds}_tgt.mat", tmp / f"{ds}_tgt_gt.mat"
            savemat(str(s_img), {"ori_data": cube_np})
            savemat(str(s_gt), {"map": gt})
            savemat(str(t_img), {"ori_data": cube_np * 1.5})
            savemat(str(t_gt), {"map": gt})

            exp_dir, eval_dir = tmp / f"runs_{ds}", tmp / f"eval_{ds}"
            train_mod.main([
                "--dataset", ds, "--seed", "11", "--batch-size", "8", "--strict-det",
                "--source-image", str(s_img), "--source-label", str(s_gt),
                "--kg-npz", str(npz_map[ds]), "--out", str(exp_dir / "seed_11"),
                "--device", "cpu", "--smoke", "--overwrite",
            ])
            evaluate_target.main([
                "--dataset", ds, "--exp-root", str(exp_dir),
                "--target-image", str(t_img), "--target-label", str(t_gt),
                "--kg-npz", str(npz_map[ds]), "--out-dir", str(eval_dir),
                "--device", "cpu", "--batch-size", "64",
            ])
            assert (eval_dir / f"{ds}_summary.md").exists()
            assert (eval_dir / f"{ds}_summary.csv").exists()
            assert (eval_dir / f"{ds}_eval_full.json").exists()
        assert run_suite.DATASET_RECIPES["houston"]["default_seeds"] == [11, 21, 31, 41, 51]
        assert run_suite.DATASET_RECIPES["pavia"]["default_seeds"] == [11, 21, 31, 41, 91]
        assert run_suite.DATASET_RECIPES["hyrank"]["default_seeds"] == [11, 21, 31, 41, 51]
        print("[OK 4] End-to-end synthetic train (--smoke, --strict-det) + evaluate_target passed for houston & pavia.")

    print(f"\nALL SMOKE CHECKS PASSED in {time.time() - t0:.2f}s (synthetic CPU check only).")


if __name__ == "__main__":
    main()
