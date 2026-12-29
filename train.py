"""Source-only training entry point for KG-CDE (Houston, Pavia, HyRANK)."""
import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from compile_rs_dikg import array_sha256
from hsi_data_loader import DATASET_DEFAULTS, HSIPatchCube
from model import KGCDEModel, compute_scene_log_albedo
from srf_aug import SRFSpectralDomainAug

DATASET_RECIPES = {
    "houston": {
        "backbone": "ms_3d",
        "spec_head_mode": "conv1d",
        "sph_moe_alpha": 0.0,
        "optimizer": "adam",
        "lr": 1e-3,
        "min_lr": 1e-5,
        "weight_decay": 1e-4,
        "batch_size": 16,
        "epochs": 30,
        "ema_decay": 0.996,
        "amp": "none",
        "consist_weight": 0.5,
        "cfde_weight": 0.35,
        "cfde_adv_eps": 0.10,
        "proto_loss_weight": 0.30,
        "label_smoothing": 0.03,
        "cf_js_weight": 0.50,
        "cf_inv_weight": 0.25,
        "chan_scale": 1.3,
        "power_balance_rho": 1.0,
        "kg_pos_weight": False,
        "force_r_local": False,
        "enable_cf_evid": False,
        "eval_evid_scale": 0.0,
        "spatial_aug": False,
        "clean_anchor": False,
        "swap_p": 0.0,
        "exclude_water_norm": False,
        "equalize_toa": False,
        "skip_bn_recal": False,
        "default_seeds": [11, 21, 31, 41, 51],
    },
    "pavia": {
        "backbone": "d_res3d",
        "spec_head_mode": "spherical",
        "sph_moe_alpha": 0.45,
        "optimizer": "adamw",
        "lr": 6e-4,
        "min_lr": 1e-5,
        "weight_decay": 1e-2,
        "batch_size": 256,
        "epochs": 8,
        "ema_decay": 0.992,
        "amp": "bf16",
        "consist_weight": 0.5,
        "cfde_weight": 0.25,
        "cfde_adv_eps": 0.045,
        "proto_loss_weight": 0.30,
        "label_smoothing": 0.03,
        "cf_js_weight": 0.50,
        "cf_inv_weight": 0.25,
        "chan_scale": 1.3,
        "power_balance_rho": 0.22,
        "kg_pos_weight": False,
        "force_r_local": False,
        "enable_cf_evid": False,
        "eval_evid_scale": None,
        "spatial_aug": True,
        "clean_anchor": False,
        "swap_p": 0.80,
        "exclude_water_norm": True,
        "equalize_toa": False,
        "skip_bn_recal": True,
        "default_seeds": [11, 21, 31, 41, 91],
    },
    "hyrank": {
        "backbone": "ms_3d",
        "spec_head_mode": "conv1d",
        "sph_moe_alpha": 0.0,
        "optimizer": "adamw",
        "lr": 6e-4,
        "min_lr": 1e-5,
        "weight_decay": 1e-2,
        "batch_size": 128,
        "epochs": 16,
        "ema_decay": 0.992,
        "amp": "bf16",
        "consist_weight": 0.5,
        "cfde_weight": 0.20,
        "cfde_adv_eps": 0.04,
        "proto_loss_weight": 0.30,
        "label_smoothing": 0.03,
        "cf_js_weight": 0.50,
        "cf_inv_weight": 0.25,
        "chan_scale": 1.3,
        "power_balance_rho": 0.50,
        "kg_pos_weight": True,
        "force_r_local": True,
        "enable_cf_evid": True,
        "eval_evid_scale": 0.0,
        "spatial_aug": True,
        "clean_anchor": True,
        "swap_p": 0.75,
        "exclude_water_norm": True,
        "equalize_toa": True,
        "skip_bn_recal": True,
        "default_seeds": [11, 21, 31, 41, 51],
    },
}


def set_deterministic(seed: int, strict: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = strict
    torch.backends.cudnn.benchmark = not strict
    if torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32 = not strict
        torch.backends.cuda.matmul.allow_tf32 = not strict
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest" if strict else "high")
    torch.use_deterministic_algorithms(strict)


def digest_state(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode("utf-8"))
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class SpatialContextAug:
    """Outer-context swap with optional illumination/BRDF spectral jitter and exposure jitter."""

    def __init__(
        self,
        n_bands: int,
        swap_p: float = 0.80,
        cores=(1, 3, 5),
        spectral_amp: float = 0.0,
        band_jitter: float = 0.0,
        additive_noise: float = 0.0,
        rn_gain_range=(0.65, 1.55),
        rn_gamma_range=(0.90, 1.10),
    ):
        self.swap_p = float(swap_p)
        self.cores = tuple(int(k) for k in cores)
        self.spectral_amp = float(spectral_amp)
        self.band_jitter = float(band_jitter)
        self.additive_noise = float(additive_noise)
        self.rn_gain_range = rn_gain_range
        self.rn_gamma_range = rn_gamma_range

        t = torch.linspace(0.0, math.pi, int(n_bands))
        basis = torch.stack([torch.cos(t), torch.sin(t), torch.cos(2.0 * t), torch.sin(2.0 * t)], dim=0)
        decay = torch.tensor([1.0, 1.0, 0.5, 0.5], dtype=basis.dtype).unsqueeze(1)
        self.scaled_basis = basis * decay
        self._dist_cache = {}
        self._basis_cache = {}

    def _get_dist(self, H: int, W: int, device: torch.device):
        key = (H, W, device)
        item = self._dist_cache.get(key)
        if item is None:
            c = H // 2
            yy, xx = torch.meshgrid(
                torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij"
            )
            dist = torch.maximum((yy - c).abs(), (xx - c).abs())
            rads_lut = torch.tensor([k // 2 for k in self.cores], device=device)
            item = (dist, rads_lut)
            self._dist_cache[key] = item
        return item

    def _get_basis(self, device: torch.device, dtype: torch.dtype):
        key = (device, dtype)
        b = self._basis_cache.get(key)
        if b is None:
            b = self.scaled_basis.to(device=device, dtype=dtype)
            self._basis_cache[key] = b
        return b

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, raw_norm: torch.Tensor):
        N, B, H, W = x.shape
        out_x, out_rn = x, raw_norm
        if self.swap_p > 0.0 and N >= 2:
            do_swap = torch.rand(N, device=x.device) < self.swap_p
            if bool(do_swap.any()):
                dist, rads_lut = self._get_dist(H, W, x.device)
                perm = torch.randperm(N, device=x.device)
                rad_idx = torch.randint(0, len(self.cores), (N,), device=x.device)
                rads = rads_lut[rad_idx]
                keep4 = ((dist.unsqueeze(0) <= rads.view(N, 1, 1)) | (~do_swap.view(N, 1, 1))).unsqueeze(1)
                out_x = torch.where(keep4, out_x, out_x[perm])
                out_rn = torch.where(keep4, out_rn, out_rn[perm])

        valid_x = torch.linalg.vector_norm(out_x, dim=1, keepdim=True) > 1e-6
        if self.spectral_amp > 0.0 or self.band_jitter > 0.0 or self.additive_noise > 0.0:
            if self.spectral_amp > 0.0:
                basis = self._get_basis(x.device, x.dtype)
                coeffs = torch.empty((N, basis.shape[0]), device=x.device, dtype=x.dtype).uniform_(-1.0, 1.0)
                curve = coeffs @ basis
                curve = curve / curve.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
                gain = (1.0 + self.spectral_amp * curve).clamp(min=0.85, max=1.15)
            else:
                gain = torch.ones((N, B), device=x.device, dtype=x.dtype)
            if self.band_jitter > 0.0:
                jitter = (1.0 + torch.randn((N, B), device=x.device, dtype=x.dtype) * self.band_jitter).clamp(0.95, 1.05)
                gain = gain * jitter
            out_x = out_x * gain.unsqueeze(-1).unsqueeze(-1)
            if self.additive_noise > 0.0:
                out_x = out_x + torch.randn_like(out_x) * self.additive_noise
            new_n = torch.linalg.vector_norm(out_x, dim=1, keepdim=True).clamp(min=1e-8)
            out_x = torch.where(valid_x, out_x / new_n, torch.zeros_like(out_x))

        if self.rn_gain_range is not None:
            valid = (out_rn > 0.0) & valid_x
            lg = torch.empty((N, 1, 1, 1), device=x.device, dtype=out_rn.dtype).uniform_(
                math.log(self.rn_gain_range[0]), math.log(self.rn_gain_range[1])
            )
            gam = torch.empty((N, 1, 1, 1), device=x.device, dtype=out_rn.dtype).uniform_(*self.rn_gamma_range)
            rn_j = out_rn.clamp(min=1e-6).pow(gam) * lg.exp()
            out_rn = torch.where(valid, rn_j.clamp(min=1e-6), torch.zeros_like(out_rn))

        if torch.rand((), device="cpu").item() < 0.5:
            out_x, out_rn = torch.flip(out_x, [-1]), torch.flip(out_rn, [-1])
        if torch.rand((), device="cpu").item() < 0.5:
            out_x, out_rn = torch.flip(out_x, [-2]), torch.flip(out_rn, [-2])
        k_rot = int(torch.randint(0, 4, (), device="cpu").item())
        if k_rot > 0:
            out_x = torch.rot90(out_x, k_rot, [-2, -1])
            out_rn = torch.rot90(out_rn, k_rot, [-2, -1])
        return out_x, out_rn


def calibrate_temp_source_only(
    val_logits: torch.Tensor,
    val_y: torch.Tensor,
    t_min: float = 0.05,
    t_max: float = 5.0,
) -> float:
    """Source-only class-balanced LBFGS temperature calibration."""
    vl = val_logits.detach().float()
    vy = val_y.to(vl.device)
    n_cls = int(vl.shape[1])
    cnt = torch.bincount(vy, minlength=n_cls).float().clamp(min=1.0)
    sw = (1.0 / cnt)[vy]
    sw = sw / sw.mean().clamp(min=1e-8)

    log_t = nn.Parameter(torch.zeros(1, device=vl.device))
    opt = torch.optim.LBFGS([log_t], lr=0.2, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = (F.cross_entropy(vl / log_t.exp().clamp(t_min, t_max), vy, reduction="none") * sw).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(t_min, t_max).item())


@torch.no_grad()
def compute_source_core_means(
    cube: HSIPatchCube,
    train_idx: torch.Tensor,
    num_classes: int,
    core_rad: int = 1,
    batch_size: int = 4096,
):
    sums = None
    alb_sums = torch.zeros(num_classes, device=cube.device, dtype=torch.float32)
    counts = torch.zeros(num_classes, device=cube.device, dtype=torch.float32)
    n = int(train_idx.shape[0])
    for s in range(0, n, batch_size):
        xb, rnb, yb = cube.get_batch_by_indices(train_idx[s : s + batch_size])
        H, W = xb.shape[-2], xb.shape[-1]
        cy, cx = H // 2, W // 2
        y0, y1 = max(0, cy - core_rad), min(H, cy + core_rad + 1)
        x0, x1 = max(0, cx - core_rad), min(W, cx + core_rad + 1)
        core = F.normalize(xb[:, :, y0:y1, x0:x1].mean(dim=(-2, -1)), dim=-1)
        a_core = compute_scene_log_albedo(rnb)[:, 0, y0:y1, x0:x1].mean(dim=(-2, -1))
        if sums is None:
            sums = torch.zeros((num_classes, core.shape[1]), device=cube.device, dtype=torch.float32)
        sums.index_add_(0, yb, core.float())
        alb_sums.index_add_(0, yb, a_core.float())
        counts.index_add_(0, yb, torch.ones_like(yb, dtype=torch.float32))
    mu_cls = F.normalize(sums / counts.clamp(min=1.0).unsqueeze(1), dim=-1)
    alb_cls = alb_sums / counts.clamp(min=1.0)
    alb_cls = alb_cls - alb_cls.mean()
    return mu_cls, alb_cls


def _collect_ema_pairs(ema_model: nn.Module, model: nn.Module):
    ema_params, src_params = [], []
    for (n_e, p_ema), (n_s, p_src) in zip(ema_model.named_parameters(), model.named_parameters()):
        assert n_e == n_s
        if n_s.startswith("sph_head."):
            continue
        if p_src.requires_grad and p_ema.dtype.is_floating_point:
            ema_params.append(p_ema)
            src_params.append(p_src)
    return ema_params, src_params


@torch.no_grad()
def update_ema_fused(ema_params, src_params, step: int, target_decay: float):
    decay = min(target_decay, (1.0 + step) / (10.0 + step))
    weight = 1.0 - decay
    if hasattr(torch, "_foreach_lerp_") and len(ema_params) > 0:
        torch._foreach_lerp_(ema_params, [p.detach() for p in src_params], weight)
    else:
        for p_ema, p_src in zip(ema_params, src_params):
            p_ema.lerp_(p_src.detach(), weight)


@torch.no_grad()
def recalibrate_bn_source_only(model: nn.Module, cube: HSIPatchCube, train_idx: torch.Tensor, batch_size: int = 64):
    bn_layers = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bn_layers:
        return
    orig_momenta = [m.momentum for m in bn_layers]
    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None

    was_training = model.training
    model.train()
    n = int(train_idx.shape[0])
    starts = list(range(0, n, batch_size))
    slices = []
    for i, s in enumerate(starts):
        e = min(s + batch_size, n)
        if i == len(starts) - 1 and (e - s) == 1 and len(slices) > 0:
            prev_s, _ = slices[-1]
            slices[-1] = (prev_s, e)
        else:
            slices.append((s, e))

    for s, e in slices:
        xb, rn_b, _ = cube.get_batch_by_indices(train_idx[s:e])
        model(xb, rn_b)

    for m, mom in zip(bn_layers, orig_momenta):
        m.momentum = mom
    model.train(was_training)


def eval_source_val(
    model: nn.Module,
    cube: HSIPatchCube,
    val_idx: torch.Tensor,
    val_y_cpu: torch.Tensor,
    batch_size: int = 512,
):
    model.eval()
    val_logits_list = []
    with torch.inference_mode():
        for start in range(0, int(val_idx.shape[0]), batch_size):
            xb, rn_b, _ = cube.get_batch_by_indices(val_idx[start : start + batch_size])
            val_logits_list.append(model(xb, rn_b)["logits"].cpu())
    val_logits = torch.cat(val_logits_list, dim=0)
    val_ce = float(F.cross_entropy(val_logits, val_y_cpu))
    val_oa = float((val_logits.argmax(dim=1) == val_y_cpu).float().mean())
    return val_logits, val_ce, val_oa


def extract_dynamic_gates(model: KGCDEModel) -> dict:
    ki = model.kg_interact
    d = {
        "tau": round(float(model.log_tau.exp().clamp(5.0, 30.0).item()), 4),
        "gate_ca": round(float(torch.tanh(model.center_affinity.gate_ca).item()), 4),
        "albedo_pen": round(float(F.softplus(model.center_affinity.beta_albedo).item()), 4),
        "w_proto": round(float((0.5 * torch.sigmoid(model.raw_gate_proto)).item()), 4),
        "gamma_1d": round(float(torch.tanh(model.gamma_1d).item()), 4),
        "tau_proto": round(float(model.log_tau_proto.exp().clamp(5.0, 30.0).item()), 4),
        "tau_a": round(float(ki.log_tau_a.exp().clamp(1.0, 20.0).item()), 4),
        "lambda_hw": round(float(F.softplus(ki.raw_lambda_hw).clamp(max=2.0).item()), 4),
        "mod_b0": round(float(ki.mod_b0.clamp(-3.0, 3.0).item()), 4),
        "mod_b1": round(float(F.softplus(ki.raw_mod_b1).clamp(max=4.0).item()), 4),
        "gate_mod": round(float(torch.tanh(ki.gate_mod).item()), 4),
    }
    if model.sph_head is not None:
        d["temp_3d"] = round(float(model.sph_head.temp_3d.item()), 4)
        d["temp_sph"] = round(float(model.sph_head.temp_sph.item()), 4)
        d["sph_moe_alpha"] = round(float(model.sph_head.moe_alpha), 4)
        d["tau_alb"] = round(float((6.0 * torch.sigmoid(model.sph_head.raw_tau_alb)).item()), 4)
    return d


def _to_float_dict(d: dict) -> dict:
    return {k: float(v.item()) if torch.is_tensor(v) else float(v) for k, v in d.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description="Train KG-CDE on Houston, Pavia, or HyRANK (80/20 source split).")
    p.add_argument("--dataset", choices=["houston", "pavia", "hyrank"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--source-image", type=Path, required=True)
    p.add_argument("--source-label", type=Path, required=True)
    p.add_argument("--kg-npz", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split-policy", choices=["per_seed", "fixed"], default="per_seed")
    p.add_argument("--fixed-split-seed", type=int, default=42)
    p.add_argument("--val-split-ratio", type=float, default=0.2)
    p.add_argument("--patch-size", type=int, default=13)
    p.add_argument("--pad-mode", choices=["symmetric", "constant"], default="symmetric")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--consist-weight", type=float, default=None)
    p.add_argument("--cfde-weight", type=float, default=None)
    p.add_argument("--cfde-adv-eps", type=float, default=None)
    p.add_argument("--chan-scale", type=float, default=None)
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--amp", choices=["none", "bf16"], default=None)
    p.add_argument("--no-patch-cache", action="store_true")

    det_grp = p.add_mutually_exclusive_group()
    det_grp.add_argument(
        "--fast",
        dest="strict_det",
        action="store_false",
        help="Fast GPU mode (default): cudnn.benchmark, TF32, and fused Adam when available.",
    )
    det_grp.add_argument(
        "--strict-det",
        dest="strict_det",
        action="store_true",
        help="Strict deterministic mode (deterministic kernels and pooling).",
    )
    p.set_defaults(strict_det=False)

    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    if args.out.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory already exists: {args.out} (pass --overwrite to replace)")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if not args.kg_npz.exists():
        raise FileNotFoundError(f"Compiled RS-DIKG npz not found: {args.kg_npz}")

    recipe = DATASET_RECIPES[args.dataset]
    expected_bands = int(DATASET_DEFAULTS[args.dataset]["n_bands"])
    backbone = recipe["backbone"]
    spec_head_mode = recipe["spec_head_mode"]
    sph_moe_alpha = float(recipe["sph_moe_alpha"])
    optimizer_name = recipe["optimizer"]
    epochs = int(args.epochs if args.epochs is not None else recipe["epochs"])
    batch_size = int(args.batch_size if args.batch_size is not None else recipe["batch_size"])
    lr = float(args.lr if args.lr is not None else recipe["lr"])
    min_lr = float(args.min_lr if args.min_lr is not None else recipe["min_lr"])
    weight_decay = float(args.weight_decay if args.weight_decay is not None else recipe["weight_decay"])
    consist_weight = float(args.consist_weight if args.consist_weight is not None else recipe["consist_weight"])
    cfde_weight = float(args.cfde_weight if args.cfde_weight is not None else recipe["cfde_weight"])
    cfde_adv_eps = float(args.cfde_adv_eps if args.cfde_adv_eps is not None else recipe["cfde_adv_eps"])
    proto_loss_weight = float(recipe["proto_loss_weight"])
    label_smoothing = float(recipe["label_smoothing"])
    cf_js_weight = float(recipe["cf_js_weight"])
    cf_inv_weight = float(recipe["cf_inv_weight"])
    chan_scale = float(args.chan_scale if args.chan_scale is not None else recipe["chan_scale"])
    ema_decay = float(args.ema_decay if args.ema_decay is not None else recipe["ema_decay"])
    amp_choice = args.amp if args.amp is not None else recipe["amp"]
    power_balance_rho = float(recipe["power_balance_rho"])
    kg_pos_weight = bool(recipe["kg_pos_weight"])
    force_r_local = bool(recipe["force_r_local"])
    enable_cf_evid = bool(recipe["enable_cf_evid"])
    eval_evid_scale = recipe["eval_evid_scale"]
    spatial_aug = bool(recipe["spatial_aug"])
    clean_anchor = bool(recipe["clean_anchor"])
    swap_p = float(recipe["swap_p"])
    exclude_water_norm = bool(recipe["exclude_water_norm"])
    equalize_toa = bool(recipe["equalize_toa"])
    skip_bn_recal = bool(recipe["skip_bn_recal"])

    strict_det = bool(args.strict_det)
    use_bf16 = (amp_choice == "bf16") and (args.device == "cuda") and (not strict_det) and torch.cuda.is_bf16_supported()

    torch.set_num_threads(2)
    device = torch.device(args.device)

    cube = HSIPatchCube(
        image_path=args.source_image,
        label_path=args.source_label,
        patch_size=args.patch_size,
        pad_mode=args.pad_mode,
        expected_bands=expected_bands,
        device=device,
        exclude_water_norm=exclude_water_norm,
        equalize_toa=equalize_toa,
    )
    split_seed = args.seed if args.split_policy == "per_seed" else args.fixed_split_seed
    sp = cube.make_stratified_8020_split(split_seed=split_seed, test_size=args.val_split_ratio)

    train_idx = sp["train_idx"]
    val_idx = sp["val_idx"]
    val_y_cpu = sp["val_y_cpu"]
    n_train = int(train_idx.shape[0])
    n_bands = cube.n_bands
    patch_size = cube.patch_size

    train_cache = None
    if (not args.no_patch_cache) and (not args.smoke):
        train_cache = cube.maybe_cache_subset(train_idx)

    set_deterministic(args.seed, strict=strict_det)
    model = KGCDEModel(
        kg_npz_path=str(args.kg_npz),
        backbone=backbone,
        n_bands=n_bands,
        patch_size=patch_size,
        embed_dim=512,
        token_dim=96,
        deterministic_pool=strict_det,
        proto_loss_weight=proto_loss_weight,
        label_smoothing=label_smoothing,
        use_bf16_backbone=use_bf16,
        spec_head_mode=spec_head_mode,
        sph_moe_alpha=sph_moe_alpha,
        use_scene_albedo=True,
        eval_evid_scale=eval_evid_scale,
        force_r_local=force_r_local,
        enable_cf_evid=enable_cf_evid,
        cf_js_weight=cf_js_weight,
        cf_inv_weight=cf_inv_weight,
        chan_scale=chan_scale,
    ).to(device)

    if kg_pos_weight:
        y_tr_t = torch.from_numpy(cube.y_np[train_idx.cpu().numpy()]).long()
        pos_cnt = model.M_evid.detach().cpu()[y_tr_t].sum(dim=0).clamp(min=1.0)
        neg_cnt = (float(len(y_tr_t)) - pos_cnt).clamp(min=1.0)
        pw = torch.sqrt(neg_cnt / pos_cnt).clamp(min=1.0, max=5.0)
        model.set_bce_pos_weight(pw.to(device))

    if model.sph_head is not None:
        mu_c, alb_c = compute_source_core_means(
            cube,
            train_idx,
            num_classes=model.num_classes,
            core_rad=model.sph_head.core_rad,
        )
        model.sph_head.init_from_class_means(mu_c, alb_c)

    init_sha = digest_state(model)
    n_params = count_trainable_params(model)
    m_evid_sha = array_sha256(model.M_evid.detach().cpu().numpy())
    a_pos_sha = array_sha256(model.A_pos.detach().cpu().numpy())
    a_conf_sha = array_sha256(model.A_conf.detach().cpu().numpy())
    c_conf_sha = array_sha256(model.C_conf.detach().cpu().numpy())
    r_mod_sha = array_sha256(model.r_mod.detach().cpu().numpy())

    ema_model = copy.deepcopy(model)
    for p_ema in ema_model.parameters():
        p_ema.requires_grad_(False)
    ema_params, src_params = _collect_ema_pairs(ema_model, model)
    ema_bn_bufs, src_bn_bufs = [], []
    for (n_e, b_e), (n_s, b_s) in zip(ema_model.named_buffers(), model.named_buffers()):
        assert n_e == n_s
        if (not n_e.startswith("sph_head.")) and (n_e.endswith("running_mean") or n_e.endswith("running_var")):
            ema_bn_bufs.append(b_e)
            src_bn_bufs.append(b_s)

    set_deterministic(args.seed + 1000, strict=strict_det)
    if spatial_aug:
        if args.dataset == "hyrank":
            aug = SpatialContextAug(
                n_bands=n_bands,
                swap_p=swap_p,
                cores=(1, 3, 5),
                spectral_amp=0.18,
                band_jitter=0.015,
                additive_noise=0.003,
                rn_gain_range=(0.75, 1.35),
                rn_gamma_range=(0.85, 1.18),
            )
            aug_name = f"HybridSpatialSpectralAug(swap_p={swap_p},cores=(1,3,5),spec_amp=0.18,clean_anchor={clean_anchor})"
        else:
            aug = SpatialContextAug(
                n_bands=n_bands,
                swap_p=swap_p,
                cores=(1, 3, 5),
                rn_gain_range=(0.65, 1.55),
                rn_gamma_range=(0.80, 1.25),
            )
            aug_name = f"SpatialContextAug(swap_p={swap_p},cores=(1,3,5),rn_gain=0.65-1.55,rn_gam=0.80-1.25)"
    else:
        aug = SRFSpectralDomainAug(n_bands=n_bands, patch_size=patch_size, preserve_albedo=False)
        aug_name = "SRFSpectralDomainAug(albedo=False,sync_raw_norm=True)"

    g = torch.Generator()
    g.manual_seed(args.seed + 1000)

    max_epochs = 2 if args.smoke else epochs
    trainable_params = [
        param for name, param in model.named_parameters() if param.requires_grad and not name.startswith("sph_head.")
    ]
    opt_cls = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    use_fused_adam = (device.type == "cuda") and (not strict_det)
    try:
        opt = opt_cls(trainable_params, lr=lr, weight_decay=weight_decay, fused=use_fused_adam)
    except Exception:
        use_fused_adam = False
        opt = opt_cls(trainable_params, lr=lr, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=min_lr)
    opt_sph, sched_sph, g_sph = None, None, None
    if model.sph_head is not None:
        opt_sph = torch.optim.Adam(list(model.sph_head.parameters()), lr=1e-2, weight_decay=1e-2)
        sched_sph = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sph, T_max=max_epochs, eta_min=1e-4)
        g_sph = torch.Generator(device=device)
        g_sph.manual_seed(args.seed + 7777)

    sample_w_cpu = None
    if power_balance_rho < 1.0:
        y_tr_np = cube.y_np[train_idx.cpu().numpy()]
        cnt_np = np.bincount(y_tr_np, minlength=model.num_classes).astype(np.float64)
        cls_p = np.maximum(cnt_np, 1.0) ** power_balance_rho
        cls_p = cls_p / cls_p.sum()
        sw_np = (cls_p / np.maximum(cnt_np, 1.0))[y_tr_np]
        sample_w_cpu = torch.tensor(sw_np / sw_np.sum(), dtype=torch.float64)

    v_idx_eff = val_idx[:16] if args.smoke else val_idx
    vy_cpu_eff = val_y_cpu[:16] if args.smoke else val_y_cpu

    ema_step = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss_sum = torch.zeros((), device=device)
        n_seen = 0
        last_info = {}
        cur_lr = float(opt.param_groups[0]["lr"])

        if args.smoke:
            cur_adv_eps = cfde_adv_eps
            cur_cf_w = cfde_weight
        elif max_epochs >= 20:
            ramp = min(1.0, max(0.0, (epoch - 3.0) / 10.0))
            cur_adv_eps = cfde_adv_eps * ramp
            cur_cf_w = cfde_weight * min(1.0, epoch / 5.0)
        else:
            ramp = min(1.0, max(0.0, (epoch - 1.0) / max(1.0, float(max_epochs - 3))))
            cur_adv_eps = cfde_adv_eps * ramp
            cur_cf_w = cfde_weight * min(1.0, epoch / 3.0)

        if sample_w_cpu is not None:
            perm = torch.multinomial(sample_w_cpu, num_samples=n_train, replacement=True, generator=g).to(
                device, non_blocking=True
            )
        else:
            perm = torch.randperm(n_train, generator=g).to(device, non_blocking=True)

        for step, start in enumerate(range(0, n_train, batch_size)):
            local_b = perm[start : start + batch_size]
            bs = int(local_b.shape[0])
            if bs == 1:
                continue
            if train_cache is not None:
                xb, rn_b, yb = train_cache.get_batch_by_local_indices(local_b)
            else:
                xb, rn_b, yb = cube.get_batch_by_indices(train_idx[local_b])

            opt.zero_grad(set_to_none=True)
            if opt_sph is not None:
                opt_sph.zero_grad(set_to_none=True)

            if spatial_aug and (not clean_anchor):
                xb_aug1, rn_aug1 = aug(xb, rn_b)
                xb_aug2, rn_aug2 = aug(xb, rn_b)
                out_clean = model(xb_aug1, rn_aug1, return_mid=True)
                loss_clean, info = model.compute_supervised_loss(out_clean, yb, return_info=True)
                out_aug2 = model(xb_aug2, rn_aug2)
                loss_aug2, _ = model.compute_supervised_loss(out_aug2, yb, return_info=False)
                loss_cons = model.compute_consistency_loss(out_clean, out_aug2, include_evid_mse=True)
                loss = 0.5 * (loss_clean + loss_aug2) + consist_weight * loss_cons
                info["consist"] = loss_cons.detach()
                if cur_cf_w > 0:
                    loss_cf, cf_info = model.compute_cfde_loss(xb_aug1, rn_aug1, out_clean, yb, adv_eps=cur_adv_eps)
                    loss = loss + cur_cf_w * loss_cf
                    info.update(cf_info)
            else:
                clean_kg_only = bool(spatial_aug and clean_anchor)
                out_clean = model(xb, rn_b, return_mid=True)
                loss_clean, info = model.compute_supervised_loss(
                    out_clean, yb, return_info=True, kg_bce_weight=(2.0 if clean_kg_only else 1.0)
                )
                xb_aug1, rn_aug1 = aug(xb, rn_b)
                xb_aug2, rn_aug2 = aug(xb, rn_b)
                out_aug1 = model(xb_aug1, rn_aug1)
                out_aug2 = model(xb_aug2, rn_aug2)
                loss_aug1, _ = model.compute_supervised_loss(
                    out_aug1, yb, return_info=False, kg_bce_weight=(0.0 if clean_kg_only else 1.0)
                )
                loss_cons = model.compute_consistency_loss(
                    out_aug1, out_aug2, include_evid_mse=(not clean_kg_only)
                )
                loss = 0.5 * (loss_clean + loss_aug1) + consist_weight * loss_cons
                info["consist"] = loss_cons.detach()
                if cur_cf_w > 0:
                    loss_cf, cf_info = model.compute_cfde_loss(xb, rn_b, out_clean, yb, adv_eps=cur_adv_eps)
                    loss = loss + cur_cf_w * loss_cf
                    info.update(cf_info)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            opt.step()

            if opt_sph is not None:
                with torch.no_grad():
                    xb_s = xb + torch.randn(xb.shape, device=device, dtype=xb.dtype, generator=g_sph) * 0.003
                    vn_s = torch.linalg.vector_norm(xb, dim=1, keepdim=True) > 1e-6
                    xb_s = torch.where(
                        vn_s,
                        xb_s / torch.linalg.vector_norm(xb_s, dim=1, keepdim=True).clamp(min=1e-8),
                        torch.zeros_like(xb_s),
                    )
                    lg_s = torch.empty((bs, 1, 1, 1), device=device, dtype=rn_b.dtype).uniform_(
                        math.log(0.75), math.log(1.33), generator=g_sph
                    )
                    rn_s = torch.where(rn_b > 0.0, rn_b * lg_s.exp(), torch.zeros_like(rn_b))
                loss_sph = F.cross_entropy(model.sph_head(xb_s, raw_norm=rn_s), yb, label_smoothing=label_smoothing)
                loss_sph.backward()
                opt_sph.step()
                info["sph_ce"] = loss_sph.detach()

            ema_step += 1
            update_ema_fused(ema_params, src_params, ema_step, ema_decay)
            if skip_bn_recal and ema_bn_bufs:
                update_ema_fused(ema_bn_bufs, src_bn_bufs, ema_step, ema_decay)
            if model.sph_head is not None:
                with torch.no_grad():
                    d_sph = min(ema_decay, (1.0 + ema_step) / (10.0 + ema_step))
                    w_lerp = 1.0 - d_sph
                    ema_model.sph_head.W.data.lerp_(F.normalize(model.sph_head.W.detach(), dim=-1), w_lerp)
                    ema_model.sph_head.w_alb.data.lerp_(model.sph_head.w_alb.detach(), w_lerp)
                    ema_model.sph_head.raw_tau_alb.data.lerp_(model.sph_head.raw_tau_alb.detach(), w_lerp)

            total_loss_sum = total_loss_sum + loss.detach() * bs
            n_seen += bs
            last_info = info

            if args.smoke and step >= 1:
                break

        scheduler.step()
        if sched_sph is not None:
            sched_sph.step()
        if epoch == max_epochs or (epoch % 5 == 0):
            _, raw_val_ce, raw_val_oa = eval_source_val(model, cube, v_idx_eff, vy_cpu_eff, batch_size=max(512, batch_size))
        else:
            raw_val_ce, raw_val_oa = -1.0, -1.0
        history.append({
            "epoch": epoch,
            "lr": cur_lr,
            "train_loss": float(total_loss_sum.item()) / max(n_seen, 1),
            "raw_val_ce": raw_val_ce,
            "raw_val_oa": raw_val_oa,
            "details": _to_float_dict(last_info),
        })

    if skip_bn_recal:
        for (n_e, b_e), (n_s, b_s) in zip(ema_model.named_buffers(), model.named_buffers()):
            if (not n_e.startswith("sph_head.")) and (not b_e.is_floating_point()):
                b_e.data.copy_(b_s.data)
    else:
        bn_idx = train_idx[:16] if args.smoke else train_idx
        recalibrate_bn_source_only(ema_model, cube, bn_idx, batch_size=max(64, batch_size))

    if ema_model.sph_head is not None:
        ema_model.eval()
        v3d_list, vsph_list = [], []
        with torch.inference_mode():
            for st in range(0, int(v_idx_eff.shape[0]), max(512, batch_size)):
                xb_v, rnb_v, _ = cube.get_batch_by_indices(v_idx_eff[st : st + max(512, batch_size)])
                ov = ema_model(xb_v, rnb_v)
                v3d_list.append(ov["logits_3d"].float())
                vsph_list.append(ov["logits_sph"].float())
        t3d = calibrate_temp_source_only(torch.cat(v3d_list, 0), vy_cpu_eff, t_min=0.80)
        tsph = calibrate_temp_source_only(torch.cat(vsph_list, 0), vy_cpu_eff, t_min=0.05)
        ema_model.sph_head.set_calibration(t3d, tsph)

    final_val_logits_t, final_val_ce, final_val_oa = eval_source_val(
        ema_model, cube, v_idx_eff, vy_cpu_eff, batch_size=max(512, batch_size)
    )
    final_val_logits = final_val_logits_t.numpy()

    final_state = copy.deepcopy({k: v.cpu() for k, v in ema_model.state_dict().items()})
    final_sha = digest_state(ema_model)
    dyn_gates = extract_dynamic_gates(ema_model)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "source_validation.npz", logits=final_val_logits, truth=vy_cpu_eff.numpy())

    meta = {
        "version": "1.0",
        "dataset": args.dataset,
        "backbone": backbone,
        "norm_mode": "pixel_l2",
        "exclude_water_norm": exclude_water_norm,
        "equalize_toa": equalize_toa,
        "use_scene_albedo": True,
        "spec_head_mode": spec_head_mode,
        "sph_moe_alpha": sph_moe_alpha,
        "kg_pos_weight": kg_pos_weight,
        "eval_evid_scale": eval_evid_scale,
        "force_r_local": force_r_local,
        "enable_cf_evid": enable_cf_evid,
        "cf_js_weight": cf_js_weight,
        "cf_inv_weight": cf_inv_weight,
        "chan_scale": chan_scale,
        "consist_weight": consist_weight,
        "cfde_weight": cfde_weight,
        "cfde_adv_eps": cfde_adv_eps,
        "proto_loss_weight": proto_loss_weight,
        "label_smoothing": label_smoothing,
        "spatial_aug": spatial_aug,
        "clean_anchor": clean_anchor,
        "swap_p": swap_p,
        "power_balance_rho": power_balance_rho,
        "optimizer": optimizer_name,
        "skip_bn_recal": skip_bn_recal,
        "strict_det": strict_det,
        "amp": "bf16" if use_bf16 else "none",
        "fused_adam": use_fused_adam,
        "patch_cached": train_cache is not None,
        "seed": args.seed,
        "split_protocol": (
            f"stratified_80_20_{args.split_policy}"
            if abs(args.val_split_ratio - 0.2) < 1e-6
            else f"stratified_{int(round((1.0 - args.val_split_ratio) * 100))}_{int(round(args.val_split_ratio * 100))}_{args.split_policy}"
        ),
        "split_seed": split_seed,
        "split_sha256": sp["split_sha256"],
        "n_train": n_train,
        "n_val": int(val_idx.shape[0]),
        "train_counts": sp["train_counts"],
        "val_counts": sp["val_counts"],
        "pad_mode": args.pad_mode,
        "batch_size": batch_size,
        "smoke": args.smoke,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "n_bands": n_bands,
        "patch_size": patch_size,
        "trainable_params": n_params,
        "epochs": max_epochs,
        "lr": lr,
        "min_lr": min_lr,
        "weight_decay": weight_decay,
        "ema_decay": ema_decay,
        "ema_steps": ema_step,
        "augmentation": aug_name,
        "selection_protocol": "final_ema_bn_synced" if skip_bn_recal else "final_ema_bn_recalibrated",
        "m_evid_sha256": m_evid_sha,
        "a_pos_sha256": a_pos_sha,
        "a_conf_sha256": a_conf_sha,
        "c_conf_sha256": c_conf_sha,
        "r_mod_sha256": r_mod_sha,
        "dynamic_gates": dyn_gates,
        "init_state_sha256": init_sha,
        "final_state_sha256": final_sha,
        "final_ema_val_ce": final_val_ce,
        "final_ema_val_oa": final_val_oa,
        "history": history,
    }
    tmp_pt = args.out / f"model.pt.tmp.{os.getpid()}"
    with open(tmp_pt, "wb") as f_pt:
        torch.save({"state_dict": final_state, "metadata": meta}, f_pt)
        f_pt.flush()
        try:
            os.fsync(f_pt.fileno())
        except OSError:
            pass
    os.replace(tmp_pt, args.out / "model.pt")
    (args.out / "result.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "dataset": args.dataset,
        "bb": backbone,
        "fast": not strict_det,
        "amp": "bf16" if use_bf16 else "none",
        "seed": args.seed,
        "params": n_params,
        "ema_val_oa": round(final_val_oa, 4),
        "gates": dyn_gates,
    }), flush=True)


if __name__ == "__main__":
    main()
