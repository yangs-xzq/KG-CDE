"""KG-CDE core model: RS-DIKG ontology grounding, modality-routed BiKG, and KG-CFDE."""
from contextlib import contextmanager
from typing import Dict, Optional, Tuple
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from visual import build_visual_backbone


@contextmanager
def _freeze_bn_running_stats(module: nn.Module):
    """Pause running_mean / running_var updates on BatchNorm layers during auxiliary passes."""
    bn_mods = [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    orig_flags = [m.track_running_stats for m in bn_mods]
    for m in bn_mods:
        m.track_running_stats = False
    try:
        yield
    finally:
        for m, flg in zip(bn_mods, orig_flags):
            m.track_running_stats = flg


def compute_relative_log_albedo(
    raw_norm: torch.Tensor,
    valid_x: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Patch-scale-invariant relative log-albedo L_rel = tanh(log(max(norm, 1e-3*norm_c) / norm_c))."""
    H = raw_norm.shape[-2]
    c = H // 2
    norm_c = raw_norm[:, :, c : c + 1, c : c + 1]
    valid_c = norm_c > 0.0
    valid_pix = (raw_norm > 0.0) & valid_c
    if valid_x is not None:
        valid_pix = valid_pix & valid_x

    eps = 1e-3 * norm_c
    safe_norm_c = torch.where(valid_c, norm_c, torch.ones_like(norm_c))
    safe_num = torch.where(valid_pix, torch.maximum(raw_norm, eps), safe_norm_c)
    return torch.where(valid_pix, torch.tanh(torch.log(safe_num / safe_norm_c)), torch.zeros_like(raw_norm))


def compute_scene_log_albedo(
    raw_norm: torch.Tensor,
    valid_x: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Scene-relative log-albedo A_scene = tanh(0.75 * log(clip(raw_norm, 1e-3, 1e3)))."""
    valid = raw_norm > 0.0
    if valid_x is not None:
        valid = valid & valid_x
    safe_rn = torch.where(valid, raw_norm.clamp(min=1e-3, max=1e3), torch.ones_like(raw_norm))
    return torch.where(valid, torch.tanh(0.75 * torch.log(safe_rn)), torch.zeros_like(raw_norm))


def compute_scale_invariant_field_and_cache(
    x: torch.Tensor,
    raw_norm: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute 3-channel patch-scale-invariant field [s0, het, L_rel] and affinity cache."""
    _, _, H, _ = x.shape
    c = H // 2
    norms_x = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    valid_x = norms_x > 1e-6
    x_unit = torch.where(valid_x, x / norms_x.clamp(min=1e-8), torch.zeros_like(x))

    x0 = x_unit[:, :, c : c + 1, c : c + 1]
    s0 = torch.where(valid_x, (x_unit * x0).sum(dim=1, keepdim=True), torch.zeros_like(norms_x))

    x_pad = F.pad(x_unit, (1, 1, 1, 1), mode="replicate")
    v_pad = F.pad(valid_x.float(), (1, 1, 1, 1), mode="replicate")
    d_up = (1.0 - (x_unit * x_pad[:, :, :-2, 1:-1]).sum(dim=1, keepdim=True)) * v_pad[:, :, :-2, 1:-1]
    d_dn = (1.0 - (x_unit * x_pad[:, :, 2:, 1:-1]).sum(dim=1, keepdim=True)) * v_pad[:, :, 2:, 1:-1]
    d_lf = (1.0 - (x_unit * x_pad[:, :, 1:-1, :-2]).sum(dim=1, keepdim=True)) * v_pad[:, :, 1:-1, :-2]
    d_rt = (1.0 - (x_unit * x_pad[:, :, 1:-1, 2:]).sum(dim=1, keepdim=True)) * v_pad[:, :, 1:-1, 2:]
    v_cnt = (
        v_pad[:, :, :-2, 1:-1]
        + v_pad[:, :, 2:, 1:-1]
        + v_pad[:, :, 1:-1, :-2]
        + v_pad[:, :, 1:-1, 2:]
    ).clamp(min=1.0)
    het = torch.where(valid_x, (d_up + d_dn + d_lf + d_rt) / v_cnt, torch.zeros_like(norms_x))

    rn = raw_norm if raw_norm is not None else norms_x
    l_rel = compute_relative_log_albedo(rn, valid_x=valid_x)
    field = torch.cat([s0, het, l_rel], dim=1)
    return field, (s0, l_rel, valid_x)


class SphericalSpectralHead(nn.Module):
    """Albedo-aware unit-sphere linear spectral head fused at inference after source-only calibration."""

    def __init__(
        self,
        n_bands: int,
        num_classes: int,
        tau: float = 25.0,
        moe_alpha: float = 0.45,
        core_size: int = 3,
    ):
        super().__init__()
        self.n_bands = int(n_bands)
        self.num_classes = int(num_classes)
        self.tau = float(tau)
        self.moe_alpha = float(moe_alpha)
        self.core_rad = int(core_size) // 2
        self.W = nn.Parameter(F.normalize(torch.randn(num_classes, n_bands), dim=-1))
        self.w_alb = nn.Parameter(torch.randn(num_classes) * 0.1)
        self.raw_tau_alb = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("temp_3d", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("temp_sph", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("calibrated", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def init_from_class_means(
        self,
        mu_cls: torch.Tensor,
        alb_cls: Optional[torch.Tensor] = None,
    ):
        self.W.data.copy_(F.normalize(mu_cls.to(device=self.W.device, dtype=self.W.dtype), dim=-1))
        if alb_cls is not None:
            self.w_alb.data.copy_(alb_cls.to(device=self.w_alb.device, dtype=self.w_alb.dtype))

    @torch.no_grad()
    def set_calibration(self, temp_3d: float, temp_sph: float):
        self.temp_3d.fill_(float(temp_3d))
        self.temp_sph.fill_(float(temp_sph))
        self.calibrated.fill_(True)

    def extract_core_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2], x.shape[-1]
        cy, cx = H // 2, W // 2
        r = self.core_rad
        core = x[:, :, max(0, cy - r) : min(H, cy + r + 1), max(0, cx - r) : min(W, cx + r + 1)]
        return F.normalize(core.mean(dim=(-2, -1)), dim=-1)

    def extract_core_albedo(self, raw_norm: torch.Tensor) -> torch.Tensor:
        a_sc = compute_scene_log_albedo(raw_norm)
        H, W = a_sc.shape[-2], a_sc.shape[-1]
        cy, cx = H // 2, W // 2
        r = self.core_rad
        core_a = a_sc[:, 0, max(0, cy - r) : min(H, cy + r + 1), max(0, cx - r) : min(W, cx + r + 1)]
        return core_a.mean(dim=(-2, -1))

    def forward(self, x: torch.Tensor, raw_norm: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_core = self.extract_core_spectrum(x)
        w_hat = F.normalize(self.W, dim=-1)
        logits = self.tau * (x_core @ w_hat.t())
        if raw_norm is not None:
            a_core = self.extract_core_albedo(raw_norm).unsqueeze(-1)
            tau_alb = 6.0 * torch.sigmoid(self.raw_tau_alb)
            logits = logits + tau_alb * (a_core * torch.tanh(self.w_alb).unsqueeze(0))
        return logits

    def fuse_eval_logits(self, logits_3d: torch.Tensor, logits_sph: torch.Tensor) -> torch.Tensor:
        p_3d = F.softmax(logits_3d.float() / self.temp_3d.clamp(min=0.80), dim=-1)
        p_sph = F.softmax(logits_sph.float() / self.temp_sph.clamp(min=1e-3), dim=-1)
        a = self.moe_alpha
        return torch.log(((1.0 - a) * p_3d + a * p_sph).clamp(min=1e-12))


class RelationalFieldEncoder(nn.Module):
    """3-channel patch-scale-invariant encoder over [s0, het, L_rel]."""

    def __init__(self, out_channels: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        x: torch.Tensor,
        raw_norm: Optional[torch.Tensor] = None,
        precomputed_field: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if precomputed_field is not None:
            field = precomputed_field
        else:
            field, _ = compute_scale_invariant_field_and_cache(x, raw_norm=raw_norm)
        return self.net(field)


class CompactPureSpectralEncoder(nn.Module):
    """Pure-1D spectral encoder without spatial neighborhood mixing."""

    def __init__(self, token_dim: int = 96, n_subbands: int = 4):
        super().__init__()
        self.n_subbands = n_subbands
        self.spec_net = nn.Sequential(
            nn.Conv3d(1, 12, kernel_size=(5, 1, 1), stride=(2, 1, 1), padding=(2, 0, 0), bias=False),
            nn.BatchNorm3d(12),
            nn.ReLU(inplace=True),
            nn.Conv3d(12, 24, kernel_size=(3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False),
            nn.BatchNorm3d(24),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Linear(24 * n_subbands, token_dim, bias=False),
            nn.LayerNorm(token_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        target_hw: Tuple[int, int],
        raw_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.spec_net(x.unsqueeze(1))
        chunks = torch.tensor_split(h, self.n_subbands, dim=2)
        feat_2d = torch.cat([ch.mean(dim=2) for ch in chunks], dim=1)
        fp = F.avg_pool2d(feat_2d, kernel_size=2, stride=2, padding=1, count_include_pad=False)
        fp = F.avg_pool2d(fp, kernel_size=2, stride=2, padding=1, count_include_pad=False)
        H2, W2 = target_hw
        if fp.shape[-2:] != (H2, W2):
            fp = F.interpolate(fp, size=(H2, W2), mode="bilinear", align_corners=False)
        N = x.shape[0]
        return self.proj(fp.permute(0, 2, 3, 1).contiguous().view(N, H2 * W2, -1))


class LinearPhysicalSpectralTokenEncoder(nn.Module):
    """Spectrally smoothed full-band linear spectral and scene-albedo token encoder."""

    def __init__(
        self,
        n_bands: int,
        token_dim: int = 96,
        smooth_k: int = 5,
        use_scene_albedo: bool = True,
    ):
        super().__init__()
        self.n_bands = int(n_bands)
        self.smooth_k = int(smooth_k)
        self.use_scene_albedo = bool(use_scene_albedo)
        in_dim = self.n_bands + (1 if self.use_scene_albedo else 0)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, token_dim, bias=False),
            nn.LayerNorm(token_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        target_hw: Tuple[int, int],
        raw_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        xp = F.avg_pool2d(x, kernel_size=2, stride=2, padding=1, count_include_pad=False)
        xp = F.avg_pool2d(xp, kernel_size=2, stride=2, padding=1, count_include_pad=False)
        H2, W2 = target_hw
        if xp.shape[-2:] != (H2, W2):
            xp = F.interpolate(xp, size=(H2, W2), mode="bilinear", align_corners=False)
        N, B, _, _ = xp.shape
        if self.smooth_k > 1:
            pad_b = self.smooth_k // 2
            xs = xp.permute(0, 2, 3, 1).contiguous().view(N * H2 * W2, 1, B)
            xs = F.avg_pool1d(xs, kernel_size=self.smooth_k, stride=1, padding=pad_b, count_include_pad=False)
            x_cell = F.normalize(xs.view(N, H2 * W2, B), dim=-1)
        else:
            x_cell = F.normalize(xp.permute(0, 2, 3, 1).contiguous().view(N, H2 * W2, B), dim=-1)
        parts = [x_cell]
        if self.use_scene_albedo:
            if raw_norm is not None:
                a_sc = compute_scene_log_albedo(raw_norm)
                ap = F.avg_pool2d(a_sc, kernel_size=2, stride=2, padding=1, count_include_pad=False)
                ap = F.avg_pool2d(ap, kernel_size=2, stride=2, padding=1, count_include_pad=False)
                if ap.shape[-2:] != (H2, W2):
                    ap = F.interpolate(ap, size=(H2, W2), mode="bilinear", align_corners=False)
                a_cell = ap.permute(0, 2, 3, 1).contiguous().view(N, H2 * W2, 1)
            else:
                a_cell = torch.zeros((N, H2 * W2, 1), device=x.device, dtype=x.dtype)
            parts.append(a_cell)
        return self.proj(torch.cat(parts, dim=-1))


class CenterAffinityDecoupledPool(nn.Module):
    """Center-affinity foreground/background decoupled pooling with learnable albedo penalty."""

    def __init__(self, tok_in_dim: int, embed_dim: int = 512):
        super().__init__()
        self.log_tau_fg = nn.Parameter(torch.tensor(math.log(6.0)))
        self.log_tau_bg = nn.Parameter(torch.tensor(math.log(6.0)))
        self.beta_albedo = nn.Parameter(torch.tensor(math.log(math.exp(0.13) - 1.0)))
        self.proj = nn.Sequential(
            nn.Linear(2 * tok_in_dim, embed_dim, bias=False),
            nn.LayerNorm(embed_dim),
        )
        self.gate_ca = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        x: torch.Tensor,
        h_mid: torch.Tensor,
        z_vis: torch.Tensor,
        raw_norm: Optional[torch.Tensor] = None,
        aff_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        N = x.shape[0]
        if aff_cache is not None:
            s0, l_rel, valid_bool = aff_cache
            valid = valid_bool.float()
        else:
            _, _, H, _ = x.shape
            c = H // 2
            norms_x = torch.linalg.vector_norm(x, dim=1, keepdim=True)
            valid_bool = norms_x > 1e-6
            valid = valid_bool.float()
            x_unit = torch.where(valid_bool, x / norms_x.clamp(min=1e-8), torch.zeros_like(x))
            x0 = x_unit[:, :, c : c + 1, c : c + 1]
            s0 = (x_unit * x0).sum(dim=1, keepdim=True)
            rn = raw_norm if raw_norm is not None else norms_x
            l_rel = compute_relative_log_albedo(rn, valid_x=valid_bool)

        albedo_pen = F.softplus(self.beta_albedo)
        s_aff = (s0 - albedo_pen * l_rel.abs()) * valid

        s_p = F.avg_pool2d(s_aff, kernel_size=2, stride=2, padding=1, count_include_pad=False)
        v_p = F.avg_pool2d(valid, kernel_size=2, stride=2, padding=1, count_include_pad=False)
        s_p = F.avg_pool2d(s_p, kernel_size=2, stride=2, padding=1, count_include_pad=False)
        v_p = F.avg_pool2d(v_p, kernel_size=2, stride=2, padding=1, count_include_pad=False)

        H2, W2 = h_mid.shape[-2], h_mid.shape[-1]
        if s_p.shape[-2:] != (H2, W2):
            s_p = F.interpolate(s_p, size=(H2, W2), mode="bilinear", align_corners=False)
            v_p = F.interpolate(v_p, size=(H2, W2), mode="bilinear", align_corners=False)

        cell_valid = v_p > 1e-4
        s_grid = (s_p / v_p.clamp(min=1e-4)).clamp(-3.0, 1.0)
        s_flat = s_grid.view(N, H2 * W2)
        v_flat = cell_valid.view(N, H2 * W2)

        N_, C2, D2, _, _ = h_mid.shape
        tok = h_mid.permute(0, 3, 4, 1, 2).contiguous().view(N_, H2 * W2, C2 * D2)

        tau_fg = self.log_tau_fg.exp().clamp(min=1.0, max=20.0)
        tau_bg = self.log_tau_bg.exp().clamp(min=1.0, max=20.0)

        logits_fg = torch.where(v_flat, tau_fg * s_flat, torch.full_like(s_flat, -1e4))
        logits_bg = torch.where(v_flat, -tau_bg * s_flat, torch.full_like(s_flat, -1e4))
        w_fg = F.softmax(logits_fg, dim=-1).unsqueeze(-1)
        w_bg = F.softmax(logits_bg, dim=-1).unsqueeze(-1)

        f_fg = (w_fg * tok).sum(dim=1)
        f_bg = (w_bg * tok).sum(dim=1)
        f_diff = f_fg - f_bg

        z_ca = F.normalize(self.proj(torch.cat([f_fg, f_diff], dim=-1)), dim=-1)
        return F.normalize(z_vis + torch.tanh(self.gate_ca) * z_ca, dim=-1)


class BottleneckedNodeProjector(nn.Module):
    """Low-rank semantic bottleneck (512 -> 16 -> token_dim) over enriched ontology embeddings."""

    def __init__(self, kg_in_dim: int = 512, token_dim: int = 96, bottleneck_dim: int = 16):
        super().__init__()
        self.proj_in = nn.Sequential(
            nn.Linear(kg_in_dim, bottleneck_dim, bias=False),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, token_dim, bias=False),
            nn.LayerNorm(token_dim),
        )

    def forward(self, kg_nodes_ont: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.proj_in(kg_nodes_ont), kg_nodes_ont


class ModalityRoutedBiKG(nn.Module):
    """Dual-stream visual-knowledge cross-attention with learned modality routing and reverse modulation."""

    def __init__(
        self,
        n_evid: int,
        app_tok_in_dim: int,
        kg_in_dim: int = 512,
        token_dim: int = 96,
        num_heads: int = 4,
    ):
        super().__init__()
        assert token_dim % num_heads == 0
        self.n_evid = n_evid
        self.token_dim = token_dim
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads
        self.last_r_spec: Optional[torch.Tensor] = None

        self.rgcn = BottleneckedNodeProjector(kg_in_dim=kg_in_dim, token_dim=token_dim, bottleneck_dim=16)

        self.q_proj = nn.Linear(token_dim, token_dim, bias=False)
        self.k_spec = nn.Linear(token_dim, token_dim, bias=False)
        self.v_spec = nn.Linear(token_dim, token_dim, bias=False)
        self.k_spat = nn.Linear(token_dim, token_dim, bias=False)
        self.v_spat = nn.Linear(token_dim, token_dim, bias=False)
        self.mod_b0 = nn.Parameter(torch.tensor(0.0))
        self.raw_mod_b1 = nn.Parameter(torch.tensor(math.log(math.exp(1.0) - 1.0)))
        self.o_proj = nn.Linear(token_dim, token_dim, bias=False)
        self.norm_h = nn.LayerNorm(token_dim)

        self.log_tau_a = nn.Parameter(torch.tensor(math.log(6.0)))
        self.node_bias = nn.Parameter(torch.zeros(self.n_evid))
        self.raw_lambda_hw = nn.Parameter(torch.tensor(-1.5))

        self.film_gen = nn.Linear(token_dim, app_tok_in_dim, bias=True)
        self.gate_mod = nn.Parameter(torch.tensor(0.05))

    def _cross_attn(
        self,
        Qh: torch.Tensor,
        vis_tok: torch.Tensor,
        k_proj: nn.Linear,
        v_proj: nn.Linear,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N, L, d = vis_tok.shape
        Kh = k_proj(vis_tok).view(N, L, self.num_heads, self.head_dim).transpose(1, 2)
        Vh = v_proj(vis_tok).view(N, L, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(Qh, Kh.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, Vh).transpose(1, 2).contiguous().view(N, -1, d)
        return out, attn.mean(dim=1)

    def query_knowledge(
        self,
        app_spec_tok: torch.Tensor,
        rel_tok: torch.Tensor,
        kg_nodes_ont: torch.Tensor,
        log_p_hw: torch.Tensor,
        w_disc: torch.Tensor,
        t_mod: torch.Tensor,
    ):
        N, _, d = app_spec_tok.shape
        K = kg_nodes_ont.shape[0]

        u_tok, u_sem = self.rgcn(kg_nodes_ont)
        Q = self.q_proj(u_tok).unsqueeze(0).expand(N, K, d)
        Qh = Q.view(N, K, self.num_heads, self.head_dim).transpose(1, 2)

        h_spec, attn_spec = self._cross_attn(Qh, app_spec_tok, self.k_spec, self.v_spec)
        h_spat, attn_spat = self._cross_attn(Qh, rel_tok, self.k_spat, self.v_spat)

        # Learned 2-scalar dataset-adaptive modality prior: r_k = sigmoid(b0 + softplus(b1) * t_k)
        b0 = self.mod_b0.clamp(-3.0, 3.0)
        b1 = F.softplus(self.raw_mod_b1).clamp(max=4.0)
        r_vec = torch.sigmoid(b0 + b1 * t_mod)

        rm = r_vec.view(1, K, 1)
        H = self.norm_h(self.o_proj(rm * h_spec + (1.0 - rm) * h_spat))
        attn_blended = rm * attn_spec + (1.0 - rm) * attn_spat
        self.last_r_spec = r_vec.unsqueeze(0).expand(N, K).detach()

        u_norm = F.normalize(u_tok, dim=-1).unsqueeze(0)
        h_norm = F.normalize(H, dim=-1)
        match_score = (u_norm * h_norm).sum(dim=-1)
        tau_a = self.log_tau_a.exp().clamp(min=1.0, max=20.0)

        lam_hw = F.softplus(self.raw_lambda_hw).clamp(max=2.0)
        a_logits = tau_a * match_score + self.node_bias.unsqueeze(0).clamp(-2.0, 2.0) + lam_hw * log_p_hw.unsqueeze(0)
        a_evid = torch.sigmoid(a_logits)

        a_disc = a_evid * w_disc.unsqueeze(0)
        w_evid = a_disc / a_disc.sum(dim=1, keepdim=True).clamp(min=1e-6)
        g_evid = torch.bmm(w_evid.unsqueeze(1), H).squeeze(1)
        m_sup = torch.bmm(w_evid.unsqueeze(1), attn_blended).squeeze(1)
        return g_evid, m_sup, a_evid, a_logits, u_sem

    def modulate_mid_features(self, h_mid: torch.Tensor, g_evid: torch.Tensor, m_sup: torch.Tensor) -> torch.Tensor:
        N, C2, D2, H2, W2 = h_mid.shape
        L = H2 * W2
        s_mod = (float(L) * m_sup - 1.0).clamp(-1.0, 2.0).view(N, 1, 1, H2, W2)
        d_gamma = torch.tanh(self.film_gen(g_evid)).view(N, C2, D2, 1, 1)
        g_mod = torch.tanh(self.gate_mod)
        return h_mid * (1.0 + g_mod * d_gamma) * (1.0 + g_mod * s_mod)


class KGCausalDisentangler(nn.Module):
    """Support-mask-guided counterfactual feature disentanglement and expansion (KG-CFDE)."""

    def __init__(
        self,
        token_dim: int,
        app_tok_in_dim: int,
        chan_scale: float = 1.3,
        style_floor: float = 0.30,
        logit_mask: bool = False,
    ):
        super().__init__()
        self.chan_scale = float(chan_scale)
        self.style_floor = float(style_floor)
        self.logit_mask = bool(logit_mask)
        self.chan_proj = nn.Linear(token_dim, app_tok_in_dim, bias=False)
        self.chan_ln = nn.LayerNorm(app_tok_in_dim, elementwise_affine=False)

    def compute_support_mask(self, h_mid: torch.Tensor, g_evid: torch.Tensor, m_sup: torch.Tensor) -> torch.Tensor:
        N, C2, D2, H2, W2 = h_mid.shape
        L = H2 * W2
        if self.logit_mask:
            z_chan = (self.chan_scale * self.chan_ln(self.chan_proj(g_evid))).view(N, C2, D2, 1, 1)
            z_spat = (2.0 * (float(L) * m_sup - 1.0)).clamp(-2.0, 2.0).view(N, 1, 1, H2, W2)
            return torch.sigmoid(0.85 * z_chan + 0.15 * z_spat)
        m_chan = torch.sigmoid(self.chan_scale * self.chan_ln(self.chan_proj(g_evid))).view(N, C2, D2, 1, 1)
        m_spat = torch.sigmoid(2.0 * (float(L) * m_sup - 1.0)).view(N, 1, 1, H2, W2)
        return torch.sqrt((m_chan * m_spat).clamp(min=1e-6))

    @staticmethod
    def _sample_cross_class_perm(
        y: Optional[torch.Tensor],
        N: int,
        device: torch.device,
        c_conf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample cross-class style partners while excluding KG-confused class pairs."""
        perm = torch.randperm(N, device=device)
        if y is None or N < 2:
            return perm
        diff = y.unsqueeze(1) != y.unsqueeze(0)
        has_diff = diff.any(dim=1)
        if not bool(has_diff.any()):
            return perm
        if c_conf is not None:
            non_conf = diff & (c_conf[y][:, y] < 0.5)
            has_non_conf = non_conf.any(dim=1, keepdim=True)
            cand_mask = torch.where(has_non_conf, non_conf, diff)
        else:
            cand_mask = diff
        scores = torch.rand((N, N), device=device)
        scores = torch.where(cand_mask, scores, torch.full_like(scores, -1.0))
        best_j = scores.argmax(dim=1)
        return torch.where(has_diff, best_j, perm)

    @staticmethod
    def expand_domain_sensitive(
        h_mid_eff: torch.Tensor,
        m_kg: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        grad_h: Optional[torch.Tensor] = None,
        adv_eps: float = 0.0,
        c_conf: Optional[torch.Tensor] = None,
        style_floor: float = 0.30,
        detach_style_mask: bool = False,
        lam_range: Tuple[float, float] = (-0.1, 1.1),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N = h_mid_eff.shape[0]

        if N >= 2:
            mu = h_mid_eff.mean(dim=(-2, -1), keepdim=True)
            std = (h_mid_eff.var(dim=(-2, -1), unbiased=False, keepdim=True) + 1e-5).sqrt()
            perm = KGCausalDisentangler._sample_cross_class_perm(y, N, h_mid_eff.device, c_conf=c_conf)
            lam = torch.empty((N, 1, 1, 1, 1), device=h_mid_eff.device, dtype=h_mid_eff.dtype).uniform_(
                float(lam_range[0]), float(lam_range[1])
            )
            mu_mix = (1.0 - lam) * mu + lam * mu[perm].detach()
            std_mix = ((1.0 - lam) * std + lam * std[perm].detach()).clamp(min=1e-4)
            h_mix = ((h_mid_eff - mu) / std) * std_mix + mu_mix
        else:
            h_mix = h_mid_eff

        if grad_h is not None and adv_eps > 0.0:
            sens_mask = (1.0 - m_kg.detach()).clamp(min=0.0)
            g_sens = sens_mask * grad_h.detach()
            g_norm = g_sens.flatten(1).norm(dim=1).view(N, 1, 1, 1, 1).clamp(min=1e-6)
            h_sens_ref = sens_mask * h_mid_eff.detach()
            h_norm = h_sens_ref.flatten(1).norm(dim=1).view(N, 1, 1, 1, 1).clamp(min=1e-6)
            raw_delta = adv_eps * (g_sens / g_norm) * h_norm
            delta_sens = torch.where(sens_mask > 0.0, raw_delta, torch.zeros_like(raw_delta))
        else:
            delta_sens = torch.zeros_like(h_mid_eff)

        m_style = m_kg.detach() if detach_style_mask else m_kg
        w_style = (style_floor + (1.0 - style_floor) * (1.0 - m_style)).clamp(0.0, 1.0)
        h_cf = (1.0 - w_style) * h_mid_eff + w_style * h_mix + delta_sens
        m_mean = m_kg.mean(dim=(1, 2, 3, 4), keepdim=True).clamp(min=0.1)
        h_inv = h_mid_eff * (m_kg / m_mean)
        return h_inv, h_cf


class KGCDEModel(nn.Module):
    """Knowledge-Guided Causal Disentanglement and Expansion network (single full configuration)."""

    def __init__(
        self,
        kg_npz_path: str,
        backbone: str = "ms_3d",
        n_bands: int = 48,
        patch_size: int = 13,
        embed_dim: int = 512,
        token_dim: int = 96,
        deterministic_pool: bool = False,
        proto_loss_weight: float = 0.30,
        label_smoothing: float = 0.03,
        use_bf16_backbone: bool = False,
        spec_head_mode: str = "conv1d",
        sph_moe_alpha: float = 0.0,
        use_scene_albedo: bool = True,
        eval_evid_scale: Optional[float] = None,
        force_r_local: bool = False,
        enable_cf_evid: bool = False,
        cf_js_weight: float = 0.50,
        cf_inv_weight: float = 0.25,
        chan_scale: float = 1.3,
    ):
        super().__init__()
        if spec_head_mode not in ("conv1d", "spherical"):
            raise ValueError(f"Unknown spec_head_mode={spec_head_mode}")
        self.backbone_name = backbone
        self.embed_dim = embed_dim
        self.token_dim = token_dim
        self.proto_loss_weight = float(proto_loss_weight)
        self.label_smoothing = float(label_smoothing)
        self.use_bf16_backbone = bool(use_bf16_backbone)
        self.spec_head_mode = spec_head_mode
        self.sph_moe_alpha = float(sph_moe_alpha)
        self.use_scene_albedo = bool(use_scene_albedo)
        self.eval_evid_scale = None if eval_evid_scale is None else float(eval_evid_scale)
        self.force_r_local = bool(force_r_local)
        self.enable_cf_evid = bool(enable_cf_evid)
        self.cf_js_weight = float(cf_js_weight)
        self.cf_inv_weight = float(cf_inv_weight)
        self._bce_pos_weight: Optional[torch.Tensor] = None

        with np.load(kg_npz_path, allow_pickle=False) as d:
            T_etf = torch.from_numpy(d["T_etf"].astype(np.float32))
            evid_vecs = d["evid_vecs"].astype(np.float32)
            M_evid_np = d["M_evid"].astype(np.float32)
            A_pos_np = d["A_pos"].astype(np.float32)
            A_conf_np = d["A_conf"].astype(np.float32) if "A_conf" in d else np.zeros_like(A_pos_np)
            C_conf_np = (
                d["C_conf"].astype(np.float32)
                if "C_conf" in d
                else np.zeros((T_etf.shape[0], T_etf.shape[0]), dtype=np.float32)
            )
            p_hw_np = d["p_hw"].astype(np.float32)
            r_mod_np = d["r_mod"].astype(np.float32)

        # Mean-center frozen CLIP node vectors and apply parameter-free first-hop ontology enrichment.
        evid_t = F.normalize(torch.from_numpy(evid_vecs), dim=-1)
        evid_centered = F.normalize(evid_t - evid_t.mean(dim=0, keepdim=True), dim=-1)
        A_pos_t = torch.from_numpy(A_pos_np)
        evid_ont = F.normalize(evid_centered + (A_pos_t @ evid_centered), dim=-1)

        # Inverse-square-degree discriminative weighting across shared vs. leaf ontology nodes.
        col_deg = np.maximum(M_evid_np.sum(axis=0), 1.0).astype(np.float32)
        w_disc_np = (1.0 / (col_deg ** 2)).astype(np.float32)
        w_bce_np = np.ones_like(col_deg, dtype=np.float32)

        self.num_classes = int(T_etf.shape[0])
        self.n_evid = int(evid_vecs.shape[0])

        self.register_buffer("T_etf", F.normalize(T_etf, dim=-1))
        self.register_buffer("kg_nodes_ont", evid_ont)
        self.register_buffer("M_evid", torch.from_numpy(M_evid_np))
        self.register_buffer("A_pos", A_pos_t)
        self.register_buffer("A_conf", torch.from_numpy(A_conf_np))
        self.register_buffer("C_conf", torch.from_numpy(C_conf_np))
        self._has_c_conf = bool(C_conf_np.sum() > 0.5)
        self.register_buffer("p_hw", torch.from_numpy(p_hw_np))
        self.register_buffer("log_p_hw", torch.log(torch.from_numpy(p_hw_np).clamp(min=0.10)))
        t_mod_np = np.where(r_mod_np > 0.75, 1.0, np.where(r_mod_np < 0.50, -1.0, 0.0)).astype(np.float32)
        self.register_buffer("t_mod", torch.from_numpy(t_mod_np))
        if self.spec_head_mode == "spherical":
            r_mod_np = np.clip(0.55 + 0.45 * r_mod_np, 0.72, 0.92).astype(np.float32)
        self.register_buffer("r_mod", torch.from_numpy(r_mod_np))
        self.register_buffer("w_disc", torch.from_numpy(w_disc_np))
        self.register_buffer("w_bce", torch.from_numpy(w_bce_np))

        self.visual = build_visual_backbone(
            backbone=backbone,
            class_num=self.num_classes,
            patch_size=patch_size,
            n_bands=n_bands,
            embed_dim=embed_dim,
            deterministic_pool=deterministic_pool,
        )
        for p in self.visual.classifier.parameters():
            p.requires_grad = False

        self.log_tau = nn.Parameter(torch.tensor(math.log(12.0)))

        with torch.no_grad():
            was_tr = self.visual.training
            self.visual.eval()
            dummy = torch.zeros((1, n_bands, patch_size, patch_size))
            h2 = self.visual.forward_mid(dummy)
            self.visual.train(was_tr)
            app_tok_in_dim = int(h2.shape[1] * h2.shape[2])

        self.center_affinity = CenterAffinityDecoupledPool(tok_in_dim=app_tok_in_dim, embed_dim=embed_dim)
        if self.spec_head_mode == "spherical":
            self.center_affinity.gate_ca.data.fill_(0.30)

        if self.spec_head_mode == "conv1d":
            self.spec_encoder = CompactPureSpectralEncoder(token_dim=token_dim, n_subbands=4)
            self.gamma_1d = nn.Parameter(torch.tensor(0.25))
            self.app_spec_norm = nn.LayerNorm(token_dim)
        else:
            self.spec_encoder = LinearPhysicalSpectralTokenEncoder(
                n_bands=n_bands,
                token_dim=token_dim,
                smooth_k=5,
                use_scene_albedo=self.use_scene_albedo,
            )
            self.gamma_1d = nn.Parameter(torch.tensor(0.35))
            self.app_spec_norm = nn.LayerNorm(token_dim)

        self.rel_encoder = RelationalFieldEncoder(out_channels=48)
        self.app_tok_proj = nn.Sequential(
            nn.Linear(app_tok_in_dim, token_dim, bias=False),
            nn.LayerNorm(token_dim),
        )
        self.rel_tok_proj = nn.Sequential(
            nn.Linear(48, token_dim, bias=False),
            nn.LayerNorm(token_dim),
        )
        self.kg_interact = ModalityRoutedBiKG(
            n_evid=self.n_evid,
            app_tok_in_dim=app_tok_in_dim,
            kg_in_dim=embed_dim,
            token_dim=token_dim,
            num_heads=4,
        )
        self.sem_align_head = nn.Linear(embed_dim, embed_dim, bias=False)
        self.log_tau_proto = nn.Parameter(torch.tensor(math.log(14.0)))
        self.raw_gate_proto = nn.Parameter(torch.tensor(0.0))

        cf_style_floor = 0.15 if self.num_classes > 7 else (0.35 if self.spec_head_mode == "spherical" else 0.30)
        self.cfde = KGCausalDisentangler(
            token_dim=token_dim,
            app_tok_in_dim=app_tok_in_dim,
            chan_scale=chan_scale,
            style_floor=cf_style_floor,
            logit_mask=(self.spec_head_mode == "spherical"),
        )

        self.sph_head: Optional[SphericalSpectralHead] = None
        if self.spec_head_mode == "spherical" and self.sph_moe_alpha > 0.0:
            self.sph_head = SphericalSpectralHead(
                n_bands=n_bands,
                num_classes=self.num_classes,
                tau=25.0,
                moe_alpha=self.sph_moe_alpha,
                core_size=3,
            )

    def set_bce_pos_weight(self, pos_weight: Optional[torch.Tensor]):
        self._bce_pos_weight = None if pos_weight is None else pos_weight.detach().float()

    def compose_class_prototypes(self, u_sem: torch.Tensor) -> torch.Tensor:
        weights = self.M_evid * (self.p_hw * self.w_disc).unsqueeze(0)
        return F.normalize(weights @ u_sem, dim=-1)

    def _run_visual_mid(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_bf16_backbone and x.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return self.visual.forward_mid(x).float()
        return self.visual.forward_mid(x)

    def _run_visual_head(self, h_mid_in: torch.Tensor) -> torch.Tensor:
        if self.use_bf16_backbone and h_mid_in.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return self.visual.forward_head(h_mid_in).float()
        return self.visual.forward_head(h_mid_in)

    def _classify_from_mid(
        self,
        x: torch.Tensor,
        h_mid_in: torch.Tensor,
        proto_kg: torch.Tensor,
        raw_norm: Optional[torch.Tensor] = None,
        aff_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_app = self._run_visual_head(h_mid_in)
        if self.spec_head_mode == "spherical" and self.training:
            z_app = F.dropout(z_app, p=0.20, training=True)
        z_vis = F.normalize(z_app, dim=-1)
        z_final = self.center_affinity(x, h_mid_in, z_vis, raw_norm=raw_norm, aff_cache=aff_cache)

        tau = self.log_tau.exp().clamp(min=5.0, max=30.0)
        logits_etf = tau * (z_final @ self.T_etf.t())

        z_sem = F.normalize(self.sem_align_head(z_final), dim=-1)
        tau_p = self.log_tau_proto.exp().clamp(min=5.0, max=30.0)
        logits_kg = tau_p * (z_sem @ proto_kg.t())
        w_proto = 0.5 * torch.sigmoid(self.raw_gate_proto)
        logits = logits_etf + w_proto * logits_kg
        return logits, logits_kg, z_final

    def forward(
        self,
        x: torch.Tensor,
        raw_norm: Optional[torch.Tensor] = None,
        return_mid: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Label-free forward pass used identically in training and evaluation."""
        if (self.spec_head_mode == "spherical" or self.force_r_local) and self.use_scene_albedo and raw_norm is not None:
            valid_rn = raw_norm > 0.0
            rn_sum = torch.where(valid_rn, raw_norm, torch.zeros_like(raw_norm)).sum(dim=(-2, -1), keepdim=True)
            rn_cnt = valid_rn.float().sum(dim=(-2, -1), keepdim=True).clamp(min=1.0)
            rn_mean = (rn_sum / rn_cnt).clamp(min=1e-6)
            r_local = torch.where(
                valid_rn,
                (raw_norm / rn_mean).clamp(min=0.25, max=4.0).sqrt(),
                torch.zeros_like(raw_norm),
            )
            x_vis = x * r_local
        else:
            x_vis = x

        h_mid = self._run_visual_mid(x_vis)
        N, C2, D2, H2, W2 = h_mid.shape
        app_tok = self.app_tok_proj(h_mid.permute(0, 3, 4, 1, 2).contiguous().view(N, H2 * W2, C2 * D2))
        if self.use_bf16_backbone and x.is_cuda and isinstance(self.spec_encoder, CompactPureSpectralEncoder):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                spec_1d = self.spec_encoder(x, target_hw=(H2, W2), raw_norm=raw_norm).float()
        else:
            spec_1d = self.spec_encoder(x, target_hw=(H2, W2), raw_norm=raw_norm)
        app_spec_tok = self.app_spec_norm(app_tok + torch.tanh(self.gamma_1d) * spec_1d)

        field_3ch, aff_cache = compute_scale_invariant_field_and_cache(x, raw_norm=raw_norm)
        rel_feat = self.rel_encoder(x, raw_norm=raw_norm, precomputed_field=field_3ch)
        if rel_feat.shape[-2:] != (H2, W2):
            rel_feat = F.interpolate(rel_feat, size=(H2, W2), mode="bilinear", align_corners=False)
        rel_tok = self.rel_tok_proj(rel_feat.permute(0, 2, 3, 1).contiguous().view(N, H2 * W2, 48))

        g_evid, m_sup, a_evid, a_evid_logits, u_sem = self.kg_interact.query_knowledge(
            app_spec_tok, rel_tok, self.kg_nodes_ont, self.log_p_hw, self.w_disc, self.t_mod
        )
        proto_kg = self.compose_class_prototypes(u_sem)
        h_mid_eff = self.kg_interact.modulate_mid_features(h_mid, g_evid, m_sup)

        logits_3d, logits_kg, z_final = self._classify_from_mid(
            x, h_mid_eff, proto_kg, raw_norm=raw_norm, aff_cache=aff_cache
        )
        if self.eval_evid_scale is not None:
            evid_scale = self.eval_evid_scale
        elif self.spec_head_mode == "spherical" and self.num_classes <= 7:
            evid_scale = 2.8
        else:
            evid_scale = 0.0
        if evid_scale > 0.0 and (not self.training):
            w_ev = self.w_disc * self.p_hw
            wp = self.M_evid * w_ev.unsqueeze(0)
            wp = wp / wp.sum(dim=1, keepdim=True).clamp(min=1e-6)
            wn = (1.0 - self.M_evid) * w_ev.unsqueeze(0)
            wn = wn / wn.sum(dim=1, keepdim=True).clamp(min=1e-6)
            logits_evid = evid_scale * (a_evid @ (wp - wn).t())
            logits_3d = logits_3d + logits_evid
            logits_kg = logits_kg + logits_evid

        logits_sph = (
            self.sph_head(x, raw_norm=(raw_norm if self.use_scene_albedo else None))
            if self.sph_head is not None
            else None
        )
        if self.sph_head is not None and (not self.training) and bool(self.sph_head.calibrated.item()):
            logits = self.sph_head.fuse_eval_logits(logits_3d, logits_sph)
        else:
            logits = logits_3d

        out = {
            "logits": logits,
            "logits_3d": logits_3d,
            "logits_sph": logits_sph,
            "logits_kg": logits_kg,
            "z_norm": z_final,
            "a_evid": a_evid,
            "a_evid_logits": a_evid_logits,
            "m_sup": m_sup,
            "r_spec": self.kg_interact.last_r_spec,
        }
        if return_mid:
            out["h_mid_eff"] = h_mid_eff
            out["g_evid"] = g_evid
            out["proto_kg"] = proto_kg
            out["aff_cache"] = aff_cache
            out["spec_1d"] = spec_1d
            out["rel_tok"] = rel_tok
        return out

    def compute_cfde_loss(
        self,
        x: torch.Tensor,
        raw_norm: Optional[torch.Tensor],
        out_clean: Dict[str, Optional[torch.Tensor]],
        y: torch.Tensor,
        adv_eps: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Training-only KG-CFDE loss with confusion-exclusive MixStyle and subspace perturbation."""
        h_mid_eff = out_clean["h_mid_eff"]
        g_evid = out_clean["g_evid"]
        m_sup = out_clean["m_sup"]
        proto_kg = out_clean["proto_kg"]
        aff_cache = out_clean.get("aff_cache")

        m_kg = self.cfde.compute_support_mask(h_mid_eff, g_evid, m_sup)

        grad_h = None
        if adv_eps > 0.0 and h_mid_eff.requires_grad:
            ce_for_grad = F.cross_entropy(out_clean["logits"], y)
            grad_h = torch.autograd.grad(ce_for_grad, h_mid_eff, retain_graph=True, create_graph=False)[0]

        c_conf = self.C_conf if self._has_c_conf else None
        if self.num_classes > 7:
            lam_range = (0.0, 0.55)
        else:
            lam_range = (0.0, 0.7) if self.spec_head_mode == "spherical" else (-0.1, 1.1)
        h_inv, h_mid_cf = self.cfde.expand_domain_sensitive(
            h_mid_eff,
            m_kg,
            y=y,
            grad_h=grad_h,
            adv_eps=adv_eps,
            c_conf=c_conf,
            style_floor=self.cfde.style_floor,
            detach_style_mask=self.cfde.logit_mask,
            lam_range=lam_range,
        )

        loss_cf_evid = h_mid_eff.new_zeros(())
        if (self.spec_head_mode == "spherical" or self.enable_cf_evid) and out_clean.get("rel_tok") is not None:
            N_c, C2, D2, H2, W2 = h_mid_cf.shape
            spec_1d = out_clean.get("spec_1d")
            app_tok_cf = self.app_tok_proj(
                h_mid_cf.permute(0, 3, 4, 1, 2).contiguous().view(N_c, H2 * W2, C2 * D2)
            )
            app_spec_cf = (
                self.app_spec_norm(app_tok_cf + torch.tanh(self.gamma_1d) * spec_1d)
                if spec_1d is not None
                else app_tok_cf
            )
            _, _, a_evid_cf, a_evid_logits_cf, _ = self.kg_interact.query_knowledge(
                app_spec_cf,
                out_clean["rel_tok"],
                self.kg_nodes_ont,
                self.log_p_hw,
                self.w_disc,
                self.t_mod,
            )
            pos_mask = self.M_evid[y]
            pw = (
                None
                if self._bce_pos_weight is None
                else self._bce_pos_weight.to(a_evid_logits_cf.device, dtype=a_evid_logits_cf.dtype)
            )
            pw_cf = None if pw is None else (pw / pw.mean().clamp(min=1.0))
            loss_cf_kg = (
                F.binary_cross_entropy_with_logits(a_evid_logits_cf, pos_mask, pos_weight=pw_cf, reduction="none")
                * self.w_bce.unsqueeze(0)
            ).mean()

            app_tok_inv = self.app_tok_proj(
                h_inv.permute(0, 3, 4, 1, 2).contiguous().view(N_c, H2 * W2, C2 * D2)
            )
            app_spec_inv = (
                self.app_spec_norm(app_tok_inv + torch.tanh(self.gamma_1d) * spec_1d)
                if spec_1d is not None
                else app_tok_inv
            )
            _, _, _, a_evid_logits_inv, _ = self.kg_interact.query_knowledge(
                app_spec_inv,
                out_clean["rel_tok"],
                self.kg_nodes_ont,
                self.log_p_hw,
                self.w_disc,
                self.t_mod,
            )
            loss_inv_kg = (
                F.binary_cross_entropy_with_logits(a_evid_logits_inv, pos_mask, pos_weight=pw_cf, reduction="none")
                * self.w_bce.unsqueeze(0)
            ).mean()
            loss_cf_evid = (
                0.5 * loss_cf_kg
                + 0.5 * F.mse_loss(a_evid_cf, out_clean["a_evid"].detach())
                + 0.25 * loss_inv_kg
            )

        with _freeze_bn_running_stats(self.visual.conv1):
            logits_cf, logits_kg_cf, _ = self._classify_from_mid(
                x, h_mid_cf, proto_kg, raw_norm=raw_norm, aff_cache=aff_cache
            )
            loss_cf_ce = F.cross_entropy(logits_cf, y, label_smoothing=self.label_smoothing)
            if self.proto_loss_weight > 0:
                loss_cf_ce = loss_cf_ce + self.proto_loss_weight * F.cross_entropy(logits_kg_cf, y)

            if self.cf_js_weight > 0.0:
                p_c = F.softmax(out_clean["logits"].detach(), dim=-1).clamp(min=1e-7)
                p_cf = F.softmax(logits_cf, dim=-1).clamp(min=1e-7)
                pm = 0.5 * (p_c + p_cf)
                js_cf = 0.5 * (
                    F.kl_div(pm.log(), p_c, reduction="batchmean")
                    + F.kl_div(pm.log(), p_cf, reduction="batchmean")
                )
            else:
                js_cf = h_mid_eff.new_zeros(())

            if self.cf_inv_weight > 0.0:
                logits_inv, _, _ = self._classify_from_mid(
                    x, h_inv, proto_kg, raw_norm=raw_norm, aff_cache=aff_cache
                )
                loss_inv = F.cross_entropy(logits_inv, y)
            else:
                loss_inv = h_mid_eff.new_zeros(())

        total_cf = loss_cf_ce + self.cf_js_weight * js_cf + self.cf_inv_weight * loss_inv + loss_cf_evid
        return total_cf, {
            "cf_ce": loss_cf_ce.detach(),
            "inv_ce": loss_inv.detach(),
            "m_kg_mean": m_kg.detach().mean(),
            "m_kg_std": m_kg.detach().std(),
        }

    def compute_supervised_loss(
        self,
        out: Dict[str, Optional[torch.Tensor]],
        y: torch.Tensor,
        return_info: bool = True,
        kg_bce_weight: float = 1.0,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        loss_ce = F.cross_entropy(out["logits"], y, label_smoothing=self.label_smoothing)
        total = loss_ce
        info = {"ce": loss_ce.detach()} if return_info else None

        if kg_bce_weight > 0.0:
            pos_mask = self.M_evid[y]
            pw = (
                None
                if self._bce_pos_weight is None
                else self._bce_pos_weight.to(out["a_evid_logits"].device, dtype=out["a_evid_logits"].dtype)
            )
            bce_elem = F.binary_cross_entropy_with_logits(
                out["a_evid_logits"], pos_mask, pos_weight=pw, reduction="none"
            )
            loss_kg = (bce_elem * self.w_bce.unsqueeze(0)).mean()
            total = total + (loss_kg if kg_bce_weight == 1.0 else kg_bce_weight * loss_kg)
            if return_info:
                info["kg_bce"] = loss_kg.detach()

        if self.proto_loss_weight > 0:
            loss_p = F.cross_entropy(out["logits_kg"], y, label_smoothing=self.label_smoothing)
            total = total + self.proto_loss_weight * loss_p
            if return_info:
                info["proto_ce"] = loss_p.detach()

        return total, info

    def compute_consistency_loss(self, out1: Dict, out2: Dict, include_evid_mse: bool = True) -> torch.Tensor:
        p1 = F.softmax(out1["logits"], dim=-1).clamp(min=1e-7)
        p2 = F.softmax(out2["logits"], dim=-1).clamp(min=1e-7)
        m = 0.5 * (p1 + p2)
        loss = 0.5 * (
            F.kl_div(m.log(), p1, reduction="batchmean")
            + F.kl_div(m.log(), p2, reduction="batchmean")
        )
        if include_evid_mse and out1["a_evid"] is not None and out2["a_evid"] is not None:
            loss = loss + F.mse_loss(out1["a_evid"], out2["a_evid"])
        return loss
