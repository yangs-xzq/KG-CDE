"""Physics-consistent synchronized dual-scale radiometric-atmospheric augmentation.

Applies low-frequency multiplicative transmittance gain, additive Rayleigh/aerosol path
radiance L_path(lam) = a * (1 - lam_norm)^2 prior to pixel L2 renormalization, mild sensor
noise, and synchronized dihedral flips/rotations across (x_l2, raw_norm).
"""
import math
from typing import Dict, Optional, Tuple, Union
import torch


class HSISemanticDomainAug:
    def __init__(
        self,
        n_bands: int = 48,
        patch_size: int = 13,
        spectral_amp: float = 0.18,
        band_jitter: float = 0.03,
        additive_noise: float = 0.008,
        path_rad_max: float = 0.03,
        preserve_albedo: bool = False,
        exposure_min: float = 0.65,
        exposure_max: float = 1.60,
        gamma_min: float = 0.85,
        gamma_max: float = 1.18,
        raw_norm_gamma_min: float = 0.90,
        raw_norm_gamma_max: float = 1.10,
    ):
        self.n_bands = n_bands
        self.patch_size = patch_size
        self.spectral_amp = spectral_amp
        self.band_jitter = band_jitter
        self.additive_noise = additive_noise
        self.path_rad_max = path_rad_max
        self.preserve_albedo = preserve_albedo
        self.log_exp_min = math.log(exposure_min)
        self.log_exp_max = math.log(exposure_max)
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.raw_norm_gamma_min = raw_norm_gamma_min
        self.raw_norm_gamma_max = raw_norm_gamma_max

        t = torch.linspace(0.0, math.pi, n_bands)
        basis = torch.stack([
            torch.cos(1.0 * t),
            torch.sin(1.0 * t),
            torch.cos(2.0 * t),
            torch.sin(2.0 * t),
            torch.cos(3.0 * t),
            torch.sin(3.0 * t),
        ], dim=0)
        freq_decay = torch.tensor([1.0, 1.0, 0.65, 0.65, 0.35, 0.35], dtype=basis.dtype).unsqueeze(1)
        self.scaled_basis = basis * freq_decay
        # Rayleigh/aerosol scattering profile: strongest in blue/VIS, decays smoothly into NIR
        lam_norm = torch.linspace(0.0, 1.0, n_bands)
        self.rayleigh_profile = (1.0 - lam_norm).pow(2)
        self._cache: Dict[Tuple[torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_cached(self, device: torch.device, dtype: torch.dtype):
        key = (device, dtype)
        item = self._cache.get(key)
        if item is None:
            item = (
                self.scaled_basis.to(device=device, dtype=dtype),
                self.rayleigh_profile.to(device=device, dtype=dtype),
            )
            self._cache[key] = item
        return item

    @torch.no_grad()
    def __call__(
        self,
        x: torch.Tensor,
        raw_norm: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        N, C, H, W = x.shape
        device = x.device
        dtype = x.dtype

        nonzero_mask = (torch.linalg.vector_norm(x, dim=1, keepdim=True) > 1e-6)
        out = x

        out_norm = None
        norm_valid = None
        if raw_norm is not None:
            norm_valid = (raw_norm > 0.0) & nonzero_mask
            if self.raw_norm_gamma_min != 1.0 or self.raw_norm_gamma_max != 1.0:
                g_rn = torch.empty((N, 1, 1, 1), device=device, dtype=raw_norm.dtype).uniform_(
                    self.raw_norm_gamma_min, self.raw_norm_gamma_max
                )
                out_norm = torch.where(
                    norm_valid,
                    raw_norm.clamp(min=1e-12).pow(g_rn),
                    torch.zeros_like(raw_norm),
                )
            else:
                out_norm = torch.where(norm_valid, raw_norm, torch.zeros_like(raw_norm))

        if self.preserve_albedo:
            gamma = torch.empty((N, 1, 1, 1), device=device, dtype=dtype).uniform_(self.gamma_min, self.gamma_max)
            out = torch.where(nonzero_mask, out.clamp(min=1e-6).pow(gamma), torch.zeros_like(out))
            log_scale = torch.empty((N, 1, 1, 1), device=device, dtype=dtype).uniform_(self.log_exp_min, self.log_exp_max)
            out = out * log_scale.exp()

        scaled_basis, rayleigh = self._get_cached(device, dtype)
        coeffs = torch.empty((N, scaled_basis.shape[0]), device=device, dtype=dtype).uniform_(-1.0, 1.0)
        curve = coeffs @ scaled_basis
        curve = curve / (curve.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6))
        gain = (1.0 + self.spectral_amp * curve).clamp(min=0.6, max=1.5)

        if self.band_jitter > 0:
            jitter = 1.0 + torch.randn((N, C), device=device, dtype=dtype) * self.band_jitter
            gain = gain * jitter.clamp(min=0.85, max=1.15)

        out = out * gain.unsqueeze(-1).unsqueeze(-1)

        # Physical additive atmospheric path radiance (Rayleigh/aerosol haze shift before L2 norm)
        if self.path_rad_max > 0:
            amp_haze = torch.empty((N, 1, 1, 1), device=device, dtype=dtype).uniform_(0.0, self.path_rad_max)
            out = out + amp_haze * rayleigh.view(1, C, 1, 1)

        if self.additive_noise > 0:
            if self.preserve_albedo:
                patch_rms = out.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp(min=1e-4)
                out = out + torch.randn_like(out) * (0.02 * patch_rms)
            else:
                out = out + torch.randn_like(out) * self.additive_noise

        # Synchronized dihedral transforms (CPU scalar RNG avoids CUDA sync stalls)
        if torch.rand((), device="cpu").item() < 0.5:
            out = torch.flip(out, dims=[-1])
            nonzero_mask = torch.flip(nonzero_mask, dims=[-1])
            if out_norm is not None:
                out_norm = torch.flip(out_norm, dims=[-1])
                norm_valid = torch.flip(norm_valid, dims=[-1])
        if torch.rand((), device="cpu").item() < 0.5:
            out = torch.flip(out, dims=[-2])
            nonzero_mask = torch.flip(nonzero_mask, dims=[-2])
            if out_norm is not None:
                out_norm = torch.flip(out_norm, dims=[-2])
                norm_valid = torch.flip(norm_valid, dims=[-2])
        k_rot = int(torch.randint(0, 4, (), device="cpu").item())
        if k_rot > 0:
            out = torch.rot90(out, k=k_rot, dims=[-2, -1])
            nonzero_mask = torch.rot90(nonzero_mask, k=k_rot, dims=[-2, -1])
            if out_norm is not None:
                out_norm = torch.rot90(out_norm, k=k_rot, dims=[-2, -1])
                norm_valid = torch.rot90(norm_valid, k=k_rot, dims=[-2, -1])

        if self.preserve_albedo:
            out = torch.where(nonzero_mask, out.clamp(min=0.0, max=3.0), torch.zeros_like(out))
        else:
            new_norm = torch.linalg.vector_norm(out, dim=1, keepdim=True).clamp(min=1e-8)
            out = torch.where(nonzero_mask, out / new_norm, torch.zeros_like(out))

        if out_norm is not None:
            out_norm = torch.where(norm_valid, out_norm, torch.zeros_like(out_norm))
            return out, out_norm
        return out
