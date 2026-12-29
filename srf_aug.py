"""Edge-preserving 3-tap spectral response function (SRF) augmentation with dual-scale sync."""
from typing import Optional, Tuple, Union
import torch
from augmentation import HSISemanticDomainAug


class SRFSpectralDomainAug(HSISemanticDomainAug):
    def __init__(
        self,
        n_bands: int = 48,
        patch_size: int = 13,
        srf_prob: float = 0.5,
        srf_max_eps: float = 0.15,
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
        super().__init__(
            n_bands=n_bands,
            patch_size=patch_size,
            spectral_amp=spectral_amp,
            band_jitter=band_jitter,
            additive_noise=additive_noise,
            path_rad_max=path_rad_max,
            preserve_albedo=preserve_albedo,
            exposure_min=exposure_min,
            exposure_max=exposure_max,
            gamma_min=gamma_min,
            gamma_max=gamma_max,
            raw_norm_gamma_min=raw_norm_gamma_min,
            raw_norm_gamma_max=raw_norm_gamma_max,
        )
        self.srf_prob = srf_prob
        self.srf_max_eps = srf_max_eps

    @torch.no_grad()
    def __call__(
        self,
        x: torch.Tensor,
        raw_norm: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        N, B, H, W = x.shape
        device = x.device
        dtype = x.dtype

        if B >= 3 and self.srf_prob > 0 and self.srf_max_eps > 0:
            nonzero_mask = (torch.linalg.vector_norm(x, dim=1, keepdim=True) > 1e-6)
            apply_mask = (torch.rand((N, 1, 1, 1), device=device) < self.srf_prob).to(dtype=dtype)
            eps_l = torch.empty((N, 1, 1, 1), device=device, dtype=dtype).uniform_(0.0, self.srf_max_eps) * apply_mask
            eps_r = torch.empty((N, 1, 1, 1), device=device, dtype=dtype).uniform_(0.0, self.srf_max_eps) * apply_mask
            w_c = 1.0 - eps_l - eps_r

            x_left = torch.cat([x[:, :1, :, :], x[:, :-1, :, :]], dim=1)
            x_right = torch.cat([x[:, 1:, :, :], x[:, -1:, :, :]], dim=1)
            x_srf = eps_l * x_left + w_c * x + eps_r * x_right
            x = torch.where(nonzero_mask, x_srf, torch.zeros_like(x_srf))

        return super().__call__(x, raw_norm=raw_norm)
