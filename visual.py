"""3D-CNN visual backbones for cross-scene HSI classification:
  1) D_Res_3d_CNN  : Standard LDGnet-style 3D residual CNN backbone.
  2) MS_Res_3d_CNN : Multi-scale spectral-preserving 3D residual CNN with 3D SE blocks,
                     center-symmetric conv1, and center+global pooling.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from deterministic_pool import replace_model_pools


def conv3x3x3(in_channel: int, out_channel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(in_channel, out_channel, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm3d(out_channel),
    )


class residual_block(nn.Module):
    def __init__(self, in_channel: int, out_channel: int):
        super().__init__()
        self.conv1 = conv3x3x3(in_channel, out_channel)
        self.conv2 = conv3x3x3(out_channel, out_channel)
        self.conv3 = conv3x3x3(out_channel, out_channel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = F.relu(self.conv1(x), inplace=True)
        x2 = F.relu(self.conv2(x1), inplace=True)
        x3 = self.conv3(x2)
        return F.relu(x1 + x3, inplace=True)


class D_Res_3d_CNN(nn.Module):
    def __init__(
        self,
        in_channel: int = 1,
        out_channel1: int = 8,
        out_channel2: int = 16,
        class_num: int = 7,
        patch_size: int = 13,
        n_bands: int = 48,
        embed_dim: int = 512,
        deterministic_pool: bool = False,
    ):
        super().__init__()
        self.in_channel = in_channel
        self.n_bands = n_bands
        self.patch_size = patch_size
        self.block1 = residual_block(in_channel, out_channel1)
        self.maxpool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), padding=(0, 1, 1), stride=(4, 2, 2))
        self.block2 = residual_block(out_channel1, out_channel2)
        self.maxpool2 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2), padding=(0, 1, 1))
        self.conv1 = nn.Conv3d(out_channel2, 32, kernel_size=(1, 3, 3), bias=False)
        flat_dim = self._get_layer_size()
        self.fc = nn.Linear(flat_dim, embed_dim, bias=False)
        self.classifier = nn.Linear(flat_dim, class_num, bias=False)
        if deterministic_pool:
            replace_model_pools(self)

    def _get_layer_size(self) -> int:
        with torch.no_grad():
            x = torch.zeros((1, self.in_channel, self.n_bands, self.patch_size, self.patch_size))
            x = self.block1(x)
            x = self.maxpool1(x)
            x = self.block2(x)
            x = self.maxpool2(x)
            x = self.conv1(x)
            return int(x.view(x.shape[0], -1).size(1))

    def forward_mid(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(1)
        h = self.maxpool1(self.block1(h))
        return self.maxpool2(self.block2(h))

    def forward_head(self, h_mid: torch.Tensor) -> torch.Tensor:
        h_out = self.conv1(h_mid)
        return self.fc(h_out.view(h_out.shape[0], -1))

    def forward(self, x: torch.Tensor):
        h_mid = self.forward_mid(x)
        h_out = self.conv1(h_mid)
        feat = h_out.view(h_out.shape[0], -1)
        return self.classifier(feat), self.fc(feat)


class SqueezeExcite3d(nn.Module):
    """Lightweight deterministic 3D channel attention (mean pooling for deterministic CUDA execution)."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc1 = nn.Linear(channels, mid, bias=False)
        self.fc2 = nn.Linear(mid, channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(-3, -2, -1))
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True))).view(x.shape[0], x.shape[1], 1, 1, 1)
        return x * w


class MultiScaleSpecSpatBlock(nn.Module):
    """Multi-scale 3D spectral-spatial residual block + 3D SE (parallel 3x3x3 + spectral 5x1x1 + spatial 1x5x5)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
        half = out_ch // 2
        self.branch_spec = nn.Sequential(
            nn.Conv3d(out_ch, half, kernel_size=(5, 1, 1), stride=1, padding=(2, 0, 0), bias=False),
            nn.BatchNorm3d(half),
            nn.ReLU(inplace=True),
        )
        self.branch_spat = nn.Sequential(
            nn.Conv3d(out_ch, out_ch - half, kernel_size=(1, 5, 5), stride=1, padding=(0, 2, 2), bias=False),
            nn.BatchNorm3d(out_ch - half),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
        )
        self.se = SqueezeExcite3d(out_ch, reduction=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.stem(x)
        ms = torch.cat([self.branch_spec(x1), self.branch_spat(x1)], dim=1)
        return F.relu(x1 + self.se(self.fuse(ms)), inplace=True)


class MS_Res_3d_CNN(nn.Module):
    """Regularized spectral-preserving multi-scale 3D-CNN with D4-invariant Center+Global pooling."""

    def __init__(
        self,
        in_channel: int = 1,
        out_channel1: int = 12,
        out_channel2: int = 24,
        class_num: int = 7,
        patch_size: int = 13,
        n_bands: int = 48,
        embed_dim: int = 512,
        deterministic_pool: bool = False,
    ):
        super().__init__()
        self.in_channel = in_channel
        self.n_bands = n_bands
        self.patch_size = patch_size
        self.block1 = MultiScaleSpecSpatBlock(in_channel, out_channel1)
        self.maxpool1 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2), padding=(0, 1, 1))
        self.block2 = MultiScaleSpecSpatBlock(out_channel1, out_channel2)
        self.maxpool2 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2), padding=(0, 1, 1))
        # padding=(0,1,1) preserves exact 4x4 center symmetry for D4-invariant center+global pooling
        self.conv1 = nn.Sequential(
            nn.Conv3d(out_channel2, 48, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(48),
            nn.ReLU(inplace=True),
        )
        self.head_drop = nn.Dropout(p=0.25)
        flat_dim = self._get_layer_size()
        self.fc = nn.Linear(flat_dim, embed_dim, bias=False)
        self.classifier = nn.Linear(flat_dim, class_num, bias=False)
        if deterministic_pool:
            replace_model_pools(self)

    @staticmethod
    def _pool_center_global(h_out: torch.Tensor) -> torch.Tensor:
        # h_out: (N, C, D, H2, W2) -> D4-invariant center-region + global context pooling
        H2, W2 = h_out.shape[-2], h_out.shape[-1]
        if H2 >= 4 and W2 >= 4:
            r0, r1 = H2 // 2 - 1, H2 // 2 + 1
            c0, c1 = W2 // 2 - 1, W2 // 2 + 1
            f_center = h_out[:, :, :, r0:r1, c0:c1].mean(dim=(-2, -1))
        else:
            f_center = h_out[:, :, :, H2 // 2, W2 // 2]
        f_global = h_out.mean(dim=(-2, -1))
        return torch.cat([f_center, f_global], dim=1).flatten(1)

    def _get_layer_size(self) -> int:
        with torch.no_grad():
            x = torch.zeros((1, self.in_channel, self.n_bands, self.patch_size, self.patch_size))
            h = self.maxpool2(self.block2(self.maxpool1(self.block1(x))))
            h = self.conv1(h)
            return int(self._pool_center_global(h).size(1))

    def forward_mid(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(1)
        h = self.maxpool1(self.block1(h))
        return self.maxpool2(self.block2(h))

    def forward_head(self, h_mid: torch.Tensor) -> torch.Tensor:
        h_out = self.conv1(h_mid)
        feat = self._pool_center_global(h_out)
        return self.fc(self.head_drop(feat))

    def forward(self, x: torch.Tensor):
        h_mid = self.forward_mid(x)
        h_out = self.conv1(h_mid)
        feat = self._pool_center_global(h_out)
        return self.classifier(feat), self.fc(self.head_drop(feat))


def build_visual_backbone(
    backbone: str,
    class_num: int,
    patch_size: int,
    n_bands: int,
    embed_dim: int = 512,
    deterministic_pool: bool = False,
) -> nn.Module:
    if backbone == "d_res3d":
        return D_Res_3d_CNN(
            in_channel=1, out_channel1=8, out_channel2=16,
            class_num=class_num, patch_size=patch_size, n_bands=n_bands,
            embed_dim=embed_dim, deterministic_pool=deterministic_pool,
        )
    if backbone == "ms_3d":
        return MS_Res_3d_CNN(
            in_channel=1, out_channel1=12, out_channel2=24,
            class_num=class_num, patch_size=patch_size, n_bands=n_bands,
            embed_dim=embed_dim, deterministic_pool=deterministic_pool,
        )
    raise ValueError(f"Unknown backbone: {backbone}")
