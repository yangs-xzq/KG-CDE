"""MAT v5 / v7.3 HSI dataset loader with single-scene dual-scale normalization.

Produces:
  - Per-pixel L2 normalized hyperspectral cube (`pixel_l2`), invariant to global
    radiometric scale shifts.
  - Auxiliary `raw_norm` channel: per-pixel L2 norm scaled by the single-scene terrestrial
    median (invalid pixels kept at 0.0), feeding relative log-albedo cues.
  - Single-scene unsupervised Half-DOS + p90 bright-land flat-field equalization for
    full VNIR-SWIR EO-1 Hyperion scenes (HyRANK).
"""
import hashlib
from pathlib import Path
from typing import Dict, Optional, Tuple

try:
    import h5py
except ImportError:
    h5py = None
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
import torch

DATASET_DEFAULTS = {
    "houston": {
        "n_bands": 48,
        "batch_size": 16,
        "short_names": ["GrassH", "GrassS", "Trees", "Water", "ResBld", "NonRes", "Road"],
        "no_water_idx": [0, 1, 2, 4, 5, 6],
        "auc_pairs": [(4, 5, "AUC(R/NR)"), (0, 1, "AUC(GH/GS)"), (5, 6, "AUC(NR/Rd)")],
    },
    "pavia": {
        "n_bands": 102,
        "batch_size": 256,
        "short_names": ["Trees", "Asphlt", "Bricks", "Bitumn", "Shadow", "Meadow", "BSoil"],
        "no_water_idx": [0, 1, 2, 3, 4, 5, 6],
        "auc_pairs": [(1, 3, "AUC(As/Bi)"), (1, 2, "AUC(As/Br)"), (0, 5, "AUC(Tr/Md)")],
    },
    "hyrank": {
        "n_bands": 176,
        "batch_size": 128,
        "short_names": [
            "DenseUrb", "MinExtr", "Arable", "FruitTr", "OliveGrv", "ConifFor",
            "DenseScl", "SparseScl", "SparseVeg", "RockSand", "Water", "CoastWat",
        ],
        "no_water_idx": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        "auc_pairs": [(0, 8, "AUC(Ur/SV)"), (4, 7, "AUC(Ol/SS)"), (6, 7, "AUC(DS/SS)")],
    },
}


def _load_mat_array(mat_path: Path, preferred_keys: Tuple[str, ...], expected_ndim: int) -> Tuple[np.ndarray, bool]:
    if h5py is not None and h5py.is_hdf5(str(mat_path)):
        with h5py.File(str(mat_path), "r") as f:
            keys = list(f.keys())
            for pk in preferred_keys:
                if pk in f and hasattr(f[pk], "shape") and len(f[pk].shape) == expected_ndim:
                    return np.asarray(f[pk]), True
            cands = [k for k in keys if hasattr(f[k], "shape") and len(f[k].shape) == expected_ndim]
            if len(cands) == 1:
                return np.asarray(f[cands[0]]), True
            raise KeyError(f"Could not uniquely find {expected_ndim}D dataset in HDF5 {mat_path}; keys={keys}")

    d = loadmat(str(mat_path))
    keys = [k for k in d.keys() if not k.startswith("__")]
    for pk in preferred_keys:
        if pk in d and isinstance(d[pk], np.ndarray) and d[pk].ndim == expected_ndim:
            return np.asarray(d[pk]), False
    cands = [k for k in keys if isinstance(d[k], np.ndarray) and d[k].ndim == expected_ndim]
    if len(cands) == 1:
        return np.asarray(d[cands[0]]), False
    raise KeyError(f"Could not uniquely find {expected_ndim}D array in {mat_path}; keys={keys}")


def load_hsi_cube_and_labels(
    image_path: Path,
    label_path: Path,
    expected_bands: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    cube, img_h5 = _load_mat_array(
        image_path,
        ("ori_data", "paviaU", "paviaC", "pavia", "Houston13", "Houston18", "data", "img"),
        expected_ndim=3,
    )
    labels, lbl_h5 = _load_mat_array(
        label_path,
        ("map", "paviaU_7gt", "paviaC_7gt", "paviaU_gt", "paviaC_gt", "Houston13_7gt", "Houston18_7gt", "gt", "labels"),
        expected_ndim=2,
    )

    cube = np.asarray(cube, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)

    h_l, w_l = labels.shape
    matched = False
    for perm in [(0, 1, 2), (1, 2, 0), (0, 2, 1), (2, 1, 0), (1, 0, 2), (2, 0, 1)]:
        sh = tuple(cube.shape[i] for i in perm)
        if sh[:2] == (h_l, w_l):
            if expected_bands is None or sh[2] in (expected_bands, expected_bands + 1):
                cube = cube.transpose(perm)
                matched = True
                break

    if not matched:
        for perm in [(0, 1, 2), (1, 2, 0), (0, 2, 1)]:
            sh = tuple(cube.shape[i] for i in perm)
            if sh[:2] == (w_l, h_l) and (img_h5 != lbl_h5):
                if expected_bands is None or sh[2] in (expected_bands, expected_bands + 1):
                    cube = cube.transpose(perm)
                    labels = labels.T
                    matched = True
                    break

    if not matched:
        raise ValueError(f"Cannot align cube {cube.shape} with labels {labels.shape} for expected_bands={expected_bands}.")

    if expected_bands is not None and cube.shape[2] == expected_bands + 1:
        cube = cube[:, :, :expected_bands]
    elif expected_bands is not None and cube.shape[2] != expected_bands:
        raise ValueError(f"Expected {expected_bands} bands in {image_path}, got {cube.shape[2]}")

    if not np.isfinite(cube).all():
        raise ValueError(f"Non-finite values found in {image_path}")
    return np.ascontiguousarray(cube, dtype=np.float32), np.ascontiguousarray(labels, dtype=np.int64)


def compute_scaled_raw_norm(cube: np.ndarray, exclude_water: bool = False) -> np.ndarray:
    """Compute per-pixel raw L2 norm scaled by single-scene terrestrial median to ~1.0 scale.

    Global-scale-invariant: multiplying `cube` by any s > 0 yields identical output.
    When `exclude_water=True`, excludes strong NIR-absorbing open water (`NIR < 0.65 * VIS`)
    from the denominator median so large rivers do not depress the scene reference.
    """
    raw_norm = np.sqrt(np.sum(cube.astype(np.float64) ** 2, axis=-1))
    valid = raw_norm > 0.0
    if exclude_water and cube.shape[-1] >= 16:
        n_b = cube.shape[-1]
        if n_b > 120:
            vis = cube[..., : max(1, n_b // 6)].mean(axis=-1)
            nir = cube[..., n_b // 4 : n_b // 2].mean(axis=-1)
        else:
            b_vis = max(1, n_b // 3)
            b_nir = max(1, n_b // 4)
            vis = cube[..., :b_vis].mean(axis=-1)
            nir = cube[..., -b_nir:].mean(axis=-1)
        land = valid & (nir >= 0.65 * vis)
        ref = raw_norm[land] if int(land.sum()) >= max(100, int(0.10 * valid.sum())) else raw_norm[valid]
    else:
        ref = raw_norm[valid]
    med = float(np.median(ref)) if ref.size > 0 else 1.0
    if med <= 0.0:
        med = 1.0
    scaled = np.where(valid, raw_norm / med, 0.0)
    return np.ascontiguousarray(scaled, dtype=np.float32)


def normalize_pixel_l2(cube: np.ndarray) -> np.ndarray:
    """Single-scene unsupervised per-pixel L2 spectral normalization."""
    norms = np.sqrt(np.sum(cube * cube, axis=-1, keepdims=True))
    out = np.zeros_like(cube, dtype=np.float32)
    valid = norms > 0
    np.divide(cube, norms, out=out, where=valid)
    return out


class CachedPatchSubset:
    """Contiguous GPU patch cache for fast training batch slicing."""

    def __init__(self, x_all: torch.Tensor, raw_norm_all: torch.Tensor, y_all: torch.Tensor):
        self.x_all = x_all
        self.raw_norm_all = raw_norm_all
        self.y_all = y_all

    def get_batch_by_local_indices(self, local_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x_all[local_idx], self.raw_norm_all[local_idx], self.y_all[local_idx]


def equalize_toa_pseudo_reflectance(cube: np.ndarray) -> np.ndarray:
    """Single-scene unsupervised Half-DOS + p90 bright-land flat-field pseudo-reflectance."""
    raw_norm = np.sqrt(np.sum(cube.astype(np.float64) ** 2, axis=-1))
    valid = raw_norm > 0.0
    if not np.any(valid):
        return np.ascontiguousarray(cube, dtype=np.float32)
    n_b = cube.shape[-1]
    if n_b > 120:
        vis = cube[..., : max(1, n_b // 6)].mean(axis=-1)
        nir = cube[..., n_b // 4 : n_b // 2].mean(axis=-1)
    else:
        vis = cube[..., : max(1, n_b // 3)].mean(axis=-1)
        nir = cube[..., -max(1, n_b // 4) :].mean(axis=-1)
    land = valid & (nir >= 0.65 * vis)
    ref_land = cube[land] if int(land.sum()) >= max(100, int(0.10 * valid.sum())) else cube[valid]
    lo = 0.5 * np.percentile(cube[valid], 0.5, axis=0)
    hi = np.percentile(ref_land, 90.0, axis=0)
    span = np.maximum(hi - lo, 0.0)
    pos_span = span[span > 0.0]
    floor = 0.06 * float(np.median(pos_span)) if pos_span.size > 0 else 1.0
    denom = np.maximum(span, max(floor, 1e-8))
    out = np.where(valid[..., None], np.maximum(cube.astype(np.float64) - lo, 0.0) / denom, 0.0)
    return np.ascontiguousarray(out, dtype=np.float32)


class HSIPatchCube:
    def __init__(
        self,
        image_path: Path,
        label_path: Path,
        patch_size: int = 13,
        pad_mode: str = "symmetric",
        expected_bands: Optional[int] = None,
        device: torch.device = torch.device("cpu"),
        exclude_water_norm: bool = False,
        equalize_toa: bool = False,
    ):
        cube, labels = load_hsi_cube_and_labels(image_path, label_path, expected_bands=expected_bands)
        if equalize_toa:
            cube = equalize_toa_pseudo_reflectance(cube)
        cube_norm = normalize_pixel_l2(cube)
        raw_norm = compute_scaled_raw_norm(cube, exclude_water=exclude_water_norm)

        pad = patch_size // 2
        cube_pad = np.pad(cube_norm, ((pad, pad), (pad, pad), (0, 0)), mode=pad_mode)
        raw_norm_pad = np.pad(raw_norm, ((pad, pad), (pad, pad)), mode=pad_mode)

        self.cube_pad = torch.from_numpy(np.ascontiguousarray(cube_pad.transpose(2, 0, 1))).to(device)
        self.raw_norm_pad = torch.from_numpy(np.ascontiguousarray(raw_norm_pad[None, :, :])).to(device)
        self.n_bands = int(cube.shape[2])
        self.patch_size = int(patch_size)
        self.norm_mode = "pixel_l2"
        self.exclude_water_norm = bool(exclude_water_norm)
        self.equalize_toa = bool(equalize_toa)
        self.device = device

        rows, cols = np.nonzero(labels)
        y = labels[rows, cols] - 1
        uniq = np.unique(y)
        assert np.array_equal(uniq, np.arange(len(uniq))), f"Unexpected label IDs in {label_path}: {uniq}"

        self.rows_np = rows.astype(np.int64)
        self.cols_np = cols.astype(np.int64)
        self.y_np = y.astype(np.int64)
        self.num_classes = int(len(uniq))
        self.class_counts = np.bincount(self.y_np, minlength=self.num_classes).tolist()

        self.rows_t = torch.from_numpy(self.rows_np).to(device)
        self.cols_t = torch.from_numpy(self.cols_np).to(device)
        self.y_t = torch.from_numpy(self.y_np).to(device)
        self._dr = torch.arange(patch_size, device=device).view(1, patch_size, 1)
        self._dc = torch.arange(patch_size, device=device).view(1, 1, patch_size)

    def get_batch_by_indices(self, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_b = self.rows_t[idx]
        c_b = self.cols_t[idx]
        rr = r_b.view(-1, 1, 1) + self._dr
        cc = c_b.view(-1, 1, 1) + self._dc
        xb = self.cube_pad[:, rr, cc].permute(1, 0, 2, 3).contiguous()
        raw_norm_b = self.raw_norm_pad[:, rr, cc].permute(1, 0, 2, 3).contiguous()
        yb = self.y_t[idx]
        return xb, raw_norm_b, yb

    @torch.no_grad()
    def maybe_cache_subset(
        self,
        idx: torch.Tensor,
        max_cache_bytes: int = 6_000_000_000,
        chunk_size: int = 2048,
    ) -> Optional[CachedPatchSubset]:
        """Pre-extract a subset of patches into contiguous GPU memory when memory budget allows."""
        n = int(idx.shape[0])
        need_bytes = n * (self.n_bands + 1) * self.patch_size * self.patch_size * 4
        if need_bytes > max_cache_bytes:
            return None
        if self.device.type == "cuda":
            try:
                free_bytes, _ = torch.cuda.mem_get_info(self.device)
                if free_bytes < 4 * need_bytes:
                    return None
            except Exception:
                return None

        x_chunks, rn_chunks, y_chunks = [], [], []
        for s in range(0, n, chunk_size):
            xb, rnb, yb = self.get_batch_by_indices(idx[s : s + chunk_size])
            x_chunks.append(xb)
            rn_chunks.append(rnb)
            y_chunks.append(yb)
        return CachedPatchSubset(
            torch.cat(x_chunks, dim=0).contiguous(),
            torch.cat(rn_chunks, dim=0).contiguous(),
            torch.cat(y_chunks, dim=0).contiguous(),
        )

    def make_stratified_8020_split(self, split_seed: int, test_size: float = 0.2) -> Dict:
        all_idx = np.arange(len(self.y_np), dtype=np.int64)
        tr_idx, va_idx = train_test_split(
            all_idx, test_size=test_size, stratify=self.y_np, random_state=int(split_seed)
        )
        tr_idx, va_idx = np.sort(tr_idx), np.sort(va_idx)
        tr_counts = np.bincount(self.y_np[tr_idx], minlength=self.num_classes).tolist()
        va_counts = np.bincount(self.y_np[va_idx], minlength=self.num_classes).tolist()
        split_sha = hashlib.sha256(tr_idx.tobytes()).hexdigest()
        return {
            "train_idx": torch.from_numpy(tr_idx).to(self.device),
            "val_idx": torch.from_numpy(va_idx).to(self.device),
            "train_y_cpu": torch.from_numpy(self.y_np[tr_idx].copy()),
            "val_y_cpu": torch.from_numpy(self.y_np[va_idx].copy()),
            "train_counts": tr_counts,
            "val_counts": va_counts,
            "split_seed": int(split_seed),
            "split_sha256": split_sha,
        }
