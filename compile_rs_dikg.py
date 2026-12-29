"""Compile RS-DIKG (rs_dikg.json) into dataset-specific graph tensors (.npz).

Outputs per dataset:
  - evid_vecs : (K, 512) L2-normalized CLIP text embeddings of active ontology nodes
  - M_evid    : (C, K) binary class-to-node incidence matrix (inherited along hier + attr)
  - A_pos     : (K, K) symmetrically normalized positive adjacency (hier + attr, zero diagonal)
  - A_conf    : (K, K) symmetrically normalized confusion adjacency (conf edges, zero diagonal)
  - C_conf    : (C, C) binary symmetric class-level confusion matrix derived from conf edges
  - p_hw      : (K,) analytical class-agnostic sensor hardware observability prior in [0.10, 1.0]
  - r_mod     : (K,) modality routing prior in [0, 1] (0.85=spectral, 0.65=concept, 0.40=spatial)
  - T_etf     : (C, 512) Simplex ETF class prototypes
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SPECTRAL_BANDS_UM = {
    "VIS": (0.40, 0.70),
    "VNIR_RE": (0.65, 0.80),
    "NIR": (0.75, 1.00),
    "SWIR": (1.00, 2.50),
}
SPATIAL_SCALE_M = {
    "fine_texture": 2.0,
    "context_patch": 5.0,
}


def l2norm(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-8)).astype(np.float32)


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


def build_simplex_etf(num_classes: int, dim: int = 512, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((dim, num_classes)).astype(np.float64))
    etf_proj = np.eye(num_classes) - np.ones((num_classes, num_classes)) / num_classes
    return l2norm((np.sqrt(num_classes / (num_classes - 1.0)) * (Q @ etf_proj).T).astype(np.float32))


def sym_normalize_adj(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float32).copy()
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    return (inv_sqrt[:, None] * A * inv_sqrt[None, :]).astype(np.float32)


def compute_hw_observability(node: dict, sensor: dict) -> float:
    """Analytical sensor hardware observability prior p_hw in [0.10, 1.0]."""
    if "spectral_req" not in node:
        return 1.0
    wl_min = float(sensor["wl_min_um"])
    wl_max = float(sensor["wl_max_um"])
    gsd = float(sensor["gsd_m"])
    sreq = node["spectral_req"]
    treq = node["spatial_req"]

    if sreq in SPECTRAL_BANDS_UM:
        b_min, b_max = SPECTRAL_BANDS_UM[sreq]
        overlap = max(0.0, min(wl_max, b_max) - max(wl_min, b_min))
        p_spec = overlap / max(b_max - b_min, 1e-6)
    else:
        p_spec = 1.0
    if treq in SPATIAL_SCALE_M:
        p_spat = min(1.0, SPATIAL_SCALE_M[treq] / max(gsd, 1e-6))
    else:
        p_spat = 1.0
    return float(np.clip(p_spec * p_spat, 0.10, 1.0))


def compute_modality_routing(node: dict) -> float:
    """Physics-driven node modality type prior r_mod (0.85=spectral, 0.65=concept, 0.40=spatial)."""
    if "spatial_req" not in node:
        return 0.65
    return 0.85 if node["spatial_req"] == "pixel" else 0.40


def parse_rs_dikg(kg_json_path: Path, dataset: str) -> dict:
    with open(kg_json_path, "r", encoding="utf-8") as f:
        G = json.load(f)
    if dataset not in G["task_bindings"]:
        raise ValueError(f"Unknown dataset '{dataset}'. Available: {list(G['task_bindings'].keys())}")

    node_by_id = {n["id"]: n for n in G["concepts"]}
    node_by_id.update({n["id"]: n for n in G["mechanisms"]})

    hier_edges = [tuple(e) for e in G["edges"]["hier"]]
    attr_edges = [tuple(e) for e in G["edges"]["attr"]]
    conf_edges = [tuple(e) for e in G["edges"].get("conf", [])]

    parent_of = defaultdict(list)
    for ch, pa in hier_edges:
        parent_of[ch].append(pa)
    attr_of = defaultdict(list)
    for src, dst in attr_edges:
        attr_of[src].append(dst)

    binding = G["task_bindings"][dataset]
    sensor = binding["sensor_metadata"]
    cls_specs = binding["classes"]
    C = len(cls_specs)
    class_names = [c["name"] for c in cls_specs]

    cls_full_sets = []
    for c in cls_specs:
        seeds = list(c["concepts"])
        concepts_vis = set(seeds)
        stack = list(seeds)
        while stack:
            u = stack.pop()
            for pa in parent_of.get(u, []):
                if pa not in concepts_vis:
                    concepts_vis.add(pa)
                    stack.append(pa)
        mechs = set()
        for u in concepts_vis:
            for m in attr_of.get(u, []):
                mechs.add(m)
        cls_full_sets.append(sorted(concepts_vis | mechs))

    active_ids = sorted(set().union(*cls_full_sets))
    K = len(active_ids)
    nid_to_idx = {nid: i for i, nid in enumerate(active_ids)}

    M_evid = np.zeros((C, K), dtype=np.float32)
    for ci, nodes in enumerate(cls_full_sets):
        for nid in nodes:
            M_evid[ci, nid_to_idx[nid]] = 1.0
    assert np.all(M_evid.sum(axis=1) >= 2.0)

    A_pos_raw = np.zeros((K, K), dtype=np.float32)
    for u, v in hier_edges + attr_edges:
        if u in nid_to_idx and v in nid_to_idx:
            i, j = nid_to_idx[u], nid_to_idx[v]
            A_pos_raw[i, j] = 1.0
            A_pos_raw[j, i] = 1.0
    A_pos = sym_normalize_adj(A_pos_raw)
    assert float(A_pos.sum()) > 0.0

    A_conf_raw = np.zeros((K, K), dtype=np.float32)
    for u, v in conf_edges:
        if u in nid_to_idx and v in nid_to_idx:
            i, j = nid_to_idx[u], nid_to_idx[v]
            A_conf_raw[i, j] = 1.0
            A_conf_raw[j, i] = 1.0
    A_conf = sym_normalize_adj(A_conf_raw)

    # Derive class-level confusion matrix from non-shared confused node pairs
    C_conf = np.zeros((C, C), dtype=np.float32)
    for ci in range(C):
        for cj in range(ci + 1, C):
            only_i = (M_evid[ci] > 0.5) & (M_evid[cj] < 0.5)
            only_j = (M_evid[cj] > 0.5) & (M_evid[ci] < 0.5)
            if np.any(A_conf_raw[np.ix_(only_i, only_j)] > 0.5):
                C_conf[ci, cj] = 1.0
                C_conf[cj, ci] = 1.0

    p_hw = np.array([compute_hw_observability(node_by_id[nid], sensor) for nid in active_ids], dtype=np.float32)
    r_mod = np.array([compute_modality_routing(node_by_id[nid]) for nid in active_ids], dtype=np.float32)
    evid_texts = [node_by_id[nid]["text_en"] for nid in active_ids]
    class_texts = [f"remote sensing hyperspectral land cover class: {cn}" for cn in class_names]

    return {
        "dataset": dataset,
        "graph_version": G["version"],
        "sensor_metadata": sensor,
        "class_names": class_names,
        "short_names": list(binding["short_names"]),
        "no_water_idx": list(binding["no_water_idx"]),
        "class_texts": class_texts,
        "evid_ids": active_ids,
        "evid_texts": evid_texts,
        "M_evid": M_evid,
        "A_pos": A_pos,
        "A_conf": A_conf,
        "C_conf": C_conf,
        "p_hw": p_hw,
        "r_mod": r_mod,
    }


def encode_texts_clip(texts, clip_model: str = "ViT-B/32", device: str = "cpu") -> np.ndarray:
    import torch
    import clip

    model, _ = clip.load(clip_model, device=device)
    model.eval()
    tokens = clip.tokenize(texts, truncate=True).to(device)
    with torch.inference_mode():
        feats = model.encode_text(tokens).float().cpu().numpy()
    return l2norm(feats)


def encode_texts_mock(texts, dim: int = 512) -> np.ndarray:
    """Deterministic SHA-256 random unit vectors for offline smoke checks only."""
    vecs = []
    for t in texts:
        h = int(hashlib.sha256(t.encode("utf-8")).hexdigest()[:16], 16)
        rng = np.random.default_rng(h)
        vecs.append(rng.standard_normal(dim).astype(np.float32))
    return l2norm(np.stack(vecs, axis=0))


def compile_rs_dikg_to_npz(
    kg_json_path: Path,
    out_npz: Path,
    dataset: str,
    clip_model: str = "ViT-B/32",
    device: str = "cpu",
    mock_encoder: bool = False,
):
    parsed = parse_rs_dikg(kg_json_path, dataset=dataset)
    if mock_encoder:
        class_vecs = encode_texts_mock(parsed["class_texts"])
        evid_vecs = encode_texts_mock(parsed["evid_texts"])
        encoder_name = "mock_sha256_unit_test_only"
    else:
        class_vecs = encode_texts_clip(parsed["class_texts"], clip_model=clip_model, device=device)
        evid_vecs = encode_texts_clip(parsed["evid_texts"], clip_model=clip_model, device=device)
        encoder_name = f"openai_clip:{clip_model}"

    C, D = class_vecs.shape
    T_etf = build_simplex_etf(C, D, seed=2026)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        dataset=np.array(parsed["dataset"]),
        graph_version=np.array(parsed["graph_version"]),
        encoder_name=np.array(encoder_name),
        sensor_json=np.array(json.dumps(parsed["sensor_metadata"])),
        class_names=np.array(parsed["class_names"]),
        short_names=np.array(parsed["short_names"]),
        no_water_idx=np.array(parsed["no_water_idx"], dtype=np.int64),
        evid_ids=np.array(parsed["evid_ids"]),
        evid_texts=np.array(parsed["evid_texts"]),
        class_vecs=class_vecs,
        evid_vecs=evid_vecs,
        M_evid=parsed["M_evid"],
        A_pos=parsed["A_pos"],
        A_conf=parsed["A_conf"],
        C_conf=parsed["C_conf"],
        p_hw=parsed["p_hw"],
        r_mod=parsed["r_mod"],
        T_etf=T_etf,
    )
    n_conf_pairs = int(parsed["C_conf"].sum() // 2)
    print(
        f"[RS-DIKG COMPILED] {out_npz} | dataset={dataset} | encoder={encoder_name} | "
        f"C={C}, K={len(parsed['evid_ids'])}, conf_pairs={n_conf_pairs}, "
        f"row_deg={parsed['M_evid'].sum(1).astype(int).tolist()}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description="Compile RS-DIKG ontology graph to .npz tensors.")
    p.add_argument("--kg-json", type=Path, default=Path(__file__).resolve().parent / "rs_dikg.json")
    p.add_argument("--dataset", choices=["houston", "pavia", "hyrank"], required=True)
    p.add_argument("--out-npz", type=Path, required=True)
    p.add_argument("--clip-model", type=str, default="ViT-B/32")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--mock-encoder", action="store_true", help="Use deterministic random embeddings for offline smoke tests only.")
    args = p.parse_args()

    import torch
    dev = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    compile_rs_dikg_to_npz(
        args.kg_json,
        args.out_npz,
        dataset=args.dataset,
        clip_model=args.clip_model,
        device=dev,
        mock_encoder=args.mock_encoder,
    )


if __name__ == "__main__":
    main()
