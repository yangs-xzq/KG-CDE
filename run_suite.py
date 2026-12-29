"""Run KG-CDE RS-DIKG compilation, multi-seed source-only training, and target evaluation."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from train import DATASET_RECIPES

HERE = Path(__file__).resolve().parent


def run_cmd(cmd, label: str):
    env = os.environ.copy()
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    print(f"[{label}] {' '.join(str(c) for c in cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({label}) with exit code {proc.returncode}")


def main():
    p = argparse.ArgumentParser(description="Run full KG-CDE pipeline for a cross-scene HSI dataset.")
    p.add_argument("--dataset", choices=["houston", "pavia", "hyrank"], required=True)
    p.add_argument("--source-image", type=Path, required=True)
    p.add_argument("--source-label", type=Path, required=True)
    p.add_argument("--target-image", type=Path, required=True)
    p.add_argument("--target-label", type=Path, required=True)
    p.add_argument("--exp-root", type=Path, default=None)
    p.add_argument("--eval-dir", type=Path, default=None)
    p.add_argument("--kg-npz", type=Path, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--patch-size", type=int, default=13)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--eval-batch-size", type=int, default=4096)
    p.add_argument("--clip-model", type=str, default="ViT-B/32")
    p.add_argument("--strict-det", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--skip-compile", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    recipe = DATASET_RECIPES[args.dataset]
    seeds = args.seeds if args.seeds is not None else list(recipe["default_seeds"])
    exp_root = args.exp_root or (HERE / "outputs" / args.dataset / "runs")
    eval_dir = args.eval_dir or (HERE / "outputs" / args.dataset / "eval")
    kg_npz = args.kg_npz or (HERE / "outputs" / args.dataset / f"rs_dikg_{args.dataset}.npz")

    if (not args.skip_compile) and (not args.eval_only):
        compile_cmd = [
            sys.executable, str(HERE / "compile_rs_dikg.py"),
            "--kg-json", str(HERE / "rs_dikg.json"),
            "--dataset", args.dataset,
            "--out-npz", str(kg_npz),
            "--clip-model", args.clip_model,
            "--device", args.device,
        ]
        if args.smoke:
            compile_cmd.append("--mock-encoder")
        run_cmd(compile_cmd, f"COMPILE:{args.dataset}")

    if not args.eval_only:
        for seed in seeds:
            out_dir = exp_root / f"seed_{seed}"
            if (out_dir / "model.pt").exists() and (not args.overwrite):
                print(f"[SKIP] {out_dir} already exists", flush=True)
                continue
            cmd = [
                sys.executable, str(HERE / "train.py"),
                "--dataset", args.dataset,
                "--seed", str(seed),
                "--source-image", str(args.source_image),
                "--source-label", str(args.source_label),
                "--kg-npz", str(kg_npz),
                "--out", str(out_dir),
                "--patch-size", str(args.patch_size),
                "--device", args.device,
            ]
            if args.epochs is not None:
                cmd += ["--epochs", str(args.epochs)]
            if args.batch_size is not None:
                cmd += ["--batch-size", str(args.batch_size)]
            if args.strict_det:
                cmd.append("--strict-det")
            if args.overwrite:
                cmd.append("--overwrite")
            if args.smoke:
                cmd.append("--smoke")
            run_cmd(cmd, f"TRAIN:{args.dataset}/s{seed}")

    eval_cmd = [
        sys.executable, str(HERE / "evaluate_target.py"),
        "--dataset", args.dataset,
        "--exp-root", str(exp_root),
        "--target-image", str(args.target_image),
        "--target-label", str(args.target_label),
        "--kg-npz", str(kg_npz),
        "--out-dir", str(eval_dir),
        "--device", args.device,
        "--batch-size", str(args.eval_batch_size),
    ]
    run_cmd(eval_cmd, f"EVAL:{args.dataset}")


if __name__ == "__main__":
    main()
