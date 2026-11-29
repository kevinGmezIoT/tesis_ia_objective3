import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


MODEL_REGISTRY = {
    "gaitgl_scratch": {
        "kind": "gaitgl",
        "config_cycle": "src/configs/gaitgl_sgreid_scratch.yaml",
        "config_contiguous": "src/configs/gaitgl_sgreid_scratch_contiguous.yaml",
        "config_deepgaitv2": "src/configs/deepgaitv2_sgreid_scratch.yaml",
        "exp_name": "gaitgl_sgreid_scratch",
        "exp_name_deepgaitv2": "deepgaitv2_sgreid_scratch",
    },
    "gaitgl_gait3d_ft": {
        "kind": "gaitgl",
        "config_cycle": "src/configs/gaitgl_sgreid_ft.yaml",
        "config_contiguous": "src/configs/gaitgl_sgreid_ft_contiguous.yaml",
        "config_deepgaitv2": "src/configs/deepgaitv2_sgreid_ft.yaml",
        "exp_name": "gaitgl_gait3d_ft_sgreid",
        "exp_name_deepgaitv2": "deepgaitv2_gait3d_ft_sgreid",
    },
    "fusion_concat_mlp": {
        "kind": "multimodal",
        "config_cycle": "src/configs/multimodal_concat_mlp.yaml",
        "config_contiguous": "src/configs/multimodal_concat_mlp_contiguous.yaml",
        "config_deepgaitv2": "src/configs/multimodal_concat_mlp_deepgaitv2.yaml",
        "exp_name": "multimodal_concat_mlp_sgreid",
        "exp_name_deepgaitv2": "multimodal_concat_mlp_deepgaitv2",
    },
    "fusion_cross_attn": {
        "kind": "multimodal",
        "config_cycle": "src/configs/multimodal_cross_attn.yaml",
        "config_contiguous": "src/configs/multimodal_cross_attn_contiguous.yaml",
        "config_deepgaitv2": "src/configs/multimodal_cross_attn_deepgaitv2.yaml",
        "exp_name": "multimodal_cross_attn_sgreid",
        "exp_name_deepgaitv2": "multimodal_cross_attn_deepgaitv2",
    },
}


def resolve_exp_name(spec: dict, profile: str) -> str:
    if profile == "deepgaitv2" and "exp_name_deepgaitv2" in spec:
        return spec["exp_name_deepgaitv2"]
    return spec["exp_name"]


def run_cmd(cmd: list[str], env: dict[str, str], cwd: Path):
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, env=env, cwd=str(cwd), check=True)


def select_best_gait_ckpt(fold_out_root: Path, gait_source: str, profile: str = "cycle") -> Path:
    candidates = (
        ["gaitgl_gait3d_ft", "gaitgl_scratch"]
        if gait_source == "auto"
        else [gait_source]
    )
    best_ckpt = None
    best_val_map = -1.0
    for key in candidates:
        exp_dir = fold_out_root / resolve_exp_name(MODEL_REGISTRY[key], profile)
        ckpt = exp_dir / "checkpoints" / "best.pth"
        meta = exp_dir / "run_metadata.json"
        if not ckpt.is_file():
            continue
        val_map = 0.0
        if meta.is_file():
            with open(meta, "r", encoding="utf-8") as f:
                val_map = float(json.load(f).get("best_val_mAP", 0.0))
        if best_ckpt is None or val_map > best_val_map:
            best_ckpt = ckpt
            best_val_map = val_map
    if best_ckpt is None:
        raise FileNotFoundError(
            f"No gait best.pth checkpoint found in {fold_out_root} for gait_source='{gait_source}' (profile={profile})"
        )
    print(f"[Fusion dependency] Selected gait checkpoint: {best_ckpt} (val_mAP={best_val_map:.4f})")
    return best_ckpt


def main():
    parser = argparse.ArgumentParser(description="Run 5-fold open-set OE3 experiments (GaitGL + Multimodal Teacher).")
    parser.add_argument(
        "--profile",
        type=str,
        default="cycle",
        choices=["cycle", "contiguous", "deepgaitv2"],
        help=(
            "Execution profile: 'cycle' (original 16f GaitGL), 'contiguous' (consecutive runs GaitGL + frozen ViT), "
            "or 'deepgaitv2' (OpenGait DeepGaitV2-P3D on 16f clips + tracklets + frozen ViT + causal ablation)."
        ),
    )
    parser.add_argument("--data-root", type=str, default="D:/tesis_dev/result1/dataset/output")
    parser.add_argument("--sil-cache-dir", type=str, default="processed/silhouettes_64x44")
    parser.add_argument("--splits-dir", type=str, default="processed/splits_5fold")
    parser.add_argument("--output-root", type=str, default=None)
    parser.add_argument(
        "--oe2-root",
        type=str,
        default=None,
        help="Path to OE2 5-fold output root containing fold_{k}/vit_small_sgreid/checkpoints/best.pth",
    )
    parser.add_argument("--oe2-exp-name", type=str, default="vit_small_sgreid")
    parser.add_argument("--gait3d-pkl-dir", type=str, default=None, help="Path to Gait3D-sils-64-44-pkl")
    parser.add_argument("--gait3d-json", type=str, default=None, help="Path to Gait3D.json")
    parser.add_argument(
        "--gait3d-ckpt",
        type=str,
        default=None,
    )
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gaitgl_scratch", "gaitgl_gait3d_ft", "fusion_concat_mlp", "fusion_cross_attn"],
        choices=list(MODEL_REGISTRY.keys()),
    )
    parser.add_argument(
        "--gait-source",
        type=str,
        default="auto",
        choices=["auto", "gaitgl_gait3d_ft", "gaitgl_scratch"],
        help="Which GaitGL checkpoint feeds the multimodal fusion per fold ('auto' picks higher val_mAP).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override for fold runs.")
    parser.add_argument("--gait3d-epochs", type=int, default=None, help="Optional epoch override for Gait3D pretrain.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-cache", action="store_true", help="Skip automatic silhouette 64x44 alignment cache build.")
    parser.add_argument("--save-embeddings", action="store_true", help="Also save test embeddings_*.npz.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    default_out_map = {
        "cycle": "outputs/oe3_sgreid_5fold",
        "contiguous": "outputs/oe3_contiguous_5fold",
        "deepgaitv2": "outputs/oe3_deepgaitv2_5fold",
    }
    default_g3d_map = {
        "cycle": "outputs/gait3d_pretrain/gaitgl_gait3d_512/checkpoints/best.pth",
        "contiguous": "outputs/gait3d_pretrain/gaitgl_gait3d_512/checkpoints/best.pth",
        "deepgaitv2": "outputs/gait3d_pretrain/deepgaitv2_p3d_gait3d_512/checkpoints/best.pth",
    }
    raw_out = args.output_root or default_out_map[args.profile]
    raw_g3d = args.gait3d_ckpt or default_g3d_map[args.profile]
    splits_dir = Path(args.splits_dir) if Path(args.splits_dir).is_absolute() else repo_root / args.splits_dir
    sil_cache_dir = Path(args.sil_cache_dir) if Path(args.sil_cache_dir).is_absolute() else repo_root / args.sil_cache_dir
    output_root = Path(raw_out) if Path(raw_out).is_absolute() else repo_root / raw_out
    gait3d_ckpt = Path(raw_g3d) if Path(raw_g3d).is_absolute() else repo_root / raw_g3d
    output_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    src_dir = str(repo_root / "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    py = sys.executable

    need_fusion = any(MODEL_REGISTRY[m]["kind"] == "multimodal" for m in args.models)
    if (need_fusion or args.profile in ("contiguous", "deepgaitv2")) and not args.eval_only and not args.oe2_root:
        raise ValueError("--oe2-root is required when running multimodal fusion models or --profile contiguous/deepgaitv2.")

    # Step 1: Ensure 64x44 aligned silhouette cache exists
    if not args.skip_cache and not (sil_cache_dir / "alignment_summary.json").is_file():
        fold0_csv = splits_dir / f"fold_{args.folds[0]}.csv"
        run_cmd(
            [
                py,
                "src/preprocess/align_silhouettes.py",
                "--index-csv",
                str(fold0_csv),
                "--data-root",
                args.data_root,
                "--output-dir",
                str(sil_cache_dir),
            ],
            env=env,
            cwd=repo_root,
        )

    # Step 2: Ensure Gait3D pretrained checkpoint exists if requested
    if "gaitgl_gait3d_ft" in args.models and not gait3d_ckpt.is_file() and not args.eval_only:
        if not args.gait3d_pkl_dir or not args.gait3d_json:
            raise FileNotFoundError(
                f"Gait3D checkpoint not found at {gait3d_ckpt}. Provide --gait3d-pkl-dir and --gait3d-json "
                "to pretrain on Gait3D first."
            )
        g3d_cfg = (
            "src/configs/deepgaitv2_gait3d_pretrain.yaml"
            if args.profile == "deepgaitv2"
            else "src/configs/gaitgl_gait3d_pretrain.yaml"
        )
        cmd_g3d = [
            py,
            "src/train_gait3d.py",
            "--config",
            g3d_cfg,
            "--pkl-root",
            args.gait3d_pkl_dir,
            "--split-json",
            args.gait3d_json,
            "--output-root",
            str(gait3d_ckpt.parent.parent.parent),
            "--exp-name",
            gait3d_ckpt.parent.parent.name,
            "--seed",
            str(args.seed),
        ]
        if args.gait3d_epochs is not None:
            cmd_g3d.extend(["--epochs", str(args.gait3d_epochs)])
        run_cmd(cmd_g3d, env=env, cwd=repo_root)

    # Step 3: Execute 5-fold open-set protocol
    ordered_models = [m for m in args.models if MODEL_REGISTRY[m]["kind"] == "gaitgl"] + [
        m for m in args.models if MODEL_REGISTRY[m]["kind"] == "multimodal"
    ]

    for k in args.folds:
        fold_csv = splits_dir / f"fold_{k}.csv"
        if not fold_csv.is_file():
            raise FileNotFoundError(f"Missing fold CSV: {fold_csv}")

        fold_out_root = output_root / f"fold_{k}"
        fold_out_root.mkdir(parents=True, exist_ok=True)
        print(f"\n==================== OE3 FOLD {k} ({args.profile}) ====================")

        if args.profile in ("contiguous", "deepgaitv2") and args.oe2_root:
            oe2_exp = f"oe2_{args.oe2_exp_name}"
            oe2_out_dir = fold_out_root / oe2_exp
            oe2_eval_json = oe2_out_dir / "categorized_eval_oe2_visual.json"
            if not oe2_eval_json.is_file() or args.force:
                oe2_ckpt = Path(args.oe2_root) / f"fold_{k}" / args.oe2_exp_name / "checkpoints" / "best.pth"
                if not oe2_ckpt.is_file():
                    raise FileNotFoundError(f"[Fold {k}] Missing OE2 checkpoint: {oe2_ckpt}")
                is_contig = args.profile == "contiguous"
                oe2_cmd = [
                    py,
                    "src/evaluate_oe3.py",
                    "--config",
                    "src/configs/multimodal_cross_attn_contiguous.yaml" if is_contig else "src/configs/multimodal_cross_attn_deepgaitv2.yaml",
                    "--checkpoint",
                    str(oe2_ckpt),
                    "--mode",
                    "oe2_visual",
                    "--input-csv",
                    str(fold_csv),
                    "--data-root",
                    args.data_root,
                    "--sil-cache-dir",
                    str(sil_cache_dir),
                    "--exp-name",
                    oe2_exp,
                    "--split",
                    "test",
                    "--output-dir",
                    str(oe2_out_dir),
                    "--grouping-mode",
                    "contiguous_run" if is_contig else "cycle",
                    "--sequence-len",
                    "30" if is_contig else "16",
                    "--rgb-sequence-len",
                    "16",
                    "--save-embeddings",
                ]
                if is_contig:
                    oe2_cmd.append("--eval-full-run")
                run_cmd(oe2_cmd, env=env, cwd=repo_root)

        cfg_key = f"config_{args.profile}"
        for m_key in ordered_models:
            spec = MODEL_REGISTRY[m_key]
            spec_config = spec[cfg_key]
            kind = spec["kind"]
            exp_name = resolve_exp_name(spec, args.profile)
            exp_dir = fold_out_root / exp_name
            ckpt_path = exp_dir / "checkpoints" / "best.pth"
            eval_json = exp_dir / f"categorized_eval_{kind}.json"

            if eval_json.is_file() and not args.force:
                print(f"[Fold {k} | {m_key}] Already evaluated ({eval_json}); skipping.")
                continue

            if not args.eval_only:
                if ckpt_path.is_file() and not args.force:
                    print(f"[Fold {k} | {m_key}] Found checkpoint ({ckpt_path}); skipping training.")
                elif kind == "gaitgl":
                    train_cmd = [
                        py,
                        "src/train_gaitgl.py",
                        "--config",
                        spec_config,
                        "--index-csv",
                        str(fold_csv),
                        "--data-root",
                        args.data_root,
                        "--sil-cache-dir",
                        str(sil_cache_dir),
                        "--output-root",
                        str(fold_out_root),
                        "--exp-name",
                        exp_name,
                        "--seed",
                        str(args.seed),
                    ]
                    if m_key == "gaitgl_gait3d_ft":
                        train_cmd.extend(["--pretrained-ckpt", str(gait3d_ckpt)])
                    if args.epochs is not None:
                        train_cmd.extend(["--epochs", str(args.epochs)])
                    run_cmd(train_cmd, env=env, cwd=repo_root)
                else:
                    oe2_ckpt = Path(args.oe2_root) / f"fold_{k}" / args.oe2_exp_name / "checkpoints" / "best.pth"
                    if not oe2_ckpt.is_file():
                        raise FileNotFoundError(f"[Fold {k}] Missing OE2 ViT checkpoint: {oe2_ckpt}")
                    gait_ckpt = select_best_gait_ckpt(fold_out_root, args.gait_source, profile=args.profile)
                    train_cmd = [
                        py,
                        "src/train_multimodal.py",
                        "--config",
                        spec_config,
                        "--index-csv",
                        str(fold_csv),
                        "--data-root",
                        args.data_root,
                        "--sil-cache-dir",
                        str(sil_cache_dir),
                        "--oe2-ckpt",
                        str(oe2_ckpt),
                        "--gait-ckpt",
                        str(gait_ckpt),
                        "--output-root",
                        str(fold_out_root),
                        "--exp-name",
                        exp_name,
                        "--seed",
                        str(args.seed),
                    ]
                    if args.epochs is not None:
                        train_cmd.extend(["--epochs", str(args.epochs)])
                    run_cmd(train_cmd, env=env, cwd=repo_root)

            if not ckpt_path.is_file():
                raise FileNotFoundError(f"[Fold {k} | {m_key}] Missing checkpoint: {ckpt_path}")

            eval_cmd = [
                py,
                "src/evaluate_oe3.py",
                "--config",
                spec_config,
                "--checkpoint",
                str(ckpt_path),
                "--mode",
                kind,
                "--input-csv",
                str(fold_csv),
                "--data-root",
                args.data_root,
                "--sil-cache-dir",
                str(sil_cache_dir),
                "--exp-name",
                exp_name,
                "--split",
                "test",
                "--output-dir",
                str(exp_dir),
            ]
            if args.save_embeddings or args.profile in ("contiguous", "deepgaitv2"):
                eval_cmd.append("--save-embeddings")
            if args.profile in ("contiguous", "deepgaitv2") and kind == "multimodal":
                eval_cmd.append("--run-causal-ablation")
            run_cmd(eval_cmd, env=env, cwd=repo_root)

    agg_cmd = [py, "src/aggregate_5fold.py", "--exp-root", str(output_root)]
    if args.oe2_root and args.profile == "cycle":
        agg_cmd.extend(["--oe2-root", args.oe2_root, "--oe2-baseline-key", args.oe2_exp_name])
    run_cmd(agg_cmd, env=env, cwd=repo_root)

    if args.profile in ("contiguous", "deepgaitv2"):
        trk_cmd = [
            py,
            "src/evaluate_tracklet_5fold.py",
            "--exp-root",
            str(output_root),
            "--splits-dir",
            str(splits_dir),
            "--oe2-exp-name",
            args.oe2_exp_name,
        ]
        run_cmd(trk_cmd, env=env, cwd=repo_root)


if __name__ == "__main__":
    main()
