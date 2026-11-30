import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.gait_dataset import SGREIDGaitDataset, normalize_sgreid_dataframe
from data.multimodal_dataset import MultimodalSGREIDDataset
from evaluate_oe3 import _make_cross_pid_perm, compute_subset_metrics
from models.gait_factory import build_gait_model
from models.visual_adapter import ViTVisualAdapter
from utils.amp_compat import resolve_device
from utils.reid_metrics import parse_cam_ids


def _l2_normalize_np(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)


def fuse_product_embeddings(
    e_vis: np.ndarray | torch.Tensor,
    e_gait: np.ndarray | torch.Tensor,
    w_gait: float,
) -> torch.Tensor:
    """
    Exact product-space / score-level cosine fusion:
        e(w) = [sqrt(1 - w) * e_vis, sqrt(w) * e_gait]
    When ||e_vis||_2 = ||e_gait||_2 = 1, ||e(w)||_2 = 1 and:
        <e_i(w), e_j(w)> = (1 - w) * <e_vis_i, e_vis_j> + w * <e_gait_i, e_gait_j>.
    """
    w = float(np.clip(w_gait, 0.0, 1.0))
    ev = e_vis.detach().cpu().numpy() if isinstance(e_vis, torch.Tensor) else np.asarray(e_vis, dtype=np.float32)
    eg = e_gait.detach().cpu().numpy() if isinstance(e_gait, torch.Tensor) else np.asarray(e_gait, dtype=np.float32)
    ev = _l2_normalize_np(ev)
    eg = _l2_normalize_np(eg)
    fused = np.concatenate([np.sqrt(1.0 - w) * ev, np.sqrt(w) * eg], axis=1).astype(np.float32)
    return F.normalize(torch.from_numpy(fused), p=2, dim=-1)


def _compute_macro_map(per_query_ap: np.ndarray, valid_indices: np.ndarray, pids: list[int]) -> tuple[float, dict[str, dict]]:
    per_pid_raw = defaultdict(list)
    for qi, ap_val in zip(valid_indices, per_query_ap):
        per_pid_raw[int(pids[int(qi)])].append(float(ap_val))
    per_pid_ap = {
        str(pid): {"ap": float(np.mean(vals)), "n_queries": int(len(vals))}
        for pid, vals in sorted(per_pid_raw.items())
    }
    macro = float(np.mean([v["ap"] for v in per_pid_ap.values()])) if per_pid_ap else 0.0
    return macro, per_pid_ap


def calibrate_weight_on_val(
    ev_val: np.ndarray,
    eg_val: np.ndarray,
    pids_val: list[int],
    camids_val: list[int],
    w_grid: list[float],
    calib_metric: str = "mAP_micro",
) -> tuple[float, list[dict]]:
    """
    Strictly select w_gait on the fold's validation split (zero test leakage).
    Tie-breaks toward smaller w_gait for parsimony.
    """
    grid_records = []
    best_w = float(w_grid[0])
    best_score = -1.0

    for w in sorted(float(x) for x in w_grid):
        feats = fuse_product_embeddings(ev_val, eg_val, w)
        ov, pq_ap, vq_idx = compute_subset_metrics(
            feats, pids_val, camids_val, feats, pids_val, camids_val, return_per_query=True
        )
        macro_map, _ = _compute_macro_map(pq_ap, vq_idx, pids_val)
        rec = {
            "w_gait": round(float(w), 6),
            "mAP_micro": float(ov["mAP"]),
            "mAP_macro": float(macro_map),
            "rank1": float(ov["rank1"]),
            "rank5": float(ov["rank5"]),
        }
        grid_records.append(rec)
        score = rec[calib_metric]
        if score > best_score + 1e-12:
            best_score = score
            best_w = float(w)

    return best_w, grid_records


def _save_embeddings_npz(
    out_path: Path,
    embeddings: np.ndarray,
    pids: list[int],
    camids: list[int],
    seq_ids: list[str],
    trk_keys: list[str],
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        embeddings=np.asarray(embeddings, dtype=np.float32),
        person_id=np.asarray(pids, dtype=np.int64),
        cam_id=np.asarray(camids, dtype=np.int64),
        sequence_id=np.array([str(s) for s in seq_ids]),
        tracklet_key=np.array([str(t) for t in trk_keys]),
    )


def extract_oe2_embeddings(
    fold_csv: Path,
    oe2_ckpt: Path,
    data_root: str,
    sil_cache_dir: str | None,
    split: str,
    out_npz: Path,
    device: torch.device,
    sequence_len: int = 16,
    vit_backbone: str = "vit_small_patch16_224",
    num_workers: int = 4,
) -> Path:
    ds = MultimodalSGREIDDataset(
        index_csv=str(fold_csv),
        data_root=data_root,
        sil_cache_dir=sil_cache_dir,
        split=split,
        sequence_len=sequence_len,
        rgb_sequence_len=sequence_len,
        image_size=(256, 128),
        is_train=False,
        color_jitter=False,
        return_metadata=True,
        grouping_mode="cycle",
    )
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=num_workers)
    model = ViTVisualAdapter(
        backbone_name=vit_backbone,
        pretrained=False,
        embed_dim=512,
        num_classes=0,
        dropout=0.1,
        img_size=(256, 128),
    )
    model.load_oe2_checkpoint(str(oe2_ckpt), map_location=device)
    model = model.to(device).eval()

    all_embs, all_pids, all_cams, all_sids, all_trks = [], [], [], [], []
    with torch.no_grad():
        for rgb, _, _, meta in tqdm(loader, desc=f"[OE2 {split} {fold_csv.stem}]"):
            emb = model.forward_sequence(rgb.to(device))["e_visual"]
            all_embs.append(emb.cpu().numpy())
            all_pids.extend([int(p) for p in meta["person_id"]])
            all_cams.extend(parse_cam_ids(meta["cam_id"]))
            all_sids.extend([str(s) for s in meta["sequence_id"]])
            all_trks.extend([str(t) for t in meta.get("tracklet_key", [""] * len(meta["sequence_id"]))])

    _save_embeddings_npz(out_npz, np.concatenate(all_embs, axis=0), all_pids, all_cams, all_sids, all_trks)
    print(f"Saved OE2 {split} embeddings -> {out_npz} ({len(all_sids)} seqs)")
    return out_npz


def extract_gait_embeddings(
    fold_csv: Path,
    gait_ckpt: Path,
    data_root: str,
    sil_cache_dir: str | None,
    split: str,
    out_npz: Path,
    device: torch.device,
    sequence_len: int = 16,
    num_workers: int = 4,
) -> Path:
    ds = SGREIDGaitDataset(
        index_csv=str(fold_csv),
        data_root=data_root,
        sil_cache_dir=sil_cache_dir,
        split=split,
        sequence_len=sequence_len,
        is_train=False,
        exclude_unreliable=False,
        return_metadata=True,
        grouping_mode="cycle",
    )
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=num_workers)
    ckpt = torch.load(str(gait_ckpt), map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    gait_arch = str(ckpt.get("gait_arch", "gaitgl"))
    model = build_gait_model(
        gait_arch=gait_arch,
        part_dim=int(ckpt.get("part_dim", 256)),
        embed_dim=int(ckpt.get("embed_dim", 512)),
        num_classes=int(ckpt.get("num_classes", 0)),
        use_bn3d=True,
        dropout=0.1,
        layers=tuple(ckpt.get("layers", [1, 4, 4, 1])),
        channels=tuple(ckpt.get("channels", [64, 128, 256, 512])),
        cosine_scale=float(ckpt.get("cosine_scale", 16.0)),
    )
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()

    all_embs, all_pids, all_cams, all_sids, all_trks = [], [], [], [], []
    with torch.no_grad():
        for sil, _, meta in tqdm(loader, desc=f"[Gait {split} {fold_csv.stem}]"):
            emb = model(sil.to(device), return_all=False)
            all_embs.append(emb.cpu().numpy())
            all_pids.extend([int(p) for p in meta["person_id"]])
            all_cams.extend(parse_cam_ids(meta["cam_id"]))
            all_sids.extend([str(s) for s in meta["sequence_id"]])
            all_trks.extend([str(t) for t in meta.get("tracklet_key", [""] * len(meta["sequence_id"]))])

    _save_embeddings_npz(out_npz, np.concatenate(all_embs, axis=0), all_pids, all_cams, all_sids, all_trks)
    print(f"Saved Gait ({gait_arch}) {split} embeddings -> {out_npz} ({len(all_sids)} seqs)")
    return out_npz


def _load_aligned_pair(vis_npz: Path, gait_npz: Path):
    v = np.load(vis_npz)
    g = np.load(gait_npz)
    v_sids = [str(x) for x in v["sequence_id"].tolist()]
    g_sids = [str(x) for x in g["sequence_id"].tolist()]

    if v_sids != g_sids:
        g_idx_map = {s: i for i, s in enumerate(g_sids)}
        missing = [s for s in v_sids if s not in g_idx_map]
        if missing:
            raise ValueError(f"Sequence mismatch between {vis_npz} and {gait_npz}: missing {len(missing)} seqs")
        order = np.asarray([g_idx_map[s] for s in v_sids], dtype=np.int64)
        eg = g["embeddings"][order]
        g_pids = g["person_id"][order]
        g_cams = g["cam_id"][order]
    else:
        eg = g["embeddings"]
        g_pids = g["person_id"]
        g_cams = g["cam_id"]

    if not np.array_equal(v["person_id"], g_pids) or not np.array_equal(v["cam_id"], g_cams):
        raise ValueError(f"PID/cam alignment mismatch between {vis_npz} and {gait_npz}")

    ev = _l2_normalize_np(v["embeddings"])
    eg = _l2_normalize_np(eg)
    pids = [int(x) for x in v["person_id"].tolist()]
    camids = [int(x) for x in v["cam_id"].tolist()]
    trks = [str(x) for x in v["tracklet_key"].tolist()] if "tracklet_key" in v else [""] * len(v_sids)
    return ev, eg, pids, camids, v_sids, trks


def _read_eval_meta(exp_dir: Path) -> tuple[int, float, str]:
    eval_files = sorted(exp_dir.glob("categorized_eval_*.json"))
    if not eval_files:
        return 0, 0.0, ""
    with open(eval_files[0], "r", encoding="utf-8") as f:
        d = json.load(f)
    return int(d.get("num_params", 0)), float(d.get("avg_latency_ms_per_seq", 0.0)), str(d.get("backbone", ""))


def evaluate_late_fusion_fold(
    ev_test: np.ndarray,
    eg_test: np.ndarray,
    pids: list[int],
    camids: list[int],
    seq_ids: list[str],
    trk_keys: list[str],
    fold_csv: Path,
    w_star: float,
    val_grid: list[dict] | None,
    calib_metric: str,
    ambiguous_pairs_csv: str | None,
    out_dir: Path,
    exp_name: str,
    backbone_label: str,
    num_params: int,
    avg_latency_ms: float,
) -> dict:
    df_test = normalize_sgreid_dataframe(pd.read_csv(fold_csv), split="test")
    row_by_sid = {str(r["sequence_id"]): r for _, r in df_test.iterrows()}

    all_illum, all_occl, all_silq = [], [], []
    for sid in seq_ids:
        r = row_by_sid.get(sid)
        if r is None:
            all_illum.append("unknown")
            all_occl.append("unknown")
            all_silq.append("unknown")
        else:
            all_illum.append(str(r.get("illum_label", "unknown")))
            all_occl.append(str(r.get("occlusion_label", "unknown")))
            all_silq.append(str(r.get("sil_quality_label", "unknown")))

    all_features = fuse_product_embeddings(ev_test, eg_test, w_star)
    overall_metrics, per_query_ap, valid_q_indices = compute_subset_metrics(
        all_features, pids, camids, all_features, pids, camids, return_per_query=True
    )
    macro_map, per_pid_ap = _compute_macro_map(per_query_ap, valid_q_indices, pids)
    overall_metrics["macro_mAP"] = macro_map

    def get_cat_metrics(labels):
        res = {"OVERALL": overall_metrics}
        for cat in sorted(set(labels)):
            mask = np.array([lbl == cat for lbl in labels])
            if not np.any(mask):
                continue
            q_feat = all_features[mask]
            q_pids = [pids[i] for i, m in enumerate(mask) if m]
            q_camids = [camids[i] for i, m in enumerate(mask) if m]
            res[cat] = compute_subset_metrics(q_feat, q_pids, q_camids, all_features, pids, camids)
        return res

    illum_metrics = get_cat_metrics(all_illum)
    occl_metrics = get_cat_metrics(all_occl)
    silq_metrics = get_cat_metrics(all_silq)

    cross_metrics = {}
    for va in sorted(set(all_illum)):
        cross_metrics[va] = {}
        for vb in sorted(set(all_occl)):
            mask = np.array([(a == va and b == vb) for a, b in zip(all_illum, all_occl)])
            if not np.any(mask):
                cross_metrics[va][vb] = "N/A"
                continue
            q_feat = all_features[mask]
            q_pids = [pids[i] for i, m in enumerate(mask) if m]
            q_camids = [camids[i] for i, m in enumerate(mask) if m]
            cross_metrics[va][vb] = compute_subset_metrics(q_feat, q_pids, q_camids, all_features, pids, camids)

    ambiguous_eval = {}
    amb_df = None
    if ambiguous_pairs_csv and os.path.exists(ambiguous_pairs_csv):
        amb_df = pd.read_csv(ambiguous_pairs_csv)
        test_pid_set = set(pids)
        both_pairs = amb_df[
            amb_df["person_global_id_x"].isin(test_pid_set) & amb_df["person_global_id_y"].isin(test_pid_set)
        ]
        any_pairs = amb_df[
            amb_df["person_global_id_x"].isin(test_pid_set) | amb_df["person_global_id_y"].isin(test_pid_set)
        ]
        amb_pids_both = sorted(set(both_pairs["person_global_id_x"].tolist() + both_pairs["person_global_id_y"].tolist()))
        amb_pids_any = sorted(
            (set(any_pairs["person_global_id_x"].tolist() + any_pairs["person_global_id_y"].tolist())) & test_pid_set
        )
        ambiguous_eval["num_pairs_both_in_test"] = int(len(both_pairs))
        ambiguous_eval["pids_both_in_test"] = amb_pids_both
        ambiguous_eval["num_pairs_any_in_test"] = int(len(any_pairs))
        ambiguous_eval["pids_any_in_test"] = amb_pids_any

        if len(amb_pids_both) >= 2:
            mask_both = np.array([p in amb_pids_both for p in pids])
            q_feat = all_features[mask_both]
            q_pids = [pids[i] for i, m in enumerate(mask_both) if m]
            q_camids = [camids[i] for i, m in enumerate(mask_both) if m]
            ambiguous_eval["subset_both_in_test_vs_full_gallery"] = compute_subset_metrics(
                q_feat, q_pids, q_camids, all_features, pids, camids
            )
            ambiguous_eval["subset_both_in_test_only"] = compute_subset_metrics(
                q_feat, q_pids, q_camids, q_feat, q_pids, q_camids
            )

            partner_map = defaultdict(set)
            for _, row_p in both_pairs.iterrows():
                px, py = int(row_p["person_global_id_x"]), int(row_p["person_global_id_y"])
                partner_map[px].add(py)
                partner_map[py].add(px)

            distmat = torch.cdist(all_features, all_features).cpu().numpy()
            pids_arr = np.asarray(pids)
            camids_arr = np.asarray(camids)
            total_pq, rank1_err, partner_conf = 0, 0, 0
            for i in range(len(pids)):
                q_pid = int(pids[i])
                if q_pid not in partner_map:
                    continue
                keep = ~((pids_arr == q_pid) & (camids_arr == camids[i]))
                if not np.any(pids_arr[keep] == q_pid):
                    continue
                valid_gal = np.flatnonzero(keep)
                best_idx = valid_gal[int(np.argmin(distmat[i, valid_gal]))]
                pred_pid = int(pids[best_idx])
                total_pq += 1
                if pred_pid != q_pid:
                    rank1_err += 1
                    if pred_pid in partner_map[q_pid]:
                        partner_conf += 1

            ambiguous_eval["ambiguous_partner_rank1_confusion"] = {
                "total_queries": int(total_pq),
                "rank1_errors": int(rank1_err),
                "partner_rank1_confusions": int(partner_conf),
                "partner_confusion_rate_over_queries": float(partner_conf / total_pq) if total_pq > 0 else 0.0,
                "partner_confusion_share_of_errors": float(partner_conf / rank1_err) if rank1_err > 0 else None,
            }

        if len(amb_pids_any) >= 2:
            mask_any = np.array([p in amb_pids_any for p in pids])
            q_feat = all_features[mask_any]
            q_pids = [pids[i] for i, m in enumerate(mask_any) if m]
            q_camids = [camids[i] for i, m in enumerate(mask_any) if m]
            ambiguous_eval["subset_any_in_test_vs_full_gallery"] = compute_subset_metrics(
                q_feat, q_pids, q_camids, all_features, pids, camids
            )

    # Causal ablation: full vs visual_branch_only / zero_gait / shuffled_gait
    perm = _make_cross_pid_perm(pids, seed=42)
    vis_only_feats = F.normalize(torch.from_numpy(ev_test), p=2, dim=-1)
    zero_gait_feats = fuse_product_embeddings(ev_test, eg_test, 0.0)
    shuf_gait_feats = fuse_product_embeddings(ev_test, eg_test[perm], w_star)

    def _eval_variant(vfeats: torch.Tensor) -> dict:
        ov_v, pq_v, vq_v = compute_subset_metrics(vfeats, pids, camids, vfeats, pids, camids, return_per_query=True)
        macro_v, pid_dict_v = _compute_macro_map(pq_v, vq_v, pids)
        ov_v["macro_mAP"] = macro_v
        pid_ap_v = {p_str: info["ap"] for p_str, info in pid_dict_v.items()}
        amb_v = {}
        if amb_df is not None:
            tp_set = set(pids)
            bp_v = amb_df[amb_df["person_global_id_x"].isin(tp_set) & amb_df["person_global_id_y"].isin(tp_set)]
            apids_v = sorted(set(bp_v["person_global_id_x"].tolist() + bp_v["person_global_id_y"].tolist()))
            if len(apids_v) >= 2:
                mb_v = np.array([p in apids_v for p in pids])
                amb_sub = compute_subset_metrics(
                    vfeats[mb_v],
                    [pids[i] for i, m in enumerate(mb_v) if m],
                    [camids[i] for i, m in enumerate(mb_v) if m],
                    vfeats,
                    pids,
                    camids,
                )
                amb_v["mAP"] = float(amb_sub["mAP"])
                amb_v["rank1"] = float(amb_sub["rank1"])
        return {"overall": ov_v, "ambiguous": amb_v, "per_pid_ap": pid_ap_v}

    causal_ablation = {
        "full": _eval_variant(all_features),
        "visual_branch_only": _eval_variant(vis_only_feats),
        "zero_gait": _eval_variant(zero_gait_feats),
        "shuffled_gait": _eval_variant(shuf_gait_feats),
    }

    gate_stats = {
        "gate_mean": float(w_star),
        "gate_std": 0.0,
        "gate_confiable": float(w_star),
        "gate_no_confiable": float(w_star),
        "calib_metric": calib_metric,
        "val_grid": val_grid or [],
    }

    final_results = {
        "experiment_name": exp_name,
        "arch": "multimodal_late_fusion",
        "backbone": backbone_label,
        "grouping_mode": "cycle",
        "split": "test",
        "embed_dim": int(all_features.shape[1]),
        "num_params": int(num_params),
        "avg_latency_ms_per_seq": round(float(avg_latency_ms), 4),
        "illumination": illum_metrics,
        "occlusion": occl_metrics,
        "sil_quality": silq_metrics,
        "cross_illum_occl": cross_metrics,
        "per_pid_ap": per_pid_ap,
        "ambiguous_pairs": ambiguous_eval,
        "gate_stats": gate_stats,
        "causal_ablation": causal_ablation,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "categorized_eval_multimodal.json", "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=4, ensure_ascii=False)

    np.savez(
        out_dir / "per_query_ap_multimodal.npz",
        sequence_id=np.array([seq_ids[int(i)] for i in valid_q_indices]),
        person_id=np.asarray([pids[int(i)] for i in valid_q_indices], dtype=np.int64),
        ap=np.asarray(per_query_ap, dtype=np.float64),
    )

    _save_embeddings_npz(out_dir / "embeddings_test.npz", all_features.numpy(), pids, camids, seq_ids, trk_keys)
    _save_embeddings_npz(out_dir / "embeddings_zero_gait_test.npz", zero_gait_feats.numpy(), pids, camids, seq_ids, trk_keys)
    _save_embeddings_npz(out_dir / "embeddings_shuffled_gait_test.npz", shuf_gait_feats.numpy(), pids, camids, seq_ids, trk_keys)

    return final_results


def main():
    parser = argparse.ArgumentParser(
        description="Zero-leakage validation-calibrated late score-level fusion (OE2 RGB + Gait) across 5 folds."
    )
    parser.add_argument("--exp-root", type=str, default="outputs/oe3_deepgaitv2_5fold")
    parser.add_argument("--splits-dir", type=str, default="processed/splits_5fold")
    parser.add_argument("--data-root", type=str, default=None, help="SGREID dataset root (required if extracting val embeddings).")
    parser.add_argument("--sil-cache-dir", type=str, default="processed/silhouettes_64x44")
    parser.add_argument("--oe2-root", type=str, default=None, help="OE2 5-fold root (required if extracting val embeddings).")
    parser.add_argument("--oe2-exp-name", type=str, default="vit_small_sgreid")
    parser.add_argument("--vit-backbone", type=str, default="vit_small_patch16_224")
    parser.add_argument("--vis-exp-name", type=str, default="oe2_vit_small_sgreid")
    parser.add_argument("--gait-exp-name", type=str, default="deepgaitv2_gait3d_ft_sgreid")
    parser.add_argument("--out-exp-name", type=str, default=None)
    parser.add_argument("--ambiguous-pairs-csv", type=str, default="inputs/confirmed_ambiguous_identity_pairs.csv")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--sequence-len", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--w-grid",
        type=float,
        nargs="+",
        default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
    )
    parser.add_argument("--calib-metric", type=str, default="mAP_micro", choices=["mAP_micro", "mAP_macro", "rank1"])
    parser.add_argument(
        "--fixed-w",
        type=float,
        default=None,
        help="Optional fixed gait weight (skips val calibration; use only for ablation/offline checks).",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--force-extract", action="store_true", help="Re-extract val embeddings even if cached.")
    parser.add_argument("--skip-aggregate", action="store_true", help="Skip calling aggregate_5fold.py and evaluate_tracklet_5fold.py.")
    args = parser.parse_args()

    exp_root = Path(args.exp_root)
    splits_dir = Path(args.splits_dir)
    repo_root = Path(__file__).resolve().parents[1]

    if args.out_exp_name:
        out_exp_name = args.out_exp_name
    elif "deepgait" in args.gait_exp_name.lower():
        out_exp_name = "multimodal_late_fusion_deepgaitv2"
    else:
        out_exp_name = "multimodal_late_fusion_sgreid"

    gait_tag = "DeepGaitV2-P3D" if "deepgait" in args.gait_exp_name.lower() else "GaitGL"
    backbone_label = f"{args.vit_backbone}+{gait_tag} (late_fusion_val_cal, cycle)"

    device = None
    calib_summary = {
        "exp_root": str(exp_root.resolve()).replace("\\", "/"),
        "vis_exp_name": args.vis_exp_name,
        "gait_exp_name": args.gait_exp_name,
        "out_exp_name": out_exp_name,
        "calib_metric": args.calib_metric,
        "fixed_w": args.fixed_w,
        "w_grid": [float(w) for w in args.w_grid],
        "folds": {},
    }

    chosen_ws = []
    for k in args.folds:
        fold_csv = splits_dir / f"fold_{k}.csv"
        if not fold_csv.is_file():
            raise FileNotFoundError(f"Missing fold CSV: {fold_csv}")

        fold_dir = exp_root / f"fold_{k}"
        vis_dir = fold_dir / args.vis_exp_name
        gait_dir = fold_dir / args.gait_exp_name

        vis_test_npz = vis_dir / "embeddings_test.npz"
        gait_test_npz = gait_dir / "embeddings_test.npz"
        if not vis_test_npz.is_file() or not gait_test_npz.is_file():
            raise FileNotFoundError(
                f"[Fold {k}] Missing test embeddings: {vis_test_npz} or {gait_test_npz}"
            )

        if args.fixed_w is not None:
            w_star = float(args.fixed_w)
            val_grid = []
            print(f"[Fold {k}] Using fixed gait weight w={w_star:.3f} (val calibration bypassed).")
        else:
            vis_val_npz = vis_dir / "embeddings_val.npz"
            gait_val_npz = gait_dir / "embeddings_val.npz"

            if not vis_val_npz.is_file() or args.force_extract:
                if not args.oe2_root or not args.data_root:
                    raise ValueError(
                        f"[Fold {k}] {vis_val_npz} missing. Provide --oe2-root and --data-root to extract val embeddings."
                    )
                if device is None:
                    device = resolve_device(args.device)
                oe2_ckpt = Path(args.oe2_root) / f"fold_{k}" / args.oe2_exp_name / "checkpoints" / "best.pth"
                if not oe2_ckpt.is_file():
                    raise FileNotFoundError(f"[Fold {k}] Missing OE2 checkpoint: {oe2_ckpt}")
                extract_oe2_embeddings(
                    fold_csv=fold_csv,
                    oe2_ckpt=oe2_ckpt,
                    data_root=args.data_root,
                    sil_cache_dir=args.sil_cache_dir,
                    split="val",
                    out_npz=vis_val_npz,
                    device=device,
                    sequence_len=args.sequence_len,
                    vit_backbone=args.vit_backbone,
                    num_workers=args.num_workers,
                )

            if not gait_val_npz.is_file() or args.force_extract:
                if not args.data_root:
                    raise ValueError(
                        f"[Fold {k}] {gait_val_npz} missing. Provide --data-root to extract val embeddings."
                    )
                if device is None:
                    device = resolve_device(args.device)
                gait_ckpt = gait_dir / "checkpoints" / "best.pth"
                if not gait_ckpt.is_file():
                    raise FileNotFoundError(f"[Fold {k}] Missing gait checkpoint: {gait_ckpt}")
                extract_gait_embeddings(
                    fold_csv=fold_csv,
                    gait_ckpt=gait_ckpt,
                    data_root=args.data_root,
                    sil_cache_dir=args.sil_cache_dir,
                    split="val",
                    out_npz=gait_val_npz,
                    device=device,
                    sequence_len=args.sequence_len,
                    num_workers=args.num_workers,
                )

            ev_val, eg_val, pids_val, cams_val, _, _ = _load_aligned_pair(vis_val_npz, gait_val_npz)
            w_star, val_grid = calibrate_weight_on_val(
                ev_val, eg_val, pids_val, cams_val, w_grid=args.w_grid, calib_metric=args.calib_metric
            )
            best_rec = next(r for r in val_grid if abs(r["w_gait"] - w_star) < 1e-6)
            print(
                f"[Fold {k}] Val-calibrated w*={w_star:.2f} "
                f"(val mAP_micro={best_rec['mAP_micro']:.4f}, mAP_macro={best_rec['mAP_macro']:.4f}, R1={best_rec['rank1']:.4f})"
            )

        chosen_ws.append(w_star)

        ev_test, eg_test, pids_test, cams_test, sids_test, trks_test = _load_aligned_pair(vis_test_npz, gait_test_npz)
        n_vis, lat_vis, _ = _read_eval_meta(vis_dir)
        n_gait, lat_gait, _ = _read_eval_meta(gait_dir)

        out_dir = fold_dir / out_exp_name
        res = evaluate_late_fusion_fold(
            ev_test=ev_test,
            eg_test=eg_test,
            pids=pids_test,
            camids=cams_test,
            seq_ids=sids_test,
            trk_keys=trks_test,
            fold_csv=fold_csv,
            w_star=w_star,
            val_grid=val_grid,
            calib_metric=args.calib_metric,
            ambiguous_pairs_csv=args.ambiguous_pairs_csv,
            out_dir=out_dir,
            exp_name=out_exp_name,
            backbone_label=backbone_label,
            num_params=n_vis + n_gait,
            avg_latency_ms=lat_vis + lat_gait,
        )

        ov = res["illumination"]["OVERALL"]
        amb_sub = res.get("ambiguous_pairs", {}).get("subset_both_in_test_vs_full_gallery", {})
        pconf = res.get("ambiguous_pairs", {}).get("ambiguous_partner_rank1_confusion", {})
        print(
            f"[Fold {k} TEST | {out_exp_name}] w*={w_star:.2f} | "
            f"mAP_mic={ov['mAP']:.4f}, mAP_mac={ov['macro_mAP']:.4f}, R1={ov['rank1']:.4f} | "
            f"amb_mAP={amb_sub.get('mAP', 0.0):.4f}, amb_R1={amb_sub.get('rank1', 0.0):.4f}, "
            f"pconf={pconf.get('partner_confusion_rate_over_queries', 0.0):.4f}"
        )

        calib_summary["folds"][str(k)] = {
            "w_star": float(w_star),
            "val_grid": val_grid,
            "test_mAP_micro": float(ov["mAP"]),
            "test_mAP_macro": float(ov["macro_mAP"]),
            "test_rank1": float(ov["rank1"]),
            "test_ambig_mAP": float(amb_sub["mAP"]) if "mAP" in amb_sub else None,
            "test_ambig_rank1": float(amb_sub["rank1"]) if "rank1" in amb_sub else None,
            "test_partner_conf_rate": float(pconf["partner_confusion_rate_over_queries"])
            if "partner_confusion_rate_over_queries" in pconf
            else None,
        }

    calib_summary["w_star_mean"] = float(np.mean(chosen_ws))
    calib_summary["w_star_std"] = float(np.std(chosen_ws, ddof=1)) if len(chosen_ws) >= 2 else 0.0
    calib_out = exp_root / f"{out_exp_name}_calibration_5fold.json"
    with open(calib_out, "w", encoding="utf-8") as f:
        json.dump(calib_summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved 5-fold calibration summary -> {calib_out} (mean w*={calib_summary['w_star_mean']:.3f} ± {calib_summary['w_star_std']:.3f})")

    if not args.skip_aggregate:
        env = os.environ.copy()
        src_str = str(repo_root / "src")
        env["PYTHONPATH"] = f"{src_str}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_str
        py = sys.executable

        agg_cmd = [py, "src/aggregate_5fold.py", "--exp-root", str(exp_root)]
        print(f"\n>>> Running: {' '.join(agg_cmd)}")
        subprocess.run(agg_cmd, env=env, cwd=str(repo_root), check=True)

        trk_cmd = [
            py,
            "src/evaluate_tracklet_5fold.py",
            "--exp-root",
            str(exp_root),
            "--splits-dir",
            str(splits_dir),
            "--ambiguous-pairs-csv",
            args.ambiguous_pairs_csv,
            "--oe2-exp-name",
            args.oe2_exp_name,
        ]
        print(f"\n>>> Running: {' '.join(trk_cmd)}")
        subprocess.run(trk_cmd, env=env, cwd=str(repo_root), check=True)


if __name__ == "__main__":
    main()
