import argparse
from collections import defaultdict
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from data.gait_dataset import SGREIDGaitDataset
from data.multimodal_dataset import MultimodalSGREIDDataset
from models.fusion import MultimodalTeacher
from models.gaitgl import GaitGLNet
from models.visual_adapter import ViTVisualAdapter
from utils.amp_compat import resolve_device
from utils.reid_metrics import calculate_inter_intra_ratio, calculate_reid_metrics, parse_cam_ids


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def measure_latency_ms(model, sample_item, mode: str, device: torch.device, n_warmup: int = 10, n_bench: int = 50) -> float:
    with torch.no_grad():
        if mode == "gaitgl":
            sil = sample_item[0].unsqueeze(0).to(device)
            for _ in range(n_warmup):
                _ = model(sil, return_all=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_bench):
                _ = model(sil, return_all=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
        else:
            rgb = sample_item[0].unsqueeze(0).to(device)
            sil = sample_item[1].unsqueeze(0).to(device)
            for _ in range(n_warmup):
                _ = model(rgb, sil, return_all=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_bench):
                _ = model(rgb, sil, return_all=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
    return ((t1 - t0) / float(n_bench)) * 1000.0


def compute_subset_metrics(q_feat, q_pids, q_camids, g_feat, g_pids, g_camids, return_per_query: bool = False):
    reid = calculate_reid_metrics(
        q_feat,
        q_pids,
        q_camids,
        g_feat,
        g_pids,
        g_camids,
        ranks=(1, 5, 10),
        return_per_query=return_per_query,
    )
    uid_map = {pid: i for i, pid in enumerate(sorted(set(q_pids)))}
    q_idx_tensor = torch.tensor([uid_map[p] for p in q_pids], dtype=torch.long)
    ratio, inter_d, intra_d = calculate_inter_intra_ratio(q_feat, q_idx_tensor)

    result = {
        "mAP": reid["mAP"],
        "rank1": reid["rank1"],
        "rank5": reid["rank5"],
        "rank10": reid["rank10"],
        "num_valid_queries": reid["num_valid_queries"],
        "ratio_inter_intra": ratio,
        "avg_inter_dist": inter_d,
        "avg_intra_dist": intra_d,
        "count": len(q_pids),
    }
    if return_per_query:
        return result, reid["per_query_ap"], reid["valid_query_indices"]
    return result


def main():
    parser = argparse.ArgumentParser(description="Categorized open-set evaluation for OE3 (GaitGL or Multimodal).")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["gaitgl", "multimodal"], required=True)
    parser.add_argument("--input-csv", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--sil-cache-dir", type=str, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--ambiguous-pairs-csv", type=str, default="inputs/confirmed_ambiguous_identity_pairs.csv")
    parser.add_argument("--save-embeddings", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.sil_cache_dir:
        cfg["data"]["sil_cache_dir"] = args.sil_cache_dir
    if args.exp_name:
        cfg["experiment"]["name"] = args.exp_name
    index_csv = args.input_csv or cfg["data"]["index_csv"]

    device = resolve_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"]

    if args.mode == "gaitgl":
        test_ds = SGREIDGaitDataset(
            index_csv=index_csv,
            data_root=cfg["data"]["root"],
            sil_cache_dir=cfg["data"].get("sil_cache_dir"),
            split=args.split,
            sequence_len=int(cfg["data"]["sequence_len"]),
            is_train=False,
            exclude_unreliable=False,
            return_metadata=True,
        )
        model = GaitGLNet(
            part_dim=int(ckpt.get("part_dim", cfg["model"].get("part_dim", 256))),
            embed_dim=int(ckpt.get("embed_dim", cfg["model"].get("embed_dim", 512))),
            num_classes=int(ckpt.get("num_classes", 0)),
            use_bn3d=bool(cfg["model"].get("use_bn3d", True)),
            dropout=float(cfg["model"].get("dropout", 0.1)),
        )
        model.load_state_dict(state_dict, strict=True)
        arch_label = "gaitgl"
        backbone_label = "GaitGL_C3D_VGG"
    else:
        test_ds = MultimodalSGREIDDataset(
            index_csv=index_csv,
            data_root=cfg["data"]["root"],
            sil_cache_dir=cfg["data"].get("sil_cache_dir"),
            split=args.split,
            sequence_len=int(cfg["data"]["sequence_len"]),
            image_size=tuple(cfg["data"].get("image_size", [256, 128])),
            is_train=False,
            color_jitter=False,
            return_metadata=True,
        )
        vit_backbone = ckpt.get("vit_backbone", cfg["model"]["vit_backbone"])
        embed_dim = int(ckpt.get("embed_dim", cfg["model"]["embed_dim"]))
        gait_part_dim = int(ckpt.get("gait_part_dim", cfg["model"].get("gait_part_dim", 256)))
        fusion_type = ckpt.get("fusion_type", cfg["model"]["fusion_type"])
        num_classes = int(ckpt.get("num_classes", 0))

        visual_branch = ViTVisualAdapter(
            backbone_name=vit_backbone,
            pretrained=False,
            embed_dim=embed_dim,
            num_classes=0,
            dropout=float(cfg["model"].get("vit_dropout", 0.1)),
            img_size=tuple(cfg["data"].get("image_size", [256, 128])),
        )
        gait_branch = GaitGLNet(
            part_dim=gait_part_dim,
            embed_dim=embed_dim,
            num_classes=0,
            use_bn3d=bool(cfg["model"].get("gait_use_bn3d", True)),
            dropout=float(cfg["model"].get("gait_dropout", 0.1)),
        )
        model = MultimodalTeacher(
            visual_branch=visual_branch,
            gait_branch=gait_branch,
            fusion_type=fusion_type,
            embed_dim=embed_dim,
            num_classes=num_classes,
            p_drop_rgb=0.0,
            p_drop_gait=0.0,
            dropout=float(cfg["model"].get("fusion_dropout", 0.15)),
            max_gate=float(ckpt.get("max_gate", cfg["model"].get("max_gate", 0.5))),
            cosine_scale=float(ckpt.get("cosine_scale", cfg["model"].get("cosine_scale", 16.0))),
        )
        model.load_state_dict(state_dict, strict=True)
        arch_label = f"multimodal_{fusion_type}"
        backbone_label = f"{vit_backbone}+GaitGL ({fusion_type})"

    model = model.to(device)
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    avg_latency_ms = measure_latency_ms(model, test_ds[0], args.mode, device) if len(test_ds) > 0 else 0.0

    test_loader = DataLoader(
        test_ds,
        batch_size=32,
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 4)),
    )

    all_features, all_pids, all_camids, all_seq_ids = [], [], [], []
    all_illum, all_occl, all_silq = [], [], []

    print(f"Extracting OE3 features ({args.mode}) for {len(test_ds)} sequences (split={args.split})...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            if args.mode == "gaitgl":
                sil, _, meta = batch
                emb = model(sil.to(device), return_all=False)
            else:
                rgb, sil, _, meta = batch
                emb = model(rgb.to(device), sil.to(device), return_all=False)

            all_features.append(emb.cpu())
            all_pids.extend([int(p) for p in meta["person_id"]])
            all_camids.extend(meta["cam_id"])
            all_seq_ids.extend(meta["sequence_id"])
            all_illum.extend(meta["illum_label"])
            all_occl.extend(meta["occlusion_label"])
            all_silq.extend(meta["sil_quality_label"])

    all_features = torch.cat(all_features, dim=0)
    camids = parse_cam_ids(all_camids)
    pids = all_pids

    overall_metrics, per_query_ap, valid_q_indices = compute_subset_metrics(
        all_features, pids, camids, all_features, pids, camids, return_per_query=True
    )
    per_pid_aps_raw = defaultdict(list)
    for q_idx, ap_val in zip(valid_q_indices, per_query_ap):
        per_pid_aps_raw[int(pids[q_idx])].append(float(ap_val))
    per_pid_ap = {
        str(pid): {"ap": float(np.mean(aps)), "n_queries": int(len(aps))}
        for pid, aps in sorted(per_pid_aps_raw.items())
    }
    overall_metrics["macro_mAP"] = float(np.mean([v["ap"] for v in per_pid_ap.values()])) if per_pid_ap else 0.0

    def get_cat_metrics(labels):
        res = {"OVERALL": overall_metrics}
        for cat in sorted(set(labels)):
            mask = np.array([l == cat for l in labels])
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
    if args.ambiguous_pairs_csv and os.path.exists(args.ambiguous_pairs_csv):
        amb_df = pd.read_csv(args.ambiguous_pairs_csv)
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

    final_results = {
        "experiment_name": cfg["experiment"]["name"],
        "arch": arch_label,
        "backbone": backbone_label,
        "split": args.split,
        "embed_dim": int(all_features.shape[1]),
        "num_params": int(num_params),
        "avg_latency_ms_per_seq": round(float(avg_latency_ms), 4),
        "illumination": illum_metrics,
        "occlusion": occl_metrics,
        "sil_quality": silq_metrics,
        "cross_illum_occl": cross_metrics,
        "per_pid_ap": per_pid_ap,
        "ambiguous_pairs": ambiguous_eval,
    }

    print("\nOE3 Evaluation Summary (OVERALL):")
    print(json.dumps(overall_metrics, indent=2))

    output_dir = args.output_dir or os.path.join(cfg["experiment"]["output_root"], cfg["experiment"]["name"])
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, f"categorized_eval_{args.mode}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=4, ensure_ascii=False)

    npz_file = os.path.join(output_dir, f"per_query_ap_{args.mode}.npz")
    np.savez(
        npz_file,
        sequence_id=np.array([all_seq_ids[i] for i in valid_q_indices]),
        person_id=np.asarray([pids[i] for i in valid_q_indices], dtype=np.int64),
        ap=np.asarray(per_query_ap, dtype=np.float64),
    )

    if args.save_embeddings:
        emb_file = os.path.join(output_dir, f"embeddings_{args.split}.npz")
        np.savez(
            emb_file,
            embeddings=all_features.numpy().astype(np.float32),
            person_id=np.asarray(pids, dtype=np.int64),
            cam_id=np.asarray(camids, dtype=np.int64),
            sequence_id=np.array(all_seq_ids),
        )
        print(f"Saved test embeddings -> {emb_file}")

    print(f"Saved results -> {out_file} and {npz_file}")


if __name__ == "__main__":
    main()
