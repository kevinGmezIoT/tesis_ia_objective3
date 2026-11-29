import argparse
from collections import defaultdict
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from data.gait_dataset import SGREIDGaitDataset, normalize_sgreid_dataframe
from data.multimodal_dataset import MultimodalSGREIDDataset
from models.fusion import MultimodalTeacher
from models.gait_factory import build_gait_model
from models.visual_adapter import ViTVisualAdapter
from utils.amp_compat import resolve_device
from utils.reid_metrics import calculate_inter_intra_ratio, calculate_reid_metrics, parse_cam_ids


def _make_cross_pid_perm(pids: list[int], seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(pids)
    pids_arr = np.asarray(pids, dtype=np.int64)
    if len(set(pids)) < 2:
        return np.arange(n, dtype=np.int64)
    pool_by_pid = {int(p): np.flatnonzero(pids_arr != p) for p in set(pids)}
    perm = np.empty(n, dtype=np.int64)
    for i in range(n):
        cands = pool_by_pid[int(pids_arr[i])]
        perm[i] = int(cands[int(rng.integers(0, len(cands)))])
    return perm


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
        elif mode == "oe2_visual":
            rgb = sample_item[0].unsqueeze(0).to(device)
            for _ in range(n_warmup):
                _ = model.forward_sequence(rgb)["e_visual"]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_bench):
                _ = model.forward_sequence(rgb)["e_visual"]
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
    parser = argparse.ArgumentParser(description="Categorized open-set evaluation for OE3 (GaitGL, Multimodal, or OE2 visual).")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["gaitgl", "multimodal", "oe2_visual"], required=True)
    parser.add_argument("--input-csv", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--sil-cache-dir", type=str, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--ambiguous-pairs-csv", type=str, default="inputs/confirmed_ambiguous_identity_pairs.csv")
    parser.add_argument("--save-embeddings", action="store_true")
    parser.add_argument("--run-causal-ablation", action="store_true", help="Run zero_gait and shuffled_gait causal checks for multimodal.")
    parser.add_argument("--grouping-mode", type=str, default=None, choices=["cycle", "contiguous_run"])
    parser.add_argument("--eval-full-run", action="store_true", help="Evaluate full contiguous run up to max_eval_frames.")
    parser.add_argument("--sequence-len", type=int, default=None)
    parser.add_argument("--rgb-sequence-len", type=int, default=None)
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
    state_dict = ckpt.get("model_state_dict", ckpt)

    grouping_mode = args.grouping_mode or ckpt.get("grouping_mode", cfg["data"].get("grouping_mode", "cycle"))
    max_frame_gap = int(ckpt.get("max_frame_gap", cfg["data"].get("max_frame_gap", 1)))
    eval_full_run = bool(args.eval_full_run or ckpt.get("eval_full_run", cfg["data"].get("eval_full_run", False)))
    max_eval_frames = int(ckpt.get("max_eval_frames", cfg["data"].get("max_eval_frames", 180)))
    seq_len = int(args.sequence_len if args.sequence_len is not None else cfg["data"].get("sequence_len", 16))
    rgb_seq_len = int(
        args.rgb_sequence_len
        if args.rgb_sequence_len is not None
        else ckpt.get("rgb_sequence_len", cfg["data"].get("rgb_sequence_len", seq_len))
    )

    if args.mode == "gaitgl":
        test_ds = SGREIDGaitDataset(
            index_csv=index_csv,
            data_root=cfg["data"]["root"],
            sil_cache_dir=cfg["data"].get("sil_cache_dir"),
            split=args.split,
            sequence_len=seq_len,
            is_train=False,
            exclude_unreliable=False,
            return_metadata=True,
            grouping_mode=grouping_mode,
            max_frame_gap=max_frame_gap,
            eval_full_run=eval_full_run,
            max_eval_frames=max_eval_frames,
        )
        gait_arch = str(ckpt.get("gait_arch", cfg["model"].get("gait_arch", "gaitgl")))
        model = build_gait_model(
            gait_arch=gait_arch,
            part_dim=int(ckpt.get("part_dim", cfg["model"].get("part_dim", 256))),
            embed_dim=int(ckpt.get("embed_dim", cfg["model"].get("embed_dim", 512))),
            num_classes=int(ckpt.get("num_classes", 0)),
            use_bn3d=bool(cfg["model"].get("use_bn3d", True)),
            dropout=float(cfg["model"].get("dropout", 0.1)),
            layers=tuple(ckpt.get("layers", cfg["model"].get("layers", [1, 4, 4, 1]))),
            channels=tuple(ckpt.get("channels", cfg["model"].get("channels", [64, 128, 256, 512]))),
            cosine_scale=float(ckpt.get("cosine_scale", cfg["model"].get("cosine_scale", 16.0))),
        )
        model.load_state_dict(state_dict, strict=True)
        arch_label = gait_arch
        backbone_label = f"{'DeepGaitV2_P3D' if 'deepgait' in gait_arch else 'GaitGL_C3D_VGG'} ({grouping_mode})"
    elif args.mode == "oe2_visual":
        test_ds = MultimodalSGREIDDataset(
            index_csv=index_csv,
            data_root=cfg["data"]["root"],
            sil_cache_dir=cfg["data"].get("sil_cache_dir"),
            split=args.split,
            sequence_len=seq_len,
            rgb_sequence_len=rgb_seq_len,
            image_size=tuple(cfg["data"].get("image_size", [256, 128])),
            is_train=False,
            color_jitter=False,
            return_metadata=True,
            grouping_mode=grouping_mode,
            max_frame_gap=max_frame_gap,
            eval_full_run=eval_full_run,
            max_eval_frames=max_eval_frames,
        )
        vit_backbone = cfg["model"].get("vit_backbone", "vit_small_patch16_224")
        embed_dim = int(cfg["model"].get("embed_dim", 512))
        model = ViTVisualAdapter(
            backbone_name=vit_backbone,
            pretrained=False,
            embed_dim=embed_dim,
            num_classes=0,
            dropout=float(cfg["model"].get("vit_dropout", 0.1)),
            img_size=tuple(cfg["data"].get("image_size", [256, 128])),
        )
        model.load_oe2_checkpoint(args.checkpoint, map_location=device)
        arch_label = "oe2_visual"
        backbone_label = f"{vit_backbone} ({grouping_mode})"
    else:
        test_ds = MultimodalSGREIDDataset(
            index_csv=index_csv,
            data_root=cfg["data"]["root"],
            sil_cache_dir=cfg["data"].get("sil_cache_dir"),
            split=args.split,
            sequence_len=seq_len,
            rgb_sequence_len=rgb_seq_len,
            image_size=tuple(cfg["data"].get("image_size", [256, 128])),
            is_train=False,
            color_jitter=False,
            return_metadata=True,
            grouping_mode=grouping_mode,
            max_frame_gap=max_frame_gap,
            eval_full_run=eval_full_run,
            max_eval_frames=max_eval_frames,
        )
        vit_backbone = ckpt.get("vit_backbone", cfg["model"]["vit_backbone"])
        embed_dim = int(ckpt.get("embed_dim", cfg["model"]["embed_dim"]))
        gait_part_dim = int(ckpt.get("gait_part_dim", cfg["model"].get("gait_part_dim", 256)))
        fusion_type = ckpt.get("fusion_type", cfg["model"]["fusion_type"])
        num_classes = int(ckpt.get("num_classes", 0))
        init_gate_logit = float(ckpt.get("init_gate_logit", cfg["model"].get("init_gate_logit", -2.5)))

        visual_branch = ViTVisualAdapter(
            backbone_name=vit_backbone,
            pretrained=False,
            embed_dim=embed_dim,
            num_classes=0,
            dropout=float(cfg["model"].get("vit_dropout", 0.1)),
            img_size=tuple(cfg["data"].get("image_size", [256, 128])),
        )
        gait_arch = str(ckpt.get("gait_arch", cfg["model"].get("gait_arch", "gaitgl")))
        gait_branch = build_gait_model(
            gait_arch=gait_arch,
            part_dim=gait_part_dim,
            embed_dim=embed_dim,
            num_classes=0,
            use_bn3d=bool(cfg["model"].get("gait_use_bn3d", True)),
            dropout=float(cfg["model"].get("gait_dropout", 0.1)),
            layers=tuple(ckpt.get("gait_layers", cfg["model"].get("gait_layers", [1, 4, 4, 1]))),
            channels=tuple(ckpt.get("gait_channels", cfg["model"].get("gait_channels", [64, 128, 256, 512]))),
            cosine_scale=float(ckpt.get("gait_cosine_scale", cfg["model"].get("gait_cosine_scale", 16.0))),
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
            init_gate_logit=init_gate_logit,
        )
        model.load_state_dict(state_dict, strict=True)
        arch_label = f"multimodal_{fusion_type}"
        gait_tag = "DeepGaitV2-P3D" if "deepgait" in gait_arch else "GaitGL"
        backbone_label = f"{vit_backbone}+{gait_tag} ({fusion_type}, {grouping_mode})"

    model = model.to(device)
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    avg_latency_ms = measure_latency_ms(model, test_ds[0], args.mode, device) if len(test_ds) > 0 else 0.0

    eval_bs = 1 if eval_full_run else 32
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 4)),
    )

    all_features, all_pids, all_camids, all_seq_ids, all_trk_keys = [], [], [], [], []
    all_illum, all_occl, all_silq = [], [], []
    buf_ev, buf_vt, buf_eg, buf_gt, all_gates = [], [], [], [], []
    collect_causal = bool(args.mode == "multimodal" and args.run_causal_ablation)

    print(f"Extracting OE3 features ({args.mode} | {grouping_mode}) for {len(test_ds)} units (split={args.split})...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            if args.mode == "gaitgl":
                sil, _, meta = batch
                emb = model(sil.to(device), return_all=False)
            elif args.mode == "oe2_visual":
                rgb, _, _, meta = batch
                emb = model.forward_sequence(rgb.to(device))["e_visual"]
            else:
                rgb, sil, _, meta = batch
                rgb_d = rgb.to(device)
                sil_d = sil.to(device)
                if collect_causal:
                    vis_out = model.visual_branch.forward_sequence(rgb_d)
                    gait_out = model.gait_branch(sil_d, return_all=True)
                    ev = vis_out["e_visual"]
                    vt = vis_out["v_tokens"]
                    eg = gait_out["embedding"]
                    gt = gait_out["part_tokens"]
                    if model.fusion_type == "concat_mlp":
                        fused_raw, _, g_val = model.fusion(e_visual=ev, e_gait=eg)
                        all_gates.append(np.full(ev.size(0), float(g_val.item()), dtype=np.float32))
                    else:
                        fus = model.fusion
                        g_tok_p = fus.g_proj(gt)
                        v_t = vt + fus._align_pos(fus.v_pos, vt.size(1))
                        g_t = g_tok_p + fus._align_pos(fus.g_pos, g_tok_p.size(1))
                        v_att, _ = fus.v_to_g_attn(query=v_t, key=g_t, value=g_t, need_weights=False)
                        v_res = fus.ln_v1(v_t + v_att)
                        v_res = fus.ln_v2(v_res + fus.ffn_v(v_res))
                        g_att, _ = fus.g_to_v_attn(query=g_t, key=v_t, value=v_t, need_weights=False)
                        g_res = fus.ln_g1(g_t + g_att)
                        g_res = fus.ln_g2(g_res + fus.ffn_g(g_res))
                        v_ctx = (v_res * torch.softmax(fus.pool_v(v_res), dim=1)).sum(dim=1)
                        g_ctx = (g_res * torch.softmax(fus.pool_g(g_res), dim=1)).sum(dim=1)
                        d_norm = F.normalize(fus.cross_proj(torch.cat([v_ctx, g_ctx], dim=-1)), p=2, dim=-1)
                        g_vec = fus.max_gate * torch.sigmoid(fus.gate_net(torch.cat([ev, eg, d_norm], dim=-1)))
                        fused_raw = ev + g_vec * d_norm
                        all_gates.append(g_vec.mean(dim=-1).cpu().numpy())
                    emb = F.normalize(fused_raw, p=2, dim=-1)
                    buf_ev.append(ev.cpu())
                    buf_vt.append(vt.cpu())
                    buf_eg.append(eg.cpu())
                    buf_gt.append(gt.cpu())
                else:
                    emb = model(rgb_d, sil_d, return_all=False)

            all_features.append(emb.cpu())
            all_pids.extend([int(p) for p in meta["person_id"]])
            all_camids.extend(meta["cam_id"])
            all_seq_ids.extend(meta["sequence_id"])
            all_trk_keys.extend(meta.get("tracklet_key", [""] * len(meta["sequence_id"])))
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

    causal_ablation = {}
    gate_stats = {}
    ablation_embs = {}
    if collect_causal and buf_ev:
        e_vis_all = torch.cat(buf_ev, dim=0)
        v_tok_all = torch.cat(buf_vt, dim=0)
        e_gait_all = torch.cat(buf_eg, dim=0)
        g_tok_all = torch.cat(buf_gt, dim=0)
        gates_arr = np.concatenate(all_gates, axis=0)
        silq_arr = np.asarray(all_silq)
        gate_stats = {
            "gate_mean": float(np.mean(gates_arr)),
            "gate_std": float(np.std(gates_arr)),
            "gate_confiable": float(np.mean(gates_arr[silq_arr == "confiable"])) if np.any(silq_arr == "confiable") else None,
            "gate_no_confiable": float(np.mean(gates_arr[silq_arr == "no_confiable"])) if np.any(silq_arr == "no_confiable") else None,
        }

        perm = _make_cross_pid_perm(pids, seed=42)

        def _run_fusion_variant(zero: bool = False, shuf: bool = False) -> torch.Tensor:
            out_chunks = []
            with torch.no_grad():
                for st in range(0, e_vis_all.size(0), 128):
                    en = min(e_vis_all.size(0), st + 128)
                    ev_b = e_vis_all[st:en].to(device)
                    vt_b = v_tok_all[st:en].to(device)
                    if zero:
                        eg_b = torch.zeros_like(e_gait_all[st:en]).to(device)
                        gt_b = torch.zeros_like(g_tok_all[st:en]).to(device)
                    elif shuf:
                        sl = perm[st:en]
                        eg_b = e_gait_all[sl].to(device)
                        gt_b = g_tok_all[sl].to(device)
                    else:
                        eg_b = e_gait_all[st:en].to(device)
                        gt_b = g_tok_all[st:en].to(device)
                    fr, _, _ = model.fusion(e_visual=ev_b, e_gait=eg_b, v_tokens=vt_b, g_tokens=gt_b)
                    out_chunks.append(F.normalize(fr, p=2, dim=-1).cpu())
            return torch.cat(out_chunks, dim=0)

        def _eval_variant(vfeats: torch.Tensor) -> dict:
            ov_v, pq_v, vq_v = compute_subset_metrics(vfeats, pids, camids, vfeats, pids, camids, return_per_query=True)
            by_p = defaultdict(list)
            for qi, apv in zip(vq_v, pq_v):
                by_p[int(pids[qi])].append(float(apv))
            pid_ap_v = {str(p): float(np.mean(vs)) for p, vs in sorted(by_p.items())}
            ov_v["macro_mAP"] = float(np.mean(list(pid_ap_v.values()))) if pid_ap_v else 0.0
            amb_v = {}
            if args.ambiguous_pairs_csv and os.path.exists(args.ambiguous_pairs_csv):
                amb_df_v = pd.read_csv(args.ambiguous_pairs_csv)
                tp_set = set(pids)
                bp_v = amb_df_v[amb_df_v["person_global_id_x"].isin(tp_set) & amb_df_v["person_global_id_y"].isin(tp_set)]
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

        zero_feats = _run_fusion_variant(zero=True)
        shuf_feats = _run_fusion_variant(shuf=True)
        causal_ablation = {
            "full": _eval_variant(all_features),
            "visual_branch_only": _eval_variant(F.normalize(e_vis_all, p=2, dim=-1)),
            "zero_gait": _eval_variant(zero_feats),
            "shuffled_gait": _eval_variant(shuf_feats),
        }
        ablation_embs = {"zero_gait": zero_feats, "shuffled_gait": shuf_feats}

    final_results = {
        "experiment_name": cfg["experiment"]["name"],
        "arch": arch_label,
        "backbone": backbone_label,
        "grouping_mode": grouping_mode,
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
        "gate_stats": gate_stats,
        "causal_ablation": causal_ablation,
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
            tracklet_key=np.array(all_trk_keys),
        )
        print(f"Saved test embeddings -> {emb_file}")
        for ab_name, ab_feats in ablation_embs.items():
            ab_file = os.path.join(output_dir, f"embeddings_{ab_name}_{args.split}.npz")
            np.savez(
                ab_file,
                embeddings=ab_feats.numpy().astype(np.float32),
                person_id=np.asarray(pids, dtype=np.int64),
                cam_id=np.asarray(camids, dtype=np.int64),
                sequence_id=np.array(all_seq_ids),
                tracklet_key=np.array(all_trk_keys),
            )

    print(f"Saved results -> {out_file} and {npz_file}")


if __name__ == "__main__":
    main()
