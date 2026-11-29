import argparse
import hashlib
import json
import math
import os
import platform
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from data.multimodal_dataset import MultimodalSGREIDDataset
from data.sampler import BalancedPKSampler, HardVisualPKSampler
from losses.reid_losses import BatchHardTripletLoss, CrossEntropyLabelSmooth
from models.fusion import MultimodalTeacher
from models.gait_factory import build_gait_model
from models.visual_adapter import ViTVisualAdapter
from utils.amp_compat import amp_autocast, get_device_label, make_grad_scaler, resolve_device
from utils.reid_metrics import calculate_inter_intra_ratio, calculate_reid_metrics, parse_cam_ids


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path: str) -> str:
    if not os.path.exists(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_val_reid(model, val_loader, device):
    model.eval()
    feats, pids, camids = [], [], []
    with torch.no_grad():
        for rgb, sil, _, meta in tqdm(val_loader, desc="[Val Multimodal Re-ID]", leave=False):
            rgb = rgb.to(device, non_blocking=True)
            sil = sil.to(device, non_blocking=True)
            emb = model(rgb, sil, return_all=False)
            feats.append(emb.cpu())
            pids.extend([int(p) for p in meta["person_id"]])
            camids.extend(parse_cam_ids(meta["cam_id"]))

    if not feats:
        return {"mAP": 0.0, "rank1": 0.0, "rank5": 0.0, "rank10": 0.0, "riic": 0.0}

    all_feat = torch.cat(feats, dim=0)
    reid = calculate_reid_metrics(all_feat, pids, camids, all_feat, pids, camids, ranks=(1, 5, 10))
    uid_map = {p: i for i, p in enumerate(sorted(set(pids)))}
    riic, inter_d, intra_d = calculate_inter_intra_ratio(all_feat, torch.tensor([uid_map[p] for p in pids]))
    return {
        "mAP": float(reid["mAP"]),
        "rank1": float(reid["rank1"]),
        "rank5": float(reid["rank5"]),
        "rank10": float(reid["rank10"]),
        "riic": float(riic),
        "avg_inter_dist": float(inter_d),
        "avg_intra_dist": float(intra_d),
    }


def main():
    parser = argparse.ArgumentParser(description="Train OE3 Multimodal Teacher (ViT-Small/16 + GaitGL).")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--index-csv", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--sil-cache-dir", type=str, default=None)
    parser.add_argument("--oe2-ckpt", type=str, required=True, help="Fold-matched ViT checkpoint from OE2")
    parser.add_argument("--gait-ckpt", type=str, required=True, help="Fold-matched GaitGL checkpoint from OE3")
    parser.add_argument("--output-root", type=str, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.index_csv:
        cfg["data"]["index_csv"] = args.index_csv
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.sil_cache_dir:
        cfg["data"]["sil_cache_dir"] = args.sil_cache_dir
    if args.output_root:
        cfg["experiment"]["output_root"] = args.output_root
    if args.exp_name:
        cfg["experiment"]["name"] = args.exp_name
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.seed is not None:
        cfg["experiment"]["seed"] = int(args.seed)

    seed = int(cfg["experiment"].get("seed", 42))
    set_seed(seed)
    device = resolve_device(args.device)

    grouping_mode = str(cfg["data"].get("grouping_mode", "cycle"))
    max_frame_gap = int(cfg["data"].get("max_frame_gap", 1))
    eval_full_run = bool(cfg["data"].get("eval_full_run", False))
    max_eval_frames = int(cfg["data"].get("max_eval_frames", 180))
    rgb_seq_len = int(cfg["data"].get("rgb_sequence_len", cfg["data"]["sequence_len"]))
    init_gate_logit = float(cfg["model"].get("init_gate_logit", -2.5))
    stage2_mode = str(cfg["train"].get("stage2_mode", "joint_partial"))
    if stage2_mode not in ("fusion_only", "joint_gait_only", "joint_partial"):
        raise ValueError(f"Unsupported stage2_mode: {stage2_mode}")
    hard_visual_mining = bool(cfg["train"].get("hard_visual_mining", False))

    train_ds = MultimodalSGREIDDataset(
        index_csv=cfg["data"]["index_csv"],
        data_root=cfg["data"]["root"],
        sil_cache_dir=cfg["data"].get("sil_cache_dir"),
        split="train",
        sequence_len=int(cfg["data"]["sequence_len"]),
        rgb_sequence_len=rgb_seq_len,
        image_size=tuple(cfg["data"].get("image_size", [256, 128])),
        is_train=True,
        color_jitter=bool(cfg["data"].get("color_jitter", True)),
        return_metadata=False,
        grouping_mode=grouping_mode,
        max_frame_gap=max_frame_gap,
        eval_full_run=False,
        max_eval_frames=max_eval_frames,
    )
    val_ds = MultimodalSGREIDDataset(
        index_csv=cfg["data"]["index_csv"],
        data_root=cfg["data"]["root"],
        sil_cache_dir=cfg["data"].get("sil_cache_dir"),
        split="val",
        sequence_len=int(cfg["data"]["sequence_len"]),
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

    overlap = set(train_ds.pids) & set(val_ds.pids)
    if overlap:
        raise RuntimeError(f"Open-set violation: train and val overlap on PIDs {sorted(overlap)}")
    print(
        f"Multimodal open-set verified [{grouping_mode} | stage2={stage2_mode} | hard_mining={hard_visual_mining}]: "
        f"train={len(train_ds)} ({train_ds.num_classes} IDs), val={len(val_ds)} ({val_ds.num_classes} IDs)"
    )

    p_val = int(cfg["train"]["batch"]["P"])
    k_val = int(cfg["train"]["batch"]["K"])
    batch_size = p_val * k_val
    num_workers = int(cfg["data"].get("num_workers", 4))
    max_inst = cfg["data"].get("max_instances_per_pid", 32)

    visual_branch = ViTVisualAdapter(
        backbone_name=cfg["model"]["vit_backbone"],
        pretrained=False,
        embed_dim=int(cfg["model"]["embed_dim"]),
        num_classes=0,
        dropout=float(cfg["model"].get("vit_dropout", 0.1)),
        img_size=tuple(cfg["data"].get("image_size", [256, 128])),
    )
    visual_branch.load_oe2_checkpoint(args.oe2_ckpt, map_location="cpu")

    if hard_visual_mining:
        centroid_ds = MultimodalSGREIDDataset(
            index_csv=cfg["data"]["index_csv"],
            data_root=cfg["data"]["root"],
            sil_cache_dir=cfg["data"].get("sil_cache_dir"),
            split="train",
            sequence_len=int(cfg["data"]["sequence_len"]),
            rgb_sequence_len=rgb_seq_len,
            image_size=tuple(cfg["data"].get("image_size", [256, 128])),
            is_train=False,
            color_jitter=False,
            return_metadata=True,
            grouping_mode=grouping_mode,
            max_frame_gap=max_frame_gap,
            eval_full_run=False,
            max_eval_frames=max_eval_frames,
        )
        c_loader = DataLoader(centroid_ds, batch_size=max(16, batch_size), shuffle=False, num_workers=num_workers)
        vb_tmp = visual_branch.to(device).eval()
        by_pid_vecs: dict[int, list[np.ndarray]] = {}
        with torch.no_grad():
            for rgb_c, _, _, meta_c in tqdm(c_loader, desc="[Train RGB Centroids]", leave=False):
                ev_c = vb_tmp.forward_sequence(rgb_c.to(device, non_blocking=True))["e_visual"].cpu().numpy()
                for row_v, pid_c in zip(ev_c, meta_c["person_id"]):
                    by_pid_vecs.setdefault(int(pid_c), []).append(row_v)
        pid_centroids = {pid: np.mean(vs, axis=0) for pid, vs in by_pid_vecs.items()}
        vb_tmp.cpu()
        torch.cuda.empty_cache()
        train_sampler = HardVisualPKSampler(
            train_ds,
            batch_size,
            k_val,
            pid_centroids=pid_centroids,
            max_instances_per_pid=max_inst,
            hard_pair_prob=float(cfg["train"].get("hard_pair_prob", 0.7)),
            top_k_neighbors=int(cfg["train"].get("hard_top_k", 3)),
        )
    else:
        train_sampler = BalancedPKSampler(train_ds, batch_size, k_val, max_instances_per_pid=max_inst)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    val_bs = 1 if eval_full_run else max(16, batch_size)
    val_loader = DataLoader(val_ds, batch_size=val_bs, shuffle=False, num_workers=num_workers)

    gait_ckpt_meta = torch.load(args.gait_ckpt, map_location="cpu", weights_only=False)
    gait_arch = str(gait_ckpt_meta.get("gait_arch", cfg["model"].get("gait_arch", "gaitgl")))
    gait_layers = tuple(gait_ckpt_meta.get("layers", cfg["model"].get("gait_layers", [1, 4, 4, 1])))
    gait_channels = tuple(gait_ckpt_meta.get("channels", cfg["model"].get("gait_channels", [64, 128, 256, 512])))
    gait_cosine_scale = float(gait_ckpt_meta.get("cosine_scale", cfg["model"].get("gait_cosine_scale", 16.0)))
    del gait_ckpt_meta

    gait_branch = build_gait_model(
        gait_arch=gait_arch,
        part_dim=int(cfg["model"].get("gait_part_dim", 256)),
        embed_dim=int(cfg["model"]["embed_dim"]),
        num_classes=0,
        use_bn3d=bool(cfg["model"].get("gait_use_bn3d", True)),
        dropout=float(cfg["model"].get("gait_dropout", 0.1)),
        layers=gait_layers,
        channels=gait_channels,
        cosine_scale=gait_cosine_scale,
    )
    gait_branch.load_pretrained_weights(args.gait_ckpt, map_location="cpu")

    teacher = MultimodalTeacher(
        visual_branch=visual_branch,
        gait_branch=gait_branch,
        fusion_type=cfg["model"]["fusion_type"],
        embed_dim=int(cfg["model"]["embed_dim"]),
        num_classes=train_ds.num_classes,
        p_drop_rgb=float(cfg["train"].get("p_drop_rgb", 0.0)),
        p_drop_gait=float(cfg["train"].get("p_drop_gait", 0.15)),
        dropout=float(cfg["model"].get("fusion_dropout", 0.15)),
        max_gate=float(cfg["model"].get("max_gate", 0.5)),
        cosine_scale=float(cfg["model"].get("cosine_scale", 16.0)),
        init_gate_logit=init_gate_logit,
    ).to(device)

    ce_loss_fn = CrossEntropyLabelSmooth(train_ds.num_classes, epsilon=float(cfg["loss"]["ce"]["label_smoothing"]))
    tri_loss_fn = BatchHardTripletLoss(margin=float(cfg["loss"]["triplet"]["margin"]))

    opt_cfg = cfg["train"]["optimizer"]
    fusion_lr = float(opt_cfg["fusion_lr"])
    backbone_lr = float(opt_cfg["backbone_lr"])
    freeze_visual = stage2_mode in ("fusion_only", "joint_gait_only")
    optimizer = optim.AdamW(
        teacher.get_param_groups(fusion_lr=fusion_lr, backbone_lr=backbone_lr, freeze_visual=freeze_visual),
        lr=fusion_lr,
        weight_decay=float(opt_cfg.get("weight_decay", 0.05)),
    )

    total_epochs = int(cfg["train"]["epochs"])
    stage1_epochs = int(cfg["train"].get("stage1_fusion_only_epochs", max(1, total_epochs // 2)))
    warmup_epochs = int(cfg["train"].get("warmup_epochs", 2))

    def lr_lambda(epoch_idx: int):
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs)
        progress = float(epoch_idx - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(1e-3, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = make_grad_scaler(device)

    out_dir = os.path.join(cfg["experiment"]["output_root"], cfg["experiment"]["name"])
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    ce_w = float(cfg["loss"]["ce"].get("weight", 1.0))
    tri_w = float(cfg["loss"]["triplet"].get("weight", 1.0))
    aux_cross_w = float(cfg["loss"].get("aux_cross_ce_weight", 0.25))
    aux_gait_w = float(cfg["loss"].get("aux_gait_ce_weight", 0.15))
    val_freq = int(cfg["train"].get("val_freq", 1))

    val_metrics_init = evaluate_val_reid(teacher, val_loader, device)
    print(
        f"Epoch 0 [init]: Val mAP={val_metrics_init['mAP']:.4f}, R1={val_metrics_init['rank1']:.4f}, "
        f"R5={val_metrics_init['rank5']:.4f}, RIIC={val_metrics_init['riic']:.4f}"
    )

    history = {
        "train_loss": [],
        "train_acc": [],
        "gate_mean": [],
        "val_mAP": [],
        "val_rank1": [],
        "val_rank5": [],
        "val_riic": [],
        "stage": [],
        "lr": [],
    }
    best_map = -1.0
    best_epoch = -1
    t0 = time.time()

    for epoch in range(total_epochs):
        stage = "fusion_only" if epoch < stage1_epochs else stage2_mode
        teacher.set_train_stage(stage)
        teacher.train()

        tot_loss, tot_correct, tot_n, gate_vals, opt_steps_done = 0.0, 0, 0, [], 0
        pbar = tqdm(train_loader, desc=f"Multimodal Epoch {epoch + 1}/{total_epochs} [{stage}]")
        for step_idx, (rgb, sil, labels) in enumerate(pbar):
            rgb = rgb.to(device, non_blocking=True)
            sil = sil.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with amp_autocast(device.type, enabled=(device.type == "cuda")):
                out = teacher(rgb, sil, return_all=True)
                loss_ce = ce_loss_fn(out["logits"], labels)
                loss_tri = tri_loss_fn(out["embedding"], labels)
                loss = ce_w * loss_ce + tri_w * loss_tri
                if out["aux_cross_logits"] is not None and aux_cross_w > 0:
                    loss = loss + aux_cross_w * ce_loss_fn(out["aux_cross_logits"], labels)
                if stage in ("joint_partial", "joint_gait_only") and out["aux_gait_logits"] is not None and aux_gait_w > 0:
                    loss = loss + aux_gait_w * ce_loss_fn(out["aux_gait_logits"], labels)

            if scaler is not None:
                prev_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    opt_steps_done += 1
            else:
                loss.backward()
                optimizer.step()
                opt_steps_done += 1

            tot_loss += loss.item()
            tot_correct += (out["logits"].argmax(dim=1) == labels).sum().item()
            tot_n += labels.size(0)
            gate_vals.append(float(out["gate_mean"]))
            pbar.set_postfix(
                {
                    "loss": f"{tot_loss / (step_idx + 1):.3f}",
                    "acc": f"{tot_correct / max(1, tot_n):.3f}",
                    "gate": f"{np.mean(gate_vals):.2f}",
                }
            )

        cur_lr = optimizer.param_groups[-1]["lr"]
        if opt_steps_done > 0:
            scheduler.step()

        avg_loss = tot_loss / max(1, len(train_loader))
        avg_acc = tot_correct / max(1, tot_n)
        avg_gate = float(np.mean(gate_vals)) if gate_vals else 0.0

        run_val = ((epoch + 1) % val_freq == 0) or (epoch + 1 == total_epochs)
        if run_val:
            val_metrics = evaluate_val_reid(teacher, val_loader, device)
        else:
            val_metrics = {
                "mAP": history["val_mAP"][-1] if history["val_mAP"] else 0.0,
                "rank1": history["val_rank1"][-1] if history["val_rank1"] else 0.0,
                "rank5": history["val_rank5"][-1] if history["val_rank5"] else 0.0,
                "riic": history["val_riic"][-1] if history["val_riic"] else 0.0,
            }

        history["train_loss"].append(avg_loss)
        history["train_acc"].append(avg_acc)
        history["gate_mean"].append(avg_gate)
        history["val_mAP"].append(val_metrics["mAP"])
        history["val_rank1"].append(val_metrics["rank1"])
        history["val_rank5"].append(val_metrics["rank5"])
        history["val_riic"].append(val_metrics["riic"])
        history["stage"].append(stage)
        history["lr"].append(cur_lr)

        print(
            f"Epoch {epoch + 1}/{total_epochs} [{stage}]: Loss={avg_loss:.4f}, Acc={avg_acc:.4f}, Gate={avg_gate:.3f} | "
            f"Val mAP={val_metrics['mAP']:.4f}, R1={val_metrics['rank1']:.4f}, "
            f"R5={val_metrics['rank5']:.4f}, RIIC={val_metrics['riic']:.4f}"
        )

        payload = {
            "epoch": epoch,
            "model_state_dict": teacher.state_dict(),
            "history": history,
            "val_metrics": val_metrics,
            "config": cfg,
            "fusion_type": cfg["model"]["fusion_type"],
            "vit_backbone": cfg["model"]["vit_backbone"],
            "embed_dim": int(cfg["model"]["embed_dim"]),
            "gait_part_dim": int(cfg["model"].get("gait_part_dim", 256)),
            "gait_arch": gait_arch,
            "gait_layers": list(gait_layers),
            "gait_channels": list(gait_channels),
            "gait_cosine_scale": gait_cosine_scale,
            "max_gate": float(cfg["model"].get("max_gate", 0.5)),
            "cosine_scale": float(cfg["model"].get("cosine_scale", 16.0)),
            "init_gate_logit": init_gate_logit,
            "grouping_mode": grouping_mode,
            "rgb_sequence_len": rgb_seq_len,
            "max_frame_gap": max_frame_gap,
            "eval_full_run": eval_full_run,
            "max_eval_frames": max_eval_frames,
            "stage2_mode": stage2_mode,
            "hard_visual_mining": hard_visual_mining,
            "num_classes": train_ds.num_classes,
            "oe2_ckpt": args.oe2_ckpt,
            "gait_ckpt": args.gait_ckpt,
        }
        torch.save(payload, os.path.join(ckpt_dir, "last.pth"))
        if run_val and val_metrics["mAP"] > best_map:
            best_map = val_metrics["mAP"]
            best_epoch = epoch
            torch.save(payload, os.path.join(ckpt_dir, "best.pth"))
            print(f"  -> New best Multimodal checkpoint saved (epoch {epoch + 1}, val_mAP={best_map:.4f})")

    run_meta = {
        "experiment": cfg["experiment"]["name"],
        "fusion_type": cfg["model"]["fusion_type"],
        "seed": seed,
        "index_csv": cfg["data"]["index_csv"],
        "index_csv_sha256": sha256_file(cfg["data"]["index_csv"]),
        "oe2_ckpt": args.oe2_ckpt,
        "gait_ckpt": args.gait_ckpt,
        "train_sequences": len(train_ds),
        "train_pids": train_ds.num_classes,
        "val_sequences": len(val_ds),
        "val_pids": val_ds.num_classes,
        "init_val_mAP": float(val_metrics_init["mAP"]),
        "best_epoch": best_epoch + 1,
        "best_val_mAP": float(best_map),
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_params": int(sum(p.numel() for p in teacher.parameters())),
        "device": get_device_label(device),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
    }
    with open(os.path.join(out_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)
    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
