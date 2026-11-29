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

from data.gait_dataset import SGREIDGaitDataset
from data.sampler import BalancedPKSampler
from losses.reid_losses import BatchAllTripletLoss, CrossEntropyLabelSmooth, SeparatePartTripletLoss
from models.gait_factory import build_gait_model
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


def resolve_freeze_stage(epoch: int, pf_cfg: dict) -> str:
    if not pf_cfg or not pf_cfg.get("enabled", False):
        return "full"
    freeze_epochs = int(pf_cfg.get("freeze_epochs", 0))
    partial_epochs = int(pf_cfg.get("partial_unfreeze_epochs", freeze_epochs))
    if epoch < freeze_epochs:
        return "head_only"
    if epoch < partial_epochs:
        return "partial"
    return "full"


def evaluate_val_reid(model, val_loader, device):
    model.eval()
    feats, pids, camids = [], [], []
    with torch.no_grad():
        for sil, _, meta in tqdm(val_loader, desc="[Val GaitGL Re-ID]", leave=False):
            sil = sil.to(device, non_blocking=True)
            emb = model(sil, return_all=False)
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
    parser = argparse.ArgumentParser(description="Train GaitGL on SGREID open-set fold (scratch or Gait3D fine-tune).")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--index-csv", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--sil-cache-dir", type=str, default=None)
    parser.add_argument("--pretrained-ckpt", type=str, default=None)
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
    if args.pretrained_ckpt:
        cfg["model"]["pretrained_ckpt"] = args.pretrained_ckpt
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

    train_ds = SGREIDGaitDataset(
        index_csv=cfg["data"]["index_csv"],
        data_root=cfg["data"]["root"],
        sil_cache_dir=cfg["data"].get("sil_cache_dir"),
        split="train",
        sequence_len=int(cfg["data"]["sequence_len"]),
        is_train=True,
        exclude_unreliable=bool(cfg["data"].get("exclude_unreliable_train", True)),
        return_metadata=False,
        grouping_mode=grouping_mode,
        max_frame_gap=max_frame_gap,
        eval_full_run=False,
        max_eval_frames=max_eval_frames,
    )
    val_ds = SGREIDGaitDataset(
        index_csv=cfg["data"]["index_csv"],
        data_root=cfg["data"]["root"],
        sil_cache_dir=cfg["data"].get("sil_cache_dir"),
        split="val",
        sequence_len=int(cfg["data"]["sequence_len"]),
        is_train=False,
        exclude_unreliable=False,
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
        f"Open-set verified [{grouping_mode}]: train={len(train_ds)} ({train_ds.num_classes} IDs), "
        f"val={len(val_ds)} ({val_ds.num_classes} IDs)"
    )

    p_val = int(cfg["train"]["batch"]["P"])
    k_val = int(cfg["train"]["batch"]["K"])
    batch_size = p_val * k_val
    num_workers = int(cfg["data"].get("num_workers", 4))
    max_inst = cfg["data"].get("max_instances_per_pid", 32)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=BalancedPKSampler(train_ds, batch_size, k_val, max_instances_per_pid=max_inst),
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    val_bs = 1 if eval_full_run else max(32, batch_size)
    val_loader = DataLoader(val_ds, batch_size=val_bs, shuffle=False, num_workers=num_workers)

    gait_arch = str(cfg["model"].get("gait_arch", "gaitgl"))
    gait_layers = tuple(cfg["model"].get("layers", [1, 4, 4, 1]))
    gait_channels = tuple(cfg["model"].get("channels", [64, 128, 256, 512]))
    gait_cosine_scale = float(cfg["model"].get("cosine_scale", 16.0))

    model = build_gait_model(
        gait_arch=gait_arch,
        part_dim=int(cfg["model"].get("part_dim", 256)),
        embed_dim=int(cfg["model"].get("embed_dim", 512)),
        num_classes=train_ds.num_classes,
        use_bn3d=bool(cfg["model"].get("use_bn3d", True)),
        dropout=float(cfg["model"].get("dropout", 0.1)),
        layers=gait_layers,
        channels=gait_channels,
        cosine_scale=gait_cosine_scale,
    )
    ckpt_in = cfg["model"].get("pretrained_ckpt")
    if ckpt_in:
        model.load_pretrained_weights(ckpt_in, map_location="cpu")
    model = model.to(device)

    ce_loss_fn = CrossEntropyLabelSmooth(train_ds.num_classes, epsilon=float(cfg["loss"]["ce"]["label_smoothing"]))
    tri_global_fn = BatchAllTripletLoss(margin=float(cfg["loss"]["triplet"]["margin"]))
    tri_part_fn = SeparatePartTripletLoss(margin=float(cfg["loss"]["triplet"]["margin"]))

    opt_cfg = cfg["train"]["optimizer"]
    opt_type = str(opt_cfg.get("type", "adamw")).lower()
    base_lr = float(opt_cfg["lr"])
    backbone_mult = float(opt_cfg.get("backbone_lr_mult", 0.2 if ckpt_in else 1.0))
    param_groups = model.get_param_groups(base_lr=base_lr, backbone_lr_mult=backbone_mult, include_frozen=True)
    if opt_type == "sgd":
        optimizer = optim.SGD(
            param_groups,
            lr=base_lr,
            momentum=float(opt_cfg.get("momentum", 0.9)),
            weight_decay=float(opt_cfg.get("weight_decay", 5e-4)),
            nesterov=bool(opt_cfg.get("nesterov", True)),
        )
    else:
        optimizer = optim.AdamW(
            param_groups,
            lr=base_lr,
            weight_decay=float(opt_cfg.get("weight_decay", 5e-4)),
        )

    total_epochs = int(cfg["train"]["epochs"])
    warmup_epochs = int(cfg["train"].get("warmup_epochs", 3))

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

    pf_cfg = cfg["train"].get("progressive_finetune", {})
    val_freq = int(cfg["train"].get("val_freq", 1))
    part_ce_w = float(cfg["loss"].get("part_ce_weight", 0.5))
    part_tri_w = float(cfg["loss"].get("part_tri_weight", 0.5))
    global_tri_w = float(cfg["loss"].get("global_tri_weight", 1.0))

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_mAP": [],
        "val_rank1": [],
        "val_rank5": [],
        "val_riic": [],
        "lr": [],
        "freeze_stage": [],
    }
    best_map = -1.0
    best_epoch = -1
    t0 = time.time()

    for epoch in range(total_epochs):
        stage = resolve_freeze_stage(epoch, pf_cfg)
        model.set_freeze_stage(stage)
        model.train()

        tot_loss, tot_correct, tot_n, opt_steps_done = 0.0, 0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{total_epochs} [{stage}]")
        for step_idx, (sil, labels) in enumerate(pbar):
            sil = sil.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with amp_autocast(device.type, enabled=(device.type == "cuda")):
                out = model(sil, return_all=True)
                loss_g_ce = ce_loss_fn(out["global_logits"], labels)
                n_b, n_bins, n_c = out["part_logits"].shape
                loss_p_ce = ce_loss_fn(
                    out["part_logits"].reshape(n_b * n_bins, n_c),
                    labels.unsqueeze(1).repeat(1, n_bins).reshape(-1),
                )
                loss_g_tri = tri_global_fn(F.normalize(out["global_raw"], p=2, dim=-1), labels)
                loss_p_tri = tri_part_fn(out["part_raw"], labels)
                loss = loss_g_ce + part_ce_w * loss_p_ce + global_tri_w * loss_g_tri + part_tri_w * loss_p_tri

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
            tot_correct += (out["global_logits"].argmax(dim=1) == labels).sum().item()
            tot_n += labels.size(0)
            pbar.set_postfix({"loss": f"{tot_loss / (step_idx + 1):.3f}", "acc": f"{tot_correct / max(1, tot_n):.3f}"})

        cur_lr = optimizer.param_groups[-1]["lr"]
        if opt_steps_done > 0:
            scheduler.step()

        avg_loss = tot_loss / max(1, len(train_loader))
        avg_acc = tot_correct / max(1, tot_n)

        run_val = ((epoch + 1) % val_freq == 0) or (epoch + 1 == total_epochs)
        if run_val:
            val_metrics = evaluate_val_reid(model, val_loader, device)
        else:
            val_metrics = {
                "mAP": history["val_mAP"][-1] if history["val_mAP"] else 0.0,
                "rank1": history["val_rank1"][-1] if history["val_rank1"] else 0.0,
                "rank5": history["val_rank5"][-1] if history["val_rank5"] else 0.0,
                "riic": history["val_riic"][-1] if history["val_riic"] else 0.0,
            }

        history["train_loss"].append(avg_loss)
        history["train_acc"].append(avg_acc)
        history["val_mAP"].append(val_metrics["mAP"])
        history["val_rank1"].append(val_metrics["rank1"])
        history["val_rank5"].append(val_metrics["rank5"])
        history["val_riic"].append(val_metrics["riic"])
        history["lr"].append(cur_lr)
        history["freeze_stage"].append(stage)

        print(
            f"Epoch {epoch + 1}/{total_epochs} [{stage}]: Loss={avg_loss:.4f}, Acc={avg_acc:.4f} | "
            f"Val mAP={val_metrics['mAP']:.4f}, R1={val_metrics['rank1']:.4f}, "
            f"R5={val_metrics['rank5']:.4f}, RIIC={val_metrics['riic']:.4f}"
        )

        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "history": history,
            "val_metrics": val_metrics,
            "config": cfg,
            "num_classes": train_ds.num_classes,
            "embed_dim": int(cfg["model"]["embed_dim"]),
            "part_dim": int(cfg["model"].get("part_dim", 256)),
            "gait_arch": gait_arch,
            "layers": list(gait_layers),
            "channels": list(gait_channels),
            "cosine_scale": gait_cosine_scale,
            "grouping_mode": grouping_mode,
            "max_frame_gap": max_frame_gap,
            "eval_full_run": eval_full_run,
            "max_eval_frames": max_eval_frames,
        }
        torch.save(payload, os.path.join(ckpt_dir, "last.pth"))
        if run_val and val_metrics["mAP"] > best_map:
            best_map = val_metrics["mAP"]
            best_epoch = epoch
            torch.save(payload, os.path.join(ckpt_dir, "best.pth"))
            print(f"  -> New best GaitGL checkpoint saved (epoch {epoch + 1}, val_mAP={best_map:.4f})")

    run_meta = {
        "experiment": cfg["experiment"]["name"],
        "seed": seed,
        "index_csv": cfg["data"]["index_csv"],
        "index_csv_sha256": sha256_file(cfg["data"]["index_csv"]),
        "pretrained_ckpt": ckpt_in,
        "train_sequences": len(train_ds),
        "train_pids": train_ds.num_classes,
        "val_sequences": len(val_ds),
        "val_pids": val_ds.num_classes,
        "best_epoch": best_epoch + 1,
        "best_val_mAP": float(best_map),
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_params": int(sum(p.numel() for p in model.parameters())),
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
