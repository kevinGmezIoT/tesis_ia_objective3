import argparse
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

from data.gait3d_dataset import Gait3DPklDataset
from data.sampler import BalancedPKSampler
from losses.reid_losses import BatchAllTripletLoss, CrossEntropyLabelSmooth, SeparatePartTripletLoss
from models.gait_factory import build_gait_model
from utils.amp_compat import amp_autocast, get_device_label, make_grad_scaler, resolve_device
from utils.reid_metrics import calculate_inter_intra_ratio, calculate_probe_gallery_metrics


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_features(model, loader, device):
    model.eval()
    feats, part_feats, pids = [], [], []
    with torch.no_grad():
        for sil, _, meta in tqdm(loader, desc="[Gait3D Eval]", leave=False):
            sil = sil.to(device, non_blocking=True)
            out = model(sil, return_all=True)
            feats.append(out["embedding"].cpu())
            if "part_concat_embedding" in out:
                part_feats.append(out["part_concat_embedding"].cpu())
            pids.extend([int(p) for p in meta["person_id"]])
    p_cat = torch.cat(part_feats, dim=0) if part_feats else None
    return torch.cat(feats, dim=0), p_cat, pids


def main():
    parser = argparse.ArgumentParser(description="Pretrain GaitGL on Gait3D (open-set PROBE_SET validation).")
    parser.add_argument("--config", type=str, default="src/configs/gaitgl_gait3d_pretrain.yaml")
    parser.add_argument("--pkl-root", type=str, default=None, help="Path to Gait3D-sils-64-44-pkl directory")
    parser.add_argument("--split-json", type=str, default=None, help="Path to Gait3D.json")
    parser.add_argument("--output-root", type=str, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.pkl_root:
        cfg["data"]["pkl_root"] = args.pkl_root
    if args.split_json:
        cfg["data"]["split_json"] = args.split_json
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

    train_ds = Gait3DPklDataset(
        pkl_root=cfg["data"]["pkl_root"],
        split_json=cfg["data"]["split_json"],
        subset="train",
        sequence_len=cfg["data"]["sequence_len"],
        is_train=True,
        return_metadata=False,
    )
    probe_ds = Gait3DPklDataset(
        pkl_root=cfg["data"]["pkl_root"],
        split_json=cfg["data"]["split_json"],
        subset="probe",
        sequence_len=cfg["data"]["sequence_len"],
        is_train=False,
        return_metadata=True,
    )
    gallery_ds = Gait3DPklDataset(
        pkl_root=cfg["data"]["pkl_root"],
        split_json=cfg["data"]["split_json"],
        subset="gallery",
        sequence_len=cfg["data"]["sequence_len"],
        is_train=False,
        return_metadata=True,
    )

    overlap = set(train_ds.pids) & (set(probe_ds.pids) | set(gallery_ds.pids))
    if overlap:
        raise RuntimeError(f"Gait3D split leakage detected: {len(overlap)} overlapping PIDs")
    print(
        f"Gait3D open-set verified: train={len(train_ds)} seqs ({train_ds.num_classes} IDs), "
        f"probe={len(probe_ds)} seqs, gallery={len(gallery_ds)} seqs"
    )

    p_val = int(cfg["train"]["batch"]["P"])
    k_val = int(cfg["train"]["batch"]["K"])
    batch_size = p_val * k_val
    num_workers = int(cfg["data"].get("num_workers", 4))
    max_inst = cfg["data"].get("max_instances_per_pid", None)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=BalancedPKSampler(train_ds, batch_size, k_val, max_instances_per_pid=max_inst),
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    probe_loader = DataLoader(probe_ds, batch_size=64, shuffle=False, num_workers=num_workers)
    gallery_loader = DataLoader(gallery_ds, batch_size=64, shuffle=False, num_workers=num_workers)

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
    ).to(device)

    ce_loss_fn = CrossEntropyLabelSmooth(train_ds.num_classes, epsilon=float(cfg["loss"]["ce"]["label_smoothing"]))
    tri_global_fn = BatchAllTripletLoss(margin=float(cfg["loss"]["triplet"]["margin"]))
    tri_part_fn = SeparatePartTripletLoss(margin=float(cfg["loss"]["triplet"]["margin"]))

    opt_cfg = cfg["train"]["optimizer"]
    opt_type = str(opt_cfg.get("type", "adamw")).lower()
    base_lr = float(opt_cfg["lr"])
    param_groups = model.get_param_groups(base_lr=base_lr, backbone_lr_mult=float(opt_cfg.get("backbone_lr_mult", 1.0)))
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

    val_freq = int(cfg["train"].get("val_freq", 5))
    part_ce_w = float(cfg["loss"].get("part_ce_weight", 0.5))
    part_tri_w = float(cfg["loss"].get("part_tri_weight", 0.5))
    global_tri_w = float(cfg["loss"].get("global_tri_weight", 1.0))

    history = {"train_loss": [], "train_acc": [], "val_mAP": [], "val_rank1": [], "val_rank5": [], "val_riic": [], "lr": []}
    best_map = -1.0
    best_epoch = -1
    t0 = time.time()

    for epoch in range(total_epochs):
        model.train()
        tot_loss, tot_correct, tot_n, opt_steps_done = 0.0, 0, 0, 0
        pbar = tqdm(train_loader, desc=f"Gait3D Epoch {epoch + 1}/{total_epochs}")
        for step_idx, (sil, labels) in enumerate(pbar):
            sil = sil.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with amp_autocast(device.type, enabled=(device.type == "cuda")):
                out = model(sil, return_all=True)
                loss_g_ce = ce_loss_fn(out["global_logits"], labels)
                # Part logits: [B, 31, C]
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
        part_msg = ""
        if run_val:
            q_feat, q_part, q_pids = extract_features(model, probe_loader, device)
            g_feat, g_part, g_pids = extract_features(model, gallery_loader, device)
            metrics = calculate_probe_gallery_metrics(q_feat, q_pids, g_feat, g_pids, ranks=(1, 5, 10))
            all_feat = torch.cat([q_feat, g_feat], dim=0)
            all_p = q_pids + g_pids
            uid_map = {p: i for i, p in enumerate(sorted(set(all_p)))}
            riic, _, _ = calculate_inter_intra_ratio(all_feat, torch.tensor([uid_map[p] for p in all_p]))
            val_map, val_r1, val_r5, val_riic = metrics["mAP"], metrics["rank1"], metrics["rank5"], riic
            if q_part is not None and g_part is not None:
                pm = calculate_probe_gallery_metrics(q_part, q_pids, g_part, g_pids, ranks=(1, 5))
                part_msg = f" | Part4096 mAP={pm['mAP']:.4f}, R1={pm['rank1']:.4f}"
        else:
            val_map = history["val_mAP"][-1] if history["val_mAP"] else 0.0
            val_r1 = history["val_rank1"][-1] if history["val_rank1"] else 0.0
            val_r5 = history["val_rank5"][-1] if history["val_rank5"] else 0.0
            val_riic = history["val_riic"][-1] if history["val_riic"] else 0.0

        history["train_loss"].append(avg_loss)
        history["train_acc"].append(avg_acc)
        history["val_mAP"].append(val_map)
        history["val_rank1"].append(val_r1)
        history["val_rank5"].append(val_r5)
        history["val_riic"].append(val_riic)
        history["lr"].append(cur_lr)

        print(
            f"Epoch {epoch + 1}/{total_epochs}: Loss={avg_loss:.4f}, Acc={avg_acc:.4f} | "
            f"Gait3D Probe mAP={val_map:.4f}, R1={val_r1:.4f}, R5={val_r5:.4f}, RIIC={val_riic:.4f}{part_msg}"
        )

        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "history": history,
            "val_metrics": {"mAP": val_map, "rank1": val_r1, "rank5": val_r5, "riic": val_riic},
            "config": cfg,
            "num_classes": train_ds.num_classes,
            "embed_dim": int(cfg["model"]["embed_dim"]),
            "part_dim": int(cfg["model"].get("part_dim", 256)),
            "gait_arch": gait_arch,
            "layers": list(gait_layers),
            "channels": list(gait_channels),
            "cosine_scale": gait_cosine_scale,
        }
        torch.save(payload, os.path.join(ckpt_dir, "last.pth"))
        if run_val and val_map > best_map:
            best_map = val_map
            best_epoch = epoch
            torch.save(payload, os.path.join(ckpt_dir, "best.pth"))
            print(f"  -> Saved new best Gait3D checkpoint (epoch {epoch + 1}, mAP={best_map:.4f})")

    run_meta = {
        "experiment": cfg["experiment"]["name"],
        "seed": seed,
        "elapsed_seconds": round(time.time() - t0, 2),
        "best_epoch": best_epoch + 1,
        "best_val_mAP": float(best_map),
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
