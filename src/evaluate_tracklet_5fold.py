import argparse
from collections import defaultdict
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
from tqdm import tqdm

from aggregate_5fold import compute_paired_stats, mean_std
from data.gait_dataset import normalize_sgreid_dataframe, sample_temporal_indices
from models.visual_adapter import ViTVisualAdapter
from utils.amp_compat import resolve_device
from utils.reid_metrics import calculate_inter_intra_ratio, calculate_reid_metrics, parse_cam_ids


class _OE2TestRGBDataset(Dataset):
    def __init__(self, index_csv: str, data_root: str, sequence_len: int = 16, image_size=(256, 128)):
        df = pd.read_csv(index_csv)
        self.df = normalize_sgreid_dataframe(df, split="test")
        self.data_root = Path(data_root)
        self.sequence_len = int(sequence_len)
        self.transform = T.Compose(
            [
                T.Resize(tuple(image_size), interpolation=T.InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rgb_rel = str(row["frames_dir"]).replace("\\", "/")
        frame_paths = sorted(glob.glob(os.path.join(str(self.data_root / rgb_rel), "*.jpg")))
        if not frame_paths:
            raise ValueError(f"No RGB frames found in {self.data_root / rgb_rel}")
        indices = sample_temporal_indices(len(frame_paths), self.sequence_len, is_train=False)
        frames = []
        for i in indices:
            with Image.open(frame_paths[int(i)]) as im:
                frames.append(self.transform(im.convert("RGB")))
        return (
            torch.stack(frames, dim=0),
            int(row["person_id"]),
            str(row["cam_id"]),
            str(row["sequence_id"]),
        )


def extract_oe2_fold_embeddings(
    fold_csv: Path,
    oe2_ckpt: Path,
    data_root: str,
    out_npz: Path,
    device: torch.device,
    backbone_name: str = "vit_small_patch16_224",
    num_workers: int = 4,
):
    ds = _OE2TestRGBDataset(str(fold_csv), data_root=data_root, sequence_len=16, image_size=(256, 128))
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=num_workers)

    model = ViTVisualAdapter(
        backbone_name=backbone_name,
        pretrained=False,
        embed_dim=512,
        num_classes=0,
        dropout=0.1,
        img_size=(256, 128),
    )
    model.load_oe2_checkpoint(str(oe2_ckpt), map_location=device)
    model = model.to(device).eval()

    all_embs, all_pids, all_cams, all_sids = [], [], [], []
    with torch.no_grad():
        for rgb, pids, cams, sids in tqdm(loader, desc=f"[OE2 Extract {fold_csv.stem}]"):
            out = model.forward_sequence(rgb.to(device))
            all_embs.append(out["e_visual"].cpu().numpy())
            all_pids.extend([int(p) for p in pids])
            all_cams.extend(parse_cam_ids(cams))
            all_sids.extend([str(s) for s in sids])

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        embeddings=np.concatenate(all_embs, axis=0).astype(np.float32),
        person_id=np.asarray(all_pids, dtype=np.int64),
        cam_id=np.asarray(all_cams, dtype=np.int64),
        sequence_id=np.array(all_sids),
    )
    print(f"Saved OE2 test embeddings -> {out_npz} ({len(all_sids)} seqs)")


def evaluate_tracklet_fold(
    npz_path: Path,
    sid_to_trk: dict[str, tuple[str, int, int]] | None,
    amb_pairs_df: pd.DataFrame | None,
) -> dict:
    arr = np.load(npz_path)
    embs = arr["embeddings"]
    pids = arr["person_id"]
    cams = arr["cam_id"]
    sids = arr["sequence_id"]
    has_trk_col = "tracklet_key" in arr and all(str(x) != "" for x in arr["tracklet_key"])

    by_trk = defaultdict(list)
    if has_trk_col:
        tkeys = arr["tracklet_key"]
        for i in range(len(pids)):
            by_trk[str(tkeys[i])].append((embs[i], int(pids[i]), int(cams[i]), int(pids[i]), int(cams[i])))
    else:
        for i, sid in enumerate(sids):
            sid_s = str(sid)
            if sid_to_trk is None or sid_s not in sid_to_trk:
                raise KeyError(f"sequence_id '{sid_s}' missing in fold CSV and no 'tracklet_key' in {npz_path}.")
            trk_key, pid_csv, cam_csv = sid_to_trk[sid_s]
            by_trk[trk_key].append((embs[i], int(pids[i]), int(cams[i]), pid_csv, cam_csv))

    trk_keys, t_embs, t_pids, t_cams = [], [], [], []
    cycle_counts = []
    for tk in sorted(by_trk.keys()):
        items = by_trk[tk]
        vec = np.mean([it[0] for it in items], axis=0)
        norm = float(np.linalg.norm(vec))
        vec = vec / norm if norm > 1e-12 else vec
        trk_keys.append(tk)
        t_embs.append(vec)
        t_pids.append(items[0][1])
        t_cams.append(items[0][2])
        cycle_counts.append(len(items))

    t_feat = torch.from_numpy(np.stack(t_embs).astype(np.float32))
    reid = calculate_reid_metrics(
        t_feat, t_pids, t_cams, t_feat, t_pids, t_cams, ranks=(1, 5, 10), return_per_query=True
    )
    uid_map = {p: i for i, p in enumerate(sorted(set(t_pids)))}
    riic, inter_d, intra_d = calculate_inter_intra_ratio(
        t_feat, torch.tensor([uid_map[p] for p in t_pids], dtype=torch.long)
    )

    per_pid_aps = defaultdict(list)
    for q_idx, ap_val in zip(reid["valid_query_indices"], reid["per_query_ap"]):
        per_pid_aps[int(t_pids[q_idx])].append(float(ap_val))
    per_pid_ap = {
        pid: (float(np.mean(vals)), int(len(vals))) for pid, vals in sorted(per_pid_aps.items())
    }
    macro_map = float(np.mean([v[0] for v in per_pid_ap.values()])) if per_pid_ap else 0.0

    amb_res = {}
    if amb_pairs_df is not None and not amb_pairs_df.empty:
        test_pid_set = set(t_pids)
        both_pairs = amb_pairs_df[
            amb_pairs_df["person_global_id_x"].isin(test_pid_set)
            & amb_pairs_df["person_global_id_y"].isin(test_pid_set)
        ]
        amb_pids_both = sorted(
            set(both_pairs["person_global_id_x"].tolist() + both_pairs["person_global_id_y"].tolist())
        )
        amb_res["pids_both_in_test"] = amb_pids_both
        if len(amb_pids_both) >= 2:
            mask_b = np.array([p in amb_pids_both for p in t_pids])
            q_feat = t_feat[mask_b]
            q_pids = [t_pids[i] for i, m in enumerate(mask_b) if m]
            q_cams = [t_cams[i] for i, m in enumerate(mask_b) if m]
            reid_amb = calculate_reid_metrics(
                q_feat, q_pids, q_cams, t_feat, t_pids, t_cams, ranks=(1, 5, 10)
            )

            partner_map = defaultdict(set)
            for _, row_p in both_pairs.iterrows():
                px, py = int(row_p["person_global_id_x"]), int(row_p["person_global_id_y"])
                partner_map[px].add(py)
                partner_map[py].add(px)

            distmat = torch.cdist(t_feat, t_feat).cpu().numpy()
            pids_arr = np.asarray(t_pids)
            cams_arr = np.asarray(t_cams)
            tot_pq, r1_err, partner_conf = 0, 0, 0
            for i in range(len(t_pids)):
                qp = int(t_pids[i])
                if qp not in partner_map:
                    continue
                keep = ~((pids_arr == qp) & (cams_arr == t_cams[i]))
                if not np.any(pids_arr[keep] == qp):
                    continue
                valid_gal = np.flatnonzero(keep)
                best_idx = valid_gal[int(np.argmin(distmat[i, valid_gal]))]
                pred_p = int(t_pids[best_idx])
                tot_pq += 1
                if pred_p != qp:
                    r1_err += 1
                    if pred_p in partner_map[qp]:
                        partner_conf += 1

            amb_res.update(
                {
                    "mAP": float(reid_amb["mAP"]),
                    "rank1": float(reid_amb["rank1"]),
                    "rank5": float(reid_amb["rank5"]),
                    "total_queries": int(tot_pq),
                    "rank1_errors": int(r1_err),
                    "partner_rank1_confusions": int(partner_conf),
                    "partner_confusion_rate": float(partner_conf / tot_pq) if tot_pq > 0 else 0.0,
                }
            )

    return {
        "mAP_micro": float(reid["mAP"]),
        "mAP_macro": macro_map,
        "rank1": float(reid["rank1"]),
        "rank5": float(reid["rank5"]),
        "rank10": float(reid["rank10"]),
        "riic": float(riic),
        "num_tracklets": len(trk_keys),
        "mean_cycles_per_tracklet": float(np.mean(cycle_counts)),
        "per_pid_ap": per_pid_ap,
        "ambiguous": amb_res,
    }


def main():
    parser = argparse.ArgumentParser(description="5-fold tracklet-level Re-ID evaluation comparing OE2 vs OE3.")
    parser.add_argument("--exp-root", type=str, default="outputs/oe3_sgreid_5fold")
    parser.add_argument("--splits-dir", type=str, default="processed/splits_5fold")
    parser.add_argument("--ambiguous-pairs-csv", type=str, default="inputs/confirmed_ambiguous_identity_pairs.csv")
    parser.add_argument("--extract-oe2", action="store_true", help="Extract OE2 vit_small_sgreid embeddings first.")
    parser.add_argument("--oe2-root", type=str, default=None)
    parser.add_argument("--oe2-exp-name", type=str, default="vit_small_sgreid")
    parser.add_argument("--oe2-backbone", type=str, default="vit_small_patch16_224")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    exp_root = Path(args.exp_root)
    splits_dir = Path(args.splits_dir)
    amb_df = pd.read_csv(args.ambiguous_pairs_csv) if os.path.isfile(args.ambiguous_pairs_csv) else None

    if args.extract_oe2:
        if not args.oe2_root or not args.data_root:
            raise ValueError("--oe2-root and --data-root are required with --extract-oe2")
        device = resolve_device(args.device)
        for k in range(5):
            fold_csv = splits_dir / f"fold_{k}.csv"
            oe2_ckpt = Path(args.oe2_root) / f"fold_{k}" / args.oe2_exp_name / "checkpoints" / "best.pth"
            out_npz = exp_root / f"fold_{k}" / f"oe2_{args.oe2_exp_name}" / "embeddings_test.npz"
            if not oe2_ckpt.is_file():
                raise FileNotFoundError(f"Missing OE2 checkpoint: {oe2_ckpt}")
            extract_oe2_fold_embeddings(
                fold_csv=fold_csv,
                oe2_ckpt=oe2_ckpt,
                data_root=args.data_root,
                out_npz=out_npz,
                device=device,
                backbone_name=args.oe2_backbone,
            )

    model_order_pref = [
        f"oe2_{args.oe2_exp_name}",
        "gaitgl_sgreid_scratch",
        "gaitgl_gait3d_ft_sgreid",
        "deepgaitv2_sgreid_scratch",
        "deepgaitv2_gait3d_ft_sgreid",
        "multimodal_concat_mlp_sgreid",
        "multimodal_cross_attn_sgreid",
        "multimodal_late_fusion_sgreid",
        "multimodal_concat_mlp_deepgaitv2",
        "multimodal_cross_attn_deepgaitv2",
        "multimodal_late_fusion_deepgaitv2",
    ]

    found_models = set()
    fold_indices = []
    for k in range(5):
        fdir = exp_root / f"fold_{k}"
        if not fdir.is_dir():
            continue
        has_any = False
        for sub in sorted(fdir.iterdir()):
            if sub.is_dir() and (sub / "embeddings_test.npz").is_file():
                found_models.add(sub.name)
                has_any = True
        if has_any:
            fold_indices.append(k)

    ordered_models = [m for m in model_order_pref if m in found_models] + sorted(
        found_models - set(model_order_pref)
    )
    if not ordered_models:
        raise FileNotFoundError(f"No embeddings_test.npz files found under {exp_root}")

    sid_maps = {}
    for k in fold_indices:
        df_k = normalize_sgreid_dataframe(pd.read_csv(splits_dir / f"fold_{k}.csv"), split="test")
        cams_int = parse_cam_ids(df_k["cam_id"].tolist())
        m = {}
        for idx, row in df_k.iterrows():
            trk_key = f"{int(row['person_id'])}_{row['scene']}_{row['cam_id']}_t{int(row['tracklet_index'])}"
            m[str(row["sequence_id"])] = (trk_key, int(row["person_id"]), int(cams_int[idx]))
        sid_maps[k] = m

    models_summary = {}
    oof_pid_maps = {m: {} for m in ordered_models}
    amb_pid_set = set()
    rows = []

    for m in ordered_models:
        f_res = []
        tot_amb_conf, tot_amb_err, tot_amb_q = 0, 0, 0
        for k in fold_indices:
            npz_p = exp_root / f"fold_{k}" / m / "embeddings_test.npz"
            if not npz_p.is_file():
                continue
            r = evaluate_tracklet_fold(npz_p, sid_maps[k], amb_df)
            f_res.append((k, r))
            for pid, (ap_v, n_q) in r["per_pid_ap"].items():
                oof_pid_maps[m][pid] = (k, ap_v, n_q)
            amb = r["ambiguous"]
            amb_pid_set.update(amb.get("pids_both_in_test", []))
            if "total_queries" in amb:
                tot_amb_conf += amb["partner_rank1_confusions"]
                tot_amb_err += amb["rank1_errors"]
                tot_amb_q += amb["total_queries"]

        models_summary[m] = {
            "n_folds": len(f_res),
            "total_tracklets_oof": int(sum(r["num_tracklets"] for _, r in f_res)),
            "mAP_micro": mean_std([r["mAP_micro"] for _, r in f_res]),
            "mAP_macro": mean_std([r["mAP_macro"] for _, r in f_res]),
            "rank1": mean_std([r["rank1"] for _, r in f_res]),
            "rank5": mean_std([r["rank5"] for _, r in f_res]),
            "rank10": mean_std([r["rank10"] for _, r in f_res]),
            "riic": mean_std([r["riic"] for _, r in f_res]),
            "ambiguous_mAP": mean_std([r["ambiguous"]["mAP"] for _, r in f_res if "mAP" in r["ambiguous"]]),
            "ambiguous_rank1": mean_std([r["ambiguous"]["rank1"] for _, r in f_res if "rank1" in r["ambiguous"]]),
            "ambiguous_partner_conf_rate": mean_std(
                [r["ambiguous"]["partner_confusion_rate"] for _, r in f_res if "partner_confusion_rate" in r["ambiguous"]]
            ),
            "cumulative_partner_confusions": int(tot_amb_conf),
            "cumulative_ambig_rank1_errors": int(tot_amb_err),
            "cumulative_ambig_tracklets": int(tot_amb_q),
        }
        ms = models_summary[m]
        rows.append(
            {
                "model": m,
                "n_folds": ms["n_folds"],
                "oof_tracklets": ms["total_tracklets_oof"],
                "mAP_micro_mean": ms["mAP_micro"]["mean"],
                "mAP_micro_std": ms["mAP_micro"]["std"],
                "mAP_macro_mean": ms["mAP_macro"]["mean"],
                "mAP_macro_std": ms["mAP_macro"]["std"],
                "rank1_mean": ms["rank1"]["mean"],
                "rank1_std": ms["rank1"]["std"],
                "rank5_mean": ms["rank5"]["mean"],
                "riic_mean": ms["riic"]["mean"],
                "ambig_mAP_mean": ms["ambiguous_mAP"]["mean"],
                "ambig_rank1_mean": ms["ambiguous_rank1"]["mean"],
                "partner_conf_rate_mean": ms["ambiguous_partner_conf_rate"]["mean"],
                "partner_conf_count": ms["cumulative_partner_confusions"],
            }
        )

    paired_all, paired_amb = [], []
    for i in range(len(ordered_models)):
        for j in range(i + 1, len(ordered_models)):
            ma, mb = ordered_models[j], ordered_models[i]
            common = sorted(set(oof_pid_maps[ma].keys()) & set(oof_pid_maps[mb].keys()))
            if len(common) >= 2:
                res = compute_paired_stats(
                    np.array([oof_pid_maps[ma][p][1] for p in common]),
                    np.array([oof_pid_maps[mb][p][1] for p in common]),
                    ma,
                    mb,
                )
                if res:
                    paired_all.append(res)
            common_amb = sorted(set(common) & amb_pid_set)
            if len(common_amb) >= 2:
                res_a = compute_paired_stats(
                    np.array([oof_pid_maps[ma][p][1] for p in common_amb]),
                    np.array([oof_pid_maps[mb][p][1] for p in common_amb]),
                    ma,
                    mb,
                )
                if res_a:
                    paired_amb.append(res_a)

    pd.DataFrame(rows).to_csv(exp_root / "summary_tracklet_5fold_table.csv", index=False)
    with open(exp_root / "summary_tracklet_5fold.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "folds": fold_indices,
                "models": models_summary,
                "paired_tests_all_oof_pids": paired_all,
                "paired_tests_ambiguous_pids": paired_amb,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    all_pids = sorted({p for m in ordered_models for p in oof_pid_maps[m].keys()})
    pid_rows = []
    for pid in all_pids:
        r = {"person_id": pid, "is_complete_ambig_pair": pid in amb_pid_set}
        for m in ordered_models:
            r[f"ap_{m}"] = oof_pid_maps[m][pid][1] if pid in oof_pid_maps[m] else np.nan
        pid_rows.append(r)
    pd.DataFrame(pid_rows).to_csv(exp_root / "per_pid_tracklet_oof_5fold.csv", index=False)

    print("\n=== TRACKLET-LEVEL 5-FOLD SUMMARY ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== PAIRED TESTS (ALL OOF PIDS) ===")
    for t in paired_all:
        print(f"  {t['comparison']}: n={t['n']}, diff={t['mean_diff']:+.4f}, wins={t['wins_a_over_b']}/{t['n']}, wilcoxon_p={t['wilcoxon_pvalue']}")
    print("\n=== PAIRED TESTS (COMPLETE AMBIGUOUS PAIRS) ===")
    for t in paired_amb:
        print(f"  {t['comparison']}: n={t['n']}, diff={t['mean_diff']:+.4f}, wins={t['wins_a_over_b']}/{t['n']}, wilcoxon_p={t['wilcoxon_pvalue']}")


if __name__ == "__main__":
    main()
