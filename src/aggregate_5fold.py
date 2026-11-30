import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def canonical_model_key(exp_dir_name: str, eval_data: dict) -> str:
    name = eval_data.get("experiment_name") or exp_dir_name
    return re.sub(r"_fold\d+$", "", name)


def _load_single_fold_dir(fdir: str, filter_models: set[str] | None = None) -> dict:
    fold_models = {}
    if not os.path.isdir(fdir):
        return fold_models
    for sub in sorted(os.listdir(fdir)):
        mdir = os.path.join(fdir, sub)
        if not os.path.isdir(mdir):
            continue
        eval_files = sorted(glob.glob(os.path.join(mdir, "categorized_eval_*.json")))
        if not eval_files:
            continue
        with open(eval_files[0], "r", encoding="utf-8") as f:
            eval_data = json.load(f)
        model_key = canonical_model_key(sub, eval_data)
        if filter_models is not None and model_key not in filter_models:
            continue

        npz_files = sorted(glob.glob(os.path.join(mdir, "per_query_ap_*.npz")))
        per_query = None
        if npz_files:
            arr = np.load(npz_files[0])
            per_query = {
                "sequence_id": arr["sequence_id"].tolist(),
                "ap": arr["ap"].astype(np.float64).tolist(),
                "person_id": arr["person_id"].astype(np.int64).tolist() if "person_id" in arr else None,
            }
        fold_models[model_key] = {"dir": mdir, "eval": eval_data, "per_query": per_query}
    return fold_models


def load_fold_experiments(exp_root: str, oe2_root: str | None = None, oe2_baseline_key: str = "vit_small_sgreid"):
    fold_dirs = sorted(
        [
            d
            for d in glob.glob(os.path.join(exp_root, "fold_*"))
            if os.path.isdir(d) and re.search(r"fold_(\d+)$", d)
        ],
        key=lambda p: int(re.search(r"fold_(\d+)$", p).group(1)),
    )

    folds = {}
    for fdir in fold_dirs:
        fold_idx = int(re.search(r"fold_(\d+)$", fdir).group(1))
        fold_models = _load_single_fold_dir(fdir)

        if oe2_root:
            oe2_fdir = os.path.join(oe2_root, f"fold_{fold_idx}")
            oe2_models = _load_single_fold_dir(oe2_fdir, filter_models={oe2_baseline_key})
            for k, v in oe2_models.items():
                fold_models[f"oe2_{k}"] = v

        if fold_models:
            folds[fold_idx] = fold_models
    return folds


def mean_std(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "std": None, "n": 0, "values": []}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0,
        "n": int(len(arr)),
        "values": [float(v) for v in arr],
    }


def extract_per_pid_ap(exp_entry: dict) -> dict[int, tuple[float, int]]:
    ev = exp_entry["eval"]
    if isinstance(ev.get("per_pid_ap"), dict) and ev["per_pid_ap"]:
        return {int(pid): (float(info["ap"]), int(info.get("n_queries", 0))) for pid, info in ev["per_pid_ap"].items()}
    pq = exp_entry.get("per_query")
    if pq and pq.get("person_id") is not None:
        by_pid = {}
        for pid, ap in zip(pq["person_id"], pq["ap"]):
            by_pid.setdefault(int(pid), []).append(float(ap))
        return {pid: (float(np.mean(vals)), len(vals)) for pid, vals in by_pid.items()}
    return {}


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running = max(running, val)
        adj[orig_i] = running
    return adj


def compute_paired_stats(a_vals: np.ndarray, b_vals: np.ndarray, label_a: str, label_b: str) -> dict | None:
    if len(a_vals) < 2:
        return None
    diff = a_vals - b_vals
    if np.allclose(diff, 0.0):
        t_stat, t_p = 0.0, 1.0
        w_stat, w_p = 0.0, 1.0
    else:
        std_d = float(np.std(diff, ddof=1))
        if std_d == 0.0:
            t_stat, t_p = None, None
        else:
            t_s, t_pv = stats.ttest_rel(a_vals, b_vals)
            t_stat = float(t_s) if np.isfinite(t_s) else None
            t_p = float(t_pv) if np.isfinite(t_pv) else None
        w_stat, w_p = stats.wilcoxon(a_vals, b_vals)
        w_stat = float(w_stat) if np.isfinite(w_stat) else None
        w_p = float(w_p) if np.isfinite(w_p) else None
    return {
        "comparison": f"{label_a} vs {label_b}",
        "n": int(len(a_vals)),
        "mean_a": float(np.mean(a_vals)),
        "mean_b": float(np.mean(b_vals)),
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff, ddof=1)) if len(diff) >= 2 else 0.0,
        "wins_a_over_b": int(np.sum(diff > 0)),
        "ties": int(np.sum(np.isclose(diff, 0.0))),
        "wins_b_over_a": int(np.sum(diff < 0)),
        "paired_t_stat": t_stat,
        "paired_t_pvalue": t_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": w_p,
    }


def main():
    parser = argparse.ArgumentParser(description="Aggregate 5-fold open-set OE3 results (and compare against OE2 baseline).")
    parser.add_argument("--exp-root", type=str, default="outputs/oe3_sgreid_5fold")
    parser.add_argument("--oe2-root", type=str, default=None, help="Optional OE2 5-fold root to include ViT-Small RGB baseline.")
    parser.add_argument("--oe2-baseline-key", type=str, default="vit_small_sgreid")
    args = parser.parse_args()

    folds = load_fold_experiments(args.exp_root, oe2_root=args.oe2_root, oe2_baseline_key=args.oe2_baseline_key)
    if not folds:
        print(f"No completed fold evaluations found in {args.exp_root}")
        return

    fold_indices = sorted(folds.keys())
    raw_keys = sorted({m for f in fold_indices for m in folds[f].keys()})

    def model_sort_key(m: str):
        ml = m.lower()
        if ml.startswith("oe2_"):
            return (0, ml)
        if "scratch" in ml:
            return (1, ml)
        if ("gait3d" in ml or "gaitgl" in ml or "deepgait" in ml) and "fusion" not in ml and "multimodal" not in ml:
            return (2, ml)
        if "concat" in ml:
            return (3, ml)
        if "cross" in ml:
            return (4, ml)
        if "late_fusion" in ml:
            return (5, ml)
        return (6, ml)

    all_model_keys = sorted(raw_keys, key=model_sort_key)

    models_summary = {}
    oof_pid_maps: dict[str, dict[int, tuple[int, float, int]]] = {m: {} for m in all_model_keys}
    oof_query_maps: dict[str, dict[str, float]] = {m: {} for m in all_model_keys}
    csv_rows = []

    for m in all_model_keys:
        per_fold_entries = [(f, folds[f][m]) for f in fold_indices if m in folds[f]]
        micro_maps, macro_maps = [], []
        r1s, r5s, r10s, riics, lats = [], [], [], [], []
        illum_vals = {k: [] for k in ["baja", "media_baja", "media_alta", "alta"]}
        occl_vals = {k: [] for k in ["baja", "parcial", "alta"]}
        silq_vals = {k: [] for k in ["confiable", "no_confiable"]}
        amb_full_map, amb_full_r1 = [], []
        amb_only_map, amb_only_r1 = [], []
        amb_conf_rate, amb_conf_share = [], []
        arch_val, backbone_val, params_val = None, None, None

        for f_idx, entry in per_fold_entries:
            ev = entry["eval"]
            ov = ev["illumination"]["OVERALL"]
            arch_val = ev.get("arch", arch_val)
            backbone_val = ev.get("backbone", backbone_val)
            params_val = ev.get("num_params", params_val)

            micro_maps.append(float(ov["mAP"]))
            pid_ap_map = extract_per_pid_ap(entry)
            if "macro_mAP" in ov:
                macro_val = float(ov["macro_mAP"])
            elif pid_ap_map:
                macro_val = float(np.mean([v[0] for v in pid_ap_map.values()]))
            else:
                macro_val = float(ov["mAP"])
            macro_maps.append(macro_val)

            r1s.append(float(ov["rank1"]))
            r5s.append(float(ov["rank5"]))
            r10s.append(float(ov["rank10"]))
            riics.append(float(ov["ratio_inter_intra"]))
            lats.append(float(ev.get("avg_latency_ms_per_seq", 0.0)))

            for cat in illum_vals:
                if cat in ev.get("illumination", {}) and isinstance(ev["illumination"][cat], dict):
                    illum_vals[cat].append(float(ev["illumination"][cat]["mAP"]))
            for cat in occl_vals:
                if cat in ev.get("occlusion", {}) and isinstance(ev["occlusion"][cat], dict):
                    occl_vals[cat].append(float(ev["occlusion"][cat]["mAP"]))
            for cat in silq_vals:
                if cat in ev.get("sil_quality", {}) and isinstance(ev["sil_quality"][cat], dict):
                    silq_vals[cat].append(float(ev["sil_quality"][cat]["mAP"]))

            amb = ev.get("ambiguous_pairs", {})
            s_full = amb.get("subset_both_in_test_vs_full_gallery")
            if isinstance(s_full, dict):
                amb_full_map.append(float(s_full["mAP"]))
                amb_full_r1.append(float(s_full["rank1"]))
            s_only = amb.get("subset_both_in_test_only")
            if isinstance(s_only, dict):
                amb_only_map.append(float(s_only["mAP"]))
                amb_only_r1.append(float(s_only["rank1"]))
            conf = amb.get("ambiguous_partner_rank1_confusion")
            if isinstance(conf, dict):
                amb_conf_rate.append(float(conf["partner_confusion_rate_over_queries"]))
                if conf.get("partner_confusion_share_of_errors") is not None:
                    amb_conf_share.append(float(conf["partner_confusion_share_of_errors"]))

            for pid, (ap_val, n_q) in pid_ap_map.items():
                if pid in oof_pid_maps[m]:
                    raise ValueError(f"Duplicate PID {pid} across test folds for {m}")
                oof_pid_maps[m][pid] = (f_idx, float(ap_val), int(n_q))

            pq = entry.get("per_query")
            if pq is not None:
                for sid, ap_val in zip(pq["sequence_id"], pq["ap"]):
                    sid_str = str(sid)
                    if sid_str in oof_query_maps[m]:
                        raise ValueError(f"Duplicate sequence_id {sid_str} across test folds for {m}")
                    oof_query_maps[m][sid_str] = float(ap_val)

        causal_variants = {}
        causal_oof: dict[str, dict[int, float]] = {}
        gate_fold_stats = []
        for f_idx, entry in per_fold_entries:
            ev = entry["eval"]
            gs = ev.get("gate_stats")
            if isinstance(gs, dict) and gs:
                gate_fold_stats.append({"fold": f_idx, **gs})
            ca = ev.get("causal_ablation")
            if isinstance(ca, dict) and ca:
                for vname, vdata in ca.items():
                    causal_variants.setdefault(vname, {"mAP_micro": [], "mAP_macro": [], "rank1": [], "ambig_mAP": []})
                    causal_variants[vname]["mAP_micro"].append(float(vdata["overall"]["mAP"]))
                    causal_variants[vname]["mAP_macro"].append(float(vdata["overall"]["macro_mAP"]))
                    causal_variants[vname]["rank1"].append(float(vdata["overall"]["rank1"]))
                    if isinstance(vdata.get("ambiguous"), dict) and "mAP" in vdata["ambiguous"]:
                        causal_variants[vname]["ambig_mAP"].append(float(vdata["ambiguous"]["mAP"]))
                    causal_oof.setdefault(vname, {})
                    for p_str, ap_val in vdata.get("per_pid_ap", {}).items():
                        causal_oof[vname][int(p_str)] = float(ap_val)

        causal_summary = {}
        if causal_variants:
            causal_summary["variants"] = {
                vname: {k: mean_std(vals) for k, vals in metrics_d.items()}
                for vname, metrics_d in causal_variants.items()
            }
            causal_paired = []
            if "full" in causal_oof:
                for base_v in ("visual_branch_only", "zero_gait", "shuffled_gait"):
                    if base_v in causal_oof:
                        cpids = sorted(set(causal_oof["full"].keys()) & set(causal_oof[base_v].keys()))
                        if len(cpids) >= 2:
                            st_c = compute_paired_stats(
                                np.array([causal_oof["full"][p] for p in cpids]),
                                np.array([causal_oof[base_v][p] for p in cpids]),
                                "full",
                                base_v,
                            )
                            if st_c:
                                causal_paired.append(st_c)
            causal_summary["paired_oof_identity"] = causal_paired

        m_summary = {
            "arch": arch_val,
            "backbone": backbone_val,
            "num_params": params_val,
            "folds_completed": [f for f, _ in per_fold_entries],
            "overall": {
                "mAP_micro": mean_std(micro_maps),
                "mAP_macro": mean_std(macro_maps),
                "rank1": mean_std(r1s),
                "rank5": mean_std(r5s),
                "rank10": mean_std(r10s),
                "ratio_inter_intra": mean_std(riics),
                "avg_latency_ms_per_seq": mean_std(lats),
            },
            "illumination_mAP": {k: mean_std(v) for k, v in illum_vals.items()},
            "occlusion_mAP": {k: mean_std(v) for k, v in occl_vals.items()},
            "sil_quality_mAP": {k: mean_std(v) for k, v in silq_vals.items()},
            "ambiguous_pairs": {
                "both_in_test_vs_full_gallery_mAP": mean_std(amb_full_map),
                "both_in_test_vs_full_gallery_rank1": mean_std(amb_full_r1),
                "both_in_test_only_mAP": mean_std(amb_only_map),
                "both_in_test_only_rank1": mean_std(amb_only_r1),
                "partner_confusion_rate_over_queries": mean_std(amb_conf_rate),
                "partner_confusion_share_of_errors": mean_std(amb_conf_share),
            },
            "gate_stats": gate_fold_stats,
            "causal_ablation": causal_summary,
            "oof_num_pids": len(oof_pid_maps[m]),
            "oof_num_queries": len(oof_query_maps[m]),
        }
        models_summary[m] = m_summary

        csv_rows.append(
            {
                "model": m,
                "arch": arch_val,
                "backbone": backbone_val,
                "num_params": params_val,
                "n_folds": len(per_fold_entries),
                "oof_pids": len(oof_pid_maps[m]),
                "mAP_micro_mean": m_summary["overall"]["mAP_micro"]["mean"],
                "mAP_micro_std": m_summary["overall"]["mAP_micro"]["std"],
                "mAP_macro_mean": m_summary["overall"]["mAP_macro"]["mean"],
                "mAP_macro_std": m_summary["overall"]["mAP_macro"]["std"],
                "rank1_mean": m_summary["overall"]["rank1"]["mean"],
                "rank1_std": m_summary["overall"]["rank1"]["std"],
                "rank5_mean": m_summary["overall"]["rank5"]["mean"],
                "rank5_std": m_summary["overall"]["rank5"]["std"],
                "riic_mean": m_summary["overall"]["ratio_inter_intra"]["mean"],
                "riic_std": m_summary["overall"]["ratio_inter_intra"]["std"],
                "latency_ms_mean": m_summary["overall"]["avg_latency_ms_per_seq"]["mean"],
                "ambig_full_mAP_mean": m_summary["ambiguous_pairs"]["both_in_test_vs_full_gallery_mAP"]["mean"],
                "ambig_full_rank1_mean": m_summary["ambiguous_pairs"]["both_in_test_vs_full_gallery_rank1"]["mean"],
                "partner_confusion_rate_mean": m_summary["ambiguous_pairs"]["partner_confusion_rate_over_queries"]["mean"],
                "partner_confusion_rate_std": m_summary["ambiguous_pairs"]["partner_confusion_rate_over_queries"]["std"],
            }
        )

    oof_pid_tests, oof_query_tests = [], []
    for i in range(len(all_model_keys)):
        for j in range(i + 1, len(all_model_keys)):
            mod_a, mod_b = all_model_keys[j], all_model_keys[i]
            common_pids = sorted(set(oof_pid_maps[mod_a].keys()) & set(oof_pid_maps[mod_b].keys()))
            if len(common_pids) >= 2:
                res = compute_paired_stats(
                    np.array([oof_pid_maps[mod_a][p][1] for p in common_pids]),
                    np.array([oof_pid_maps[mod_b][p][1] for p in common_pids]),
                    mod_a,
                    mod_b,
                )
                if res:
                    oof_pid_tests.append(res)
            common_q = sorted(set(oof_query_maps[mod_a].keys()) & set(oof_query_maps[mod_b].keys()))
            if len(common_q) >= 2:
                res_q = compute_paired_stats(
                    np.array([oof_query_maps[mod_a][q] for q in common_q]),
                    np.array([oof_query_maps[mod_b][q] for q in common_q]),
                    mod_a,
                    mod_b,
                )
                if res_q:
                    oof_query_tests.append(res_q)

    if oof_pid_tests:
        pvals_all = [float(t["wilcoxon_pvalue"]) for t in oof_pid_tests if t.get("wilcoxon_pvalue") is not None]
        if len(pvals_all) == len(oof_pid_tests):
            adj_all = _holm_bonferroni(pvals_all)
            for t, hp in zip(oof_pid_tests, adj_all):
                t["wilcoxon_holm_all"] = hp
        vs_oe2_idx = [i for i, t in enumerate(oof_pid_tests) if "vs oe2_" in t["comparison"] and t.get("wilcoxon_pvalue") is not None]
        if vs_oe2_idx:
            adj_oe2 = _holm_bonferroni([float(oof_pid_tests[i]["wilcoxon_pvalue"]) for i in vs_oe2_idx])
            for idx_t, hp in zip(vs_oe2_idx, adj_oe2):
                oof_pid_tests[idx_t]["wilcoxon_holm_vs_oe2"] = hp

    os.makedirs(args.exp_root, exist_ok=True)
    summary_payload = {
        "exp_root": os.path.abspath(args.exp_root).replace("\\", "/"),
        "oe2_root": os.path.abspath(args.oe2_root).replace("\\", "/") if args.oe2_root else None,
        "folds_found": fold_indices,
        "models": models_summary,
        "paired_tests_oof_identity": oof_pid_tests,
        "paired_tests_oof_query": oof_query_tests,
    }
    with open(os.path.join(args.exp_root, "summary_5fold.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)
    pd.DataFrame(csv_rows).to_csv(os.path.join(args.exp_root, "summary_5fold_table.csv"), index=False, encoding="utf-8")

    # Per-PID OOF table
    all_oof_pids = sorted({p for m in all_model_keys for p in oof_pid_maps[m].keys()})
    pid_rows = []
    for pid in all_oof_pids:
        row = {"person_id": pid}
        f_found, n_q_found = None, None
        for m in all_model_keys:
            if pid in oof_pid_maps[m]:
                f_idx, ap_val, n_q = oof_pid_maps[m][pid]
                f_found = f_idx if f_found is None else f_found
                n_q_found = n_q if n_q_found is None else n_q_found
                row[f"ap_{m}"] = ap_val
            else:
                row[f"ap_{m}"] = np.nan
        row["test_fold"] = f_found
        row["n_queries"] = n_q_found
        pid_rows.append(row)
    pd.DataFrame(pid_rows).to_csv(os.path.join(args.exp_root, "per_pid_oof_5fold.csv"), index=False, encoding="utf-8")

    # Plot 1: Overall 5-fold metrics
    metric_specs = [("mAP_micro", "mAP (micro)"), ("mAP_macro", "mAP (macro)"), ("rank1", "Rank-1"), ("rank5", "Rank-5")]
    x = np.arange(len(metric_specs))
    width = 0.82 / max(1, len(all_model_keys))
    plt.figure(figsize=(11.5, 5.2))
    for idx, m in enumerate(all_model_keys):
        ov = models_summary[m]["overall"]
        means = [ov[k]["mean"] or 0.0 for k, _ in metric_specs]
        stds = [ov[k]["std"] or 0.0 for k, _ in metric_specs]
        offset = (idx - (len(all_model_keys) - 1) / 2.0) * width
        bars = plt.bar(x + offset, means, width, yerr=stds, capsize=3, label=m)
        for b, val in zip(bars, means):
            plt.text(b.get_x() + b.get_width() / 2.0, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)
    plt.xticks(x, [lbl for _, lbl in metric_specs])
    plt.ylim(0.0, 1.15)
    plt.ylabel("Score")
    plt.title(f"OE3 5-Fold Open-Set Comparison (mean ± std across {len(fold_indices)} folds)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.exp_root, "comparison_5fold_metrics.png"), dpi=150)
    plt.close()

    # Plot 2: Ambiguous pairs performance & partner confusion rate
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    x_m = np.arange(len(all_model_keys))
    amb_map_m = [models_summary[m]["ambiguous_pairs"]["both_in_test_vs_full_gallery_mAP"]["mean"] or 0.0 for m in all_model_keys]
    amb_map_s = [models_summary[m]["ambiguous_pairs"]["both_in_test_vs_full_gallery_mAP"]["std"] or 0.0 for m in all_model_keys]
    amb_r1_m = [models_summary[m]["ambiguous_pairs"]["both_in_test_vs_full_gallery_rank1"]["mean"] or 0.0 for m in all_model_keys]
    amb_r1_s = [models_summary[m]["ambiguous_pairs"]["both_in_test_vs_full_gallery_rank1"]["std"] or 0.0 for m in all_model_keys]
    w2 = 0.35
    axes[0].bar(x_m - w2 / 2, amb_map_m, w2, yerr=amb_map_s, capsize=3, label="mAP")
    axes[0].bar(x_m + w2 / 2, amb_r1_m, w2, yerr=amb_r1_s, capsize=3, label="Rank-1")
    axes[0].set_xticks(x_m)
    axes[0].set_xticklabels(all_model_keys, rotation=18, ha="right")
    axes[0].set_ylim(0.0, 1.12)
    axes[0].set_title("Complete Ambiguous Pairs (Both in Test)")
    axes[0].set_ylabel("Score")
    axes[0].legend()

    conf_m = [models_summary[m]["ambiguous_pairs"]["partner_confusion_rate_over_queries"]["mean"] or 0.0 for m in all_model_keys]
    conf_s = [models_summary[m]["ambiguous_pairs"]["partner_confusion_rate_over_queries"]["std"] or 0.0 for m in all_model_keys]
    bars_c = axes[1].bar(x_m, conf_m, 0.5, yerr=conf_s, capsize=3)
    for b, val in zip(bars_c, conf_m):
        axes[1].text(b.get_x() + b.get_width() / 2.0, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x_m)
    axes[1].set_xticklabels(all_model_keys, rotation=18, ha="right")
    axes[1].set_title("Ambiguous Partner Rank-1 Confusion Rate (Lower is Better)")
    axes[1].set_ylabel("Fraction confused with ambiguous partner")
    plt.tight_layout()
    plt.savefig(os.path.join(args.exp_root, "comparison_5fold_ambiguous.png"), dpi=150)
    plt.close()

    print(f"5-fold aggregation saved to {args.exp_root}")
    print(json.dumps({"oof_identity_tests": oof_pid_tests}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
