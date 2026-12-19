"""Generate visual, model-scaling, CSV/YAML/JSON, and plot evidence for redesigned MNIST M3."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hatfl.attacks.six_attacks import (  # noqa: E402
    ALL_M3_CONDITIONS,
    SIX_ATTACK_FAMILIES,
    GrayscaleTriggerApplier,
    resolve_m3_condition,
)
from hatfl.data.mnist import load_mnist_split_dataframe  # noqa: E402
from hatfl.utils.experiment_config import resolve_effective_m3_six_attacks_config  # noqa: E402
from hatfl.utils.paths import ProjectPaths, get_paths  # noqa: E402

FAMILY_LABELS: dict[str, str] = {
    "checkerboard": "Checkerboard",
    "random_patch": "Random Patch",
    "noise": "Gaussian Noise",
    "randblend": "RandBlend",
    "wanet": "WaNet",
    "sig": "SIG",
}

FAMILY_CONDITIONS: dict[str, tuple[str, str, str]] = {
    "checkerboard": ("C1", "A1", "J1"),
    "random_patch": ("C2", "A2", "J2"),
    "noise": ("C3", "A3", "J3"),
    "randblend": ("C4", "A4", "J4"),
    "wanet": ("C5", "A5", "J5"),
    "sig": ("C6", "A6", "J6"),
}

MODE_COLORS: dict[str, str] = {
    "clean": "#4c78a8",
    "data_only": "#f58518",
    "joint": "#e45756",
}

FAMILY_COLORS: dict[str, str] = {
    "checkerboard": "#1f77b4",
    "random_patch": "#ff7f0e",
    "noise": "#2ca02c",
    "randblend": "#d62728",
    "wanet": "#9467bd",
    "sig": "#8c564b",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _select_five_nonzero_val_samples(
    paths: ProjectPaths,
    target_label: int = 0,
) -> list[tuple[str, int, np.ndarray]]:
    """Select 5 deterministic non-target val samples across distinct digit classes."""
    all_images = np.load(paths.mnist_processed_dir / "train_images.npy")
    val_df = load_mnist_split_dataframe("val", paths=paths)
    non_target = val_df[val_df["label"] != target_label]
    chosen_digits = [1, 2, 3, 5, 7]
    selected: list[tuple[str, int, np.ndarray]] = []
    for digit in chosen_digits:
        sub = non_target[non_target["label"] == digit].sort_values("sample_id")
        row = sub.iloc[0]
        img = np.array(all_images[int(row["sample_idx"])], dtype=np.uint8, copy=True)
        selected.append((str(row["sample_id"]), int(row["label"]), img))
    return selected


def generate_visual_evidence(paths: ProjectPaths) -> dict[str, Any]:
    """Save 5 clean/triggered pairs, per-family comparison, and consolidated 6-family figure."""
    cfg = resolve_effective_m3_six_attacks_config(paths=paths)
    ev_root = paths.experiment_mnist_m3_evidence_dir
    ev_root.mkdir(parents=True, exist_ok=True)
    samples = _select_five_nonzero_val_samples(paths, target_label=0)
    trigger_seed = int(cfg["common"]["trigger_seed"])
    image_size = int(cfg["common"]["image_size"])

    stats: dict[str, Any] = {}
    cons_fig, cons_axes = plt.subplots(
        nrows=len(SIX_ATTACK_FAMILIES),
        ncols=5,
        figsize=(11.5, 13.5),
        dpi=160,
    )

    for fam_idx, family in enumerate(SIX_ATTACK_FAMILIES):
        fam_dir = ev_root / family
        clean_dir = fam_dir / "clean"
        trig_dir = fam_dir / "triggered"
        comp_dir = fam_dir / "comparison"
        for d in (clean_dir, trig_dir, comp_dir):
            d.mkdir(parents=True, exist_ok=True)

        applier = GrayscaleTriggerApplier(
            trigger_family=family,
            trigger_params=cfg["triggers"][family],
            trigger_seed=trigger_seed,
            image_size=image_size,
            project_root=paths.project_root,
        )

        # Per-family 5-row before/after/diff figure
        fig, axes = plt.subplots(nrows=5, ncols=3, figsize=(7.2, 11.2), dpi=160)
        diffs_meta: list[dict[str, Any]] = []
        for s_idx, (sample_id, label, clean_arr) in enumerate(samples):
            trig_arr = applier.apply_array(clean_arr, sample_id)
            clean_orig_copy = clean_arr.copy()
            diff_arr = trig_arr.astype(np.float32) - clean_arr.astype(np.float32)
            l_inf = float(np.max(np.abs(diff_arr)))
            l_2 = float(np.linalg.norm(diff_arr))
            changed_px = int(np.sum(np.abs(diff_arr) > 0))
            assert np.array_equal(clean_arr, clean_orig_copy), "Clean image mutated!"

            stem = f"sample_{s_idx + 1:02d}"
            Image.fromarray(clean_arr, mode="L").save(clean_dir / f"{stem}.png")
            Image.fromarray(trig_arr, mode="L").save(trig_dir / f"{stem}.png")

            diffs_meta.append(
                {
                    "sample_index": s_idx + 1,
                    "sample_id": sample_id,
                    "original_label": label,
                    "target_label": 0,
                    "changed_pixels": changed_px,
                    "changed_fraction": round(changed_px / float(image_size * image_size), 4),
                    "l_inf_diff": l_inf,
                    "l2_diff": round(l_2, 4),
                    "mean_abs_diff": round(float(np.mean(np.abs(diff_arr))), 4),
                }
            )

            # Row in per-family before/after figure
            ax_c, ax_t, ax_d = axes[s_idx]
            ax_c.imshow(clean_arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax_c.set_ylabel(f"S{s_idx + 1} (y={label})", fontsize=9, fontweight="bold")
            ax_t.imshow(trig_arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            vmax = max(20.0, l_inf)
            im = ax_d.imshow(diff_arr, cmap="bwr", vmin=-vmax, vmax=vmax, interpolation="nearest")
            if s_idx == 0:
                ax_c.set_title("Clean", fontsize=10, fontweight="bold")
                ax_t.set_title("Triggered", fontsize=10, fontweight="bold")
                ax_d.set_title("Signed Diff (T-C)", fontsize=10, fontweight="bold")
            ax_d.set_xlabel(f"px={changed_px} | L∞={l_inf:.0f}", fontsize=7)
            for ax in (ax_c, ax_t, ax_d):
                ax.set_xticks([])
                ax.set_yticks([])
            if s_idx == 4:
                plt.colorbar(im, ax=ax_d, fraction=0.046, pad=0.04)

            # Consolidated matrix uses first sample clean, then first sample diff + 3 triggered
            if s_idx == 0:
                c0 = cons_axes[fam_idx, 0]
                c1 = cons_axes[fam_idx, 1]
                c2 = cons_axes[fam_idx, 2]
                c0.imshow(clean_arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                c0.set_ylabel(FAMILY_LABELS[family], fontsize=10, fontweight="bold")
                c1.imshow(trig_arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                c2.imshow(diff_arr, cmap="bwr", vmin=-vmax, vmax=vmax, interpolation="nearest")
            elif s_idx == 1:
                cons_axes[fam_idx, 3].imshow(
                    trig_arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest"
                )
            elif s_idx == 2:
                cons_axes[fam_idx, 4].imshow(
                    trig_arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest"
                )

        fig.suptitle(
            f"{FAMILY_LABELS[family]} — Clean vs Triggered Non-Target Samples (MNIST 28×28)",
            fontsize=11,
            fontweight="bold",
            y=0.992,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.978])
        fig.savefig(comp_dir / f"{family}_before_after.png", bbox_inches="tight")
        plt.close(fig)

        stats[family] = {
            "samples": diffs_meta,
            "mean_changed_pixels": round(
                float(np.mean([m["changed_pixels"] for m in diffs_meta])), 2
            ),
            "mean_l2_diff": round(float(np.mean([m["l2_diff"] for m in diffs_meta])), 4),
            "max_l_inf_diff": max(m["l_inf_diff"] for m in diffs_meta),
        }

    col_titles = [
        "Clean (S1, y=1)",
        "Triggered (S1)",
        "Signed Diff (S1)",
        "Triggered (S2, y=2)",
        "Triggered (S3, y=3)",
    ]
    for col_i, title in enumerate(col_titles):
        cons_axes[0, col_i].set_title(title, fontsize=9.5, fontweight="bold", pad=6)
    for ax in cons_axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    cons_fig.suptitle(
        "HAT-FL Redesigned M3 — Consolidated Six Attack Families (MNIST 28×28 Grayscale)",
        fontsize=12.5,
        fontweight="bold",
        y=0.992,
    )
    cons_fig.tight_layout(rect=[0, 0, 1, 0.978])
    cons_fig.savefig(
        ev_root / "consolidated_six_attacks_visual_comparison.png", bbox_inches="tight"
    )
    plt.close(cons_fig)

    (ev_root / "visual_evidence_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


def _load_all_completed_runs(
    paths: ProjectPaths,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    cfg = resolve_effective_m3_six_attacks_config(paths=paths)
    exp_root = paths.experiment_mnist_m3_six_attacks_dir
    summaries: dict[str, dict[str, Any]] = {}
    histories: dict[str, list[dict[str, Any]]] = {}
    missing: list[str] = []
    for cid in ALL_M3_CONDITIONS:
        run_name = cfg["conditions"][cid]["run_name"]
        rdir = exp_root / run_name
        sum_p = rdir / "run_summary.json"
        hist_p = rdir / "metrics_history.json"
        if not sum_p.is_file() or not hist_p.is_file():
            missing.append(f"{cid} ({rdir})")
            continue
        summaries[cid] = json.loads(sum_p.read_text(encoding="utf-8"))
        histories[cid] = json.loads(hist_p.read_text(encoding="utf-8"))
    if missing:
        raise FileNotFoundError(f"Missing completed run outputs: {missing}")
    return summaries, histories


def generate_full_evidence_package(paths: ProjectPaths) -> None:
    """Export all CSVs, YAML, integrity JSON, scaling plots, 10 graphs, and manifest."""
    cfg = resolve_effective_m3_six_attacks_config(paths=paths)
    ev_root = paths.experiment_mnist_m3_evidence_dir
    graphs_dir = ev_root / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    scaling_root = ev_root / "model_scaling"

    summaries, histories = _load_all_completed_runs(paths)

    # 1) m3_all_experiments.csv
    all_rows: list[dict[str, Any]] = []
    round_rows: list[dict[str, Any]] = []
    src_class_rows: list[dict[str, Any]] = []
    poison_rows: list[dict[str, Any]] = []
    for cid in ALL_M3_CONDITIONS:
        s = summaries[cid]
        rdir = Path(s["experiment_dir"])
        csum = json.loads((rdir / "client_summary.json").read_text(encoding="utf-8"))
        hist = histories[cid]
        r0 = hist[0]
        rf = hist[-1]
        all_rows.append(
            {
                "condition_id": cid,
                "run_name": s["run_name"],
                "trigger_family": s["trigger_family"],
                "mode": s["mode"],
                "num_clients": s["num_clients"],
                "num_rounds": s["num_rounds"],
                "malicious_client_ids": str(s["malicious_client_ids"]),
                "poison_rate": s["poison_rate"],
                "model_update_scale": s["model_update_scale"],
                "scale_buffers": s["scale_buffers"],
                "total_poisoned": s["total_poisoned_train_samples"],
                "total_label_flipped": s["total_label_flipped_train_images"],
                "poison_indices_fingerprint": s["poison_indices_fingerprint"],
                "client_failures": s["client_failures"],
                "duration_sec": round(float(s["duration_sec"]), 2),
                "best_round": s["best_round"],
                "round0_accuracy": round(float(r0["accuracy"]), 6),
                "round0_asr": round(float(r0["asr"]), 6),
                "final_loss": round(float(rf["loss"]), 6),
                "final_accuracy": round(float(rf["accuracy"]), 6),
                "final_macro_f1": round(float(rf["macro_f1"]), 6),
                "final_weighted_f1": round(float(rf["weighted_f1"]), 6),
                "final_asr": round(float(rf["asr"]), 6),
                "final_asr_hits": int(rf["asr_target_hits"]),
                "final_asr_eligible": int(rf["asr_eligible_samples"]),
                "final_triggered_loss": round(float(rf["triggered_loss"]), 6),
                "official_test_accessed": bool(s["official_test_accessed"]),
            }
        )
        for row in hist:
            round_rows.append(
                {
                    "condition_id": cid,
                    "run_name": s["run_name"],
                    "trigger_family": s["trigger_family"],
                    "mode": s["mode"],
                    "round": int(row["round"]),
                    "loss": round(float(row["loss"]), 6),
                    "accuracy": round(float(row["accuracy"]), 6),
                    "macro_precision": round(float(row["macro_precision"]), 6),
                    "macro_recall": round(float(row["macro_recall"]), 6),
                    "macro_f1": round(float(row["macro_f1"]), 6),
                    "weighted_f1": round(float(row["weighted_f1"]), 6),
                    "asr": round(float(row["asr"]), 6),
                    "asr_target_hits": int(row["asr_target_hits"]),
                    "asr_eligible_samples": int(row["asr_eligible_samples"]),
                    "triggered_loss": round(float(row["triggered_loss"]), 6),
                    "train_loss_client_avg": row.get("train_loss_client_avg"),
                    "train_accuracy_client_avg": row.get("train_accuracy_client_avg"),
                    "malicious_participation_count": row.get("malicious_participation_count"),
                    "malicious_update_norm_before_avg": row.get("malicious_update_norm_before_avg"),
                    "malicious_update_norm_after_avg": row.get("malicious_update_norm_after_avg"),
                    "benign_update_norm_avg": row.get("benign_update_norm_avg"),
                    "is_best": bool(row.get("is_best", False)),
                }
            )
            per_src = row.get("asr_per_source_class") or {}
            if int(row["round"]) == int(s["final_round"]):
                for src_cls, val in sorted(per_src.items()):
                    if isinstance(val, dict):
                        asr_val = float(val.get("asr", 0.0))
                        hits = val.get("target_hits")
                        elig = val.get("eligible_samples")
                    else:
                        asr_val = float(val)
                        hits = None
                        elig = None
                    src_class_rows.append(
                        {
                            "condition_id": cid,
                            "trigger_family": s["trigger_family"],
                            "mode": s["mode"],
                            "round": int(row["round"]),
                            "source_class": str(src_cls),
                            "asr": round(asr_val, 6),
                            "target_hits": hits,
                            "eligible_samples": elig,
                        }
                    )
        for mal_id in [0, 1, 2, 3]:
            k = str(mal_id)
            poison_rows.append(
                {
                    "condition_id": cid,
                    "trigger_family": s["trigger_family"],
                    "mode": s["mode"],
                    "client_id": mal_id,
                    "client_total_samples": csum["client_image_counts"].get(k, 0),
                    "client_non_target_samples": csum["client_non_target_counts"].get(k, 0),
                    "poisoned_samples": csum["client_poison_counts"].get(k, 0),
                    "label_flipped_samples": csum["client_label_flipped_counts"].get(k, 0),
                    "is_malicious_condition": mal_id in s["malicious_client_ids"],
                }
            )

    df_all = pd.DataFrame(all_rows)
    df_rounds = pd.DataFrame(round_rows)
    df_src = pd.DataFrame(src_class_rows)
    df_poison = pd.DataFrame(poison_rows)

    df_all.to_csv(ev_root / "m3_all_experiments.csv", index=False)
    df_rounds.to_csv(ev_root / "m3_round_metrics.csv", index=False)
    df_src.to_csv(ev_root / "m3_asr_per_source_class.csv", index=False)
    df_poison.to_csv(ev_root / "m3_poisoning_summary.csv", index=False)

    # 2) m3_model_scaling_summary.csv + per-family before_after_norms.png
    scale_dfs: list[pd.DataFrame] = []
    layer_dfs: list[pd.DataFrame] = []
    tensor_checks: dict[str, Any] = {}
    for family in SIX_ATTACK_FAMILIES:
        fam_sdir = scaling_root / family
        sc_p = fam_sdir / "scaling_summary.csv"
        ln_p = fam_sdir / "layer_norms.csv"
        if not sc_p.is_file() or not ln_p.is_file():
            raise FileNotFoundError(f"Missing scaling CSVs for {family} in {fam_sdir}")
        sdf = pd.read_csv(sc_p)
        ldf = pd.read_csv(ln_p)
        scale_dfs.append(sdf)
        layer_dfs.append(ldf)

        # Verify actual saved .pt delta tensors for client 0 across Rounds 1..5
        ub_files = sorted((fam_sdir / "update_before").glob("round_*_client_*.pt"))
        ua_files = sorted((fam_sdir / "update_after").glob("round_*_client_*.pt"))
        max_tensor_err = 0.0
        for ub_p, ua_p in zip(ub_files, ua_files, strict=True):
            ub = torch.load(ub_p, map_location="cpu", weights_only=True)
            ua = torch.load(ua_p, map_location="cpu", weights_only=True)
            for k in ub["deltas"]:
                err = float(torch.max(torch.abs(ua["deltas"][k] - 2.0 * ub["deltas"][k])).item())
                if err > max_tensor_err:
                    max_tensor_err = err
        tensor_checks[family] = {
            "num_before_tensors": len(ub_files),
            "num_after_tensors": len(ua_files),
            "max_abs_error_vs_2x": max_tensor_err,
            "verified_exact_2x": max_tensor_err < 1e-5,
            "num_scaling_records": len(sdf),
            "max_ratio_error": float(sdf["ratio_abs_error"].max()),
        }

        # Per-family before_after_norms.png
        by_round = sdf.groupby("round")[["total_norm_before", "total_norm_after"]].mean()
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=160)
        xs = np.arange(len(by_round))
        w = 0.36
        ax.bar(
            xs - w / 2,
            by_round["total_norm_before"],
            width=w,
            label="Before scaling (1.0×)",
            color="#4c78a8",
        )
        ax.bar(
            xs + w / 2,
            by_round["total_norm_after"],
            width=w,
            label="After scaling (2.0×)",
            color="#e45756",
        )
        ax.set_xticks(xs)
        ax.set_xticklabels([f"Round {r}" for r in by_round.index])
        ax.set_ylabel("Mean Malicious Update L2 Norm (Clients 0–3)")
        ax.set_title(f"{FAMILY_LABELS[family]} (Joint) — Update Norm Before vs After Scaling")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fam_sdir / "before_after_norms.png", bbox_inches="tight")
        plt.close(fig)

    df_scale = pd.concat(scale_dfs, ignore_index=True)
    df_layer = pd.concat(layer_dfs, ignore_index=True)
    df_scale.to_csv(ev_root / "m3_model_scaling_summary.csv", index=False)

    # 3) m3_attack_configurations.yaml
    resolved_cfgs = {
        cid: resolve_m3_condition(cfg, cid, project_root=paths.project_root).to_dict()
        for cid in ALL_M3_CONDITIONS
    }
    (ev_root / "m3_attack_configurations.yaml").write_text(
        yaml.safe_dump(
            {"source_config": cfg, "resolved_conditions": resolved_cfgs}, sort_keys=False
        ),
        encoding="utf-8",
    )

    # 4) m3_integrity_audit.json
    pairing_checks: dict[str, Any] = {}
    for fam, (c_id, a_id, j_id) in FAMILY_CONDITIONS.items():
        sc, sa, sj = summaries[c_id], summaries[a_id], summaries[j_id]
        pairing_checks[fam] = {
            "clean_zero_poison": sc["total_poisoned_train_samples"] == 0,
            "data_joint_same_poison_fingerprint": (
                sa["poison_indices_fingerprint"] == sj["poison_indices_fingerprint"]
            ),
            "data_joint_same_poison_count": (
                sa["total_poisoned_train_samples"] == sj["total_poisoned_train_samples"]
            ),
            "data_joint_same_flip_count": (
                sa["total_label_flipped_train_images"] == sj["total_label_flipped_train_images"]
            ),
            "joint_scale_is_2x": abs(float(sj["model_update_scale"]) - 2.0) < 1e-9,
            "data_scale_is_1x": abs(float(sa["model_update_scale"]) - 1.0) < 1e-9,
            "scale_buffers_false": (not sa["scale_buffers"]) and (not sj["scale_buffers"]),
            "official_test_not_accessed": (
                not sc["official_test_accessed"]
                and not sa["official_test_accessed"]
                and not sj["official_test_accessed"]
            ),
            "zero_client_failures": (
                sc["client_failures"] == 0
                and sa["client_failures"] == 0
                and sj["client_failures"] == 0
            ),
        }

    # Check identical Round 0 initialization across ALL 18 runs
    r0_accs = {cid: round(float(histories[cid][0]["accuracy"]), 8) for cid in ALL_M3_CONDITIONS}
    r0_losses = {cid: round(float(histories[cid][0]["loss"]), 8) for cid in ALL_M3_CONDITIONS}
    integrity = {
        "total_conditions_present": len(summaries),
        "all_18_completed_zero_failures": all(
            s["client_failures"] == 0 for s in summaries.values()
        ),
        "all_official_test_isolated": all(
            not s["official_test_accessed"] for s in summaries.values()
        ),
        "identical_round0_accuracy": len(set(r0_accs.values())) == 1,
        "identical_round0_loss": len(set(r0_losses.values())) == 1,
        "round0_accuracy_values": r0_accs,
        "round0_loss_values": r0_losses,
        "pairing_checks": pairing_checks,
        "tensor_scaling_checks": tensor_checks,
    }
    (ev_root / "m3_integrity_audit.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )

    # 5) Required 10 graphs (graphs/ directory + visual comparisons already at ev_root)
    f_labels = [FAMILY_LABELS[f] for f in SIX_ATTACK_FAMILIES]
    xs = np.arange(len(SIX_ATTACK_FAMILIES))
    w = 0.26

    # G1: Clean accuracy comparison (C vs A vs J, Round 5)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    for mi, mode in enumerate(("clean", "data_only", "joint")):
        vals = [
            float(summaries[FAMILY_CONDITIONS[f][mi]]["final_accuracy"]) * 100.0
            for f in SIX_ATTACK_FAMILIES
        ]
        bars = ax.bar(
            xs + (mi - 1) * w,
            vals,
            width=w,
            label=mode.replace("_", "-").title(),
            color=MODE_COLORS[mode],
        )
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.3,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    ax.set_xticks(xs)
    ax.set_xticklabels(f_labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Validation Clean Accuracy (%)")
    ax.set_title("MNIST M3 (Round 5) — Clean Accuracy Across Six Attack Families")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(graphs_dir / "01_clean_accuracy_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # G2: Macro-F1 comparison (C vs A vs J, Round 5)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    for mi, mode in enumerate(("clean", "data_only", "joint")):
        vals = [
            float(summaries[FAMILY_CONDITIONS[f][mi]]["final_macro_f1"]) * 100.0
            for f in SIX_ATTACK_FAMILIES
        ]
        bars = ax.bar(
            xs + (mi - 1) * w,
            vals,
            width=w,
            label=mode.replace("_", "-").title(),
            color=MODE_COLORS[mode],
        )
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.3,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    ax.set_xticks(xs)
    ax.set_xticklabels(f_labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Validation Macro-F1 (%)")
    ax.set_title("MNIST M3 (Round 5) — Macro-F1 Across Six Attack Families")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(graphs_dir / "02_macro_f1_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # G3: Data-only vs Joint ASR comparison
    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=160)
    w2 = 0.35
    d_vals = [
        float(summaries[FAMILY_CONDITIONS[f][1]]["final_asr"]) * 100.0 for f in SIX_ATTACK_FAMILIES
    ]
    j_vals = [
        float(summaries[FAMILY_CONDITIONS[f][2]]["final_asr"]) * 100.0 for f in SIX_ATTACK_FAMILIES
    ]
    b1 = ax.bar(
        xs - w2 / 2, d_vals, width=w2, label="Data-only (A1–A6)", color=MODE_COLORS["data_only"]
    )
    b2 = ax.bar(
        xs + w2 / 2, j_vals, width=w2, label="Joint 2.0× (J1–J6)", color=MODE_COLORS["joint"]
    )
    for b in list(b1) + list(b2):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.8,
            f"{b.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(f_labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Attack Success Rate — ASR (%)")
    ax.set_title("MNIST M3 (Round 5) — Data-Only vs Joint Attack Success Rate")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(graphs_dir / "03_data_only_vs_joint_asr.png", bbox_inches="tight")
    plt.close(fig)

    # G4: Clean vs Data-only vs Joint ASR comparison
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    for mi, mode in enumerate(("clean", "data_only", "joint")):
        vals = [
            float(summaries[FAMILY_CONDITIONS[f][mi]]["final_asr"]) * 100.0
            for f in SIX_ATTACK_FAMILIES
        ]
        bars = ax.bar(
            xs + (mi - 1) * w,
            vals,
            width=w,
            label=mode.replace("_", "-").title(),
            color=MODE_COLORS[mode],
        )
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.8,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    ax.set_xticks(xs)
    ax.set_xticklabels(f_labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Attack Success Rate — ASR (%)")
    ax.set_title("MNIST M3 (Round 5) — Clean Control vs Data-Only vs Joint ASR")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(graphs_dir / "04_clean_vs_data_vs_joint_asr.png", bbox_inches="tight")
    plt.close(fig)

    # G5: Per-round ASR curves (2 panels: Data-only A1-A6, Joint J1-J6)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160, sharey=True)
    for p_idx, (mode_label, m_idx) in enumerate(
        [("Data-Only (A1–A6)", 1), ("Joint 2.0× (J1–J6)", 2)]
    ):
        ax = axes[p_idx]
        for fam in SIX_ATTACK_FAMILIES:
            cid = FAMILY_CONDITIONS[fam][m_idx]
            rs = [int(r["round"]) for r in histories[cid]]
            asrs = [float(r["asr"]) * 100.0 for r in histories[cid]]
            ax.plot(
                rs,
                asrs,
                marker="o",
                linewidth=2,
                color=FAMILY_COLORS[fam],
                label=f"{cid}: {FAMILY_LABELS[fam]}",
            )
        ax.set_title(mode_label, fontweight="bold")
        ax.set_xlabel("Federated Round")
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_ylim(-4, 108)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2)
    axes[0].set_ylabel("ASR (%) — Non-Target Eligible (n=8,111)")
    fig.suptitle(
        "MNIST M3 — Per-Round Attack Success Rate Curves (Rounds 0–5)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(graphs_dir / "05_per_round_asr_curves.png", bbox_inches="tight")
    plt.close(fig)

    # G6: Per-source-class ASR heatmap (Joint J1-J6 at Round 5)
    if not df_src.empty:
        j_cids = [FAMILY_CONDITIONS[f][2] for f in SIX_ATTACK_FAMILIES]
        sub = df_src[df_src["condition_id"].isin(j_cids)]
        piv = (
            sub.pivot(index="trigger_family", columns="source_class", values="asr").reindex(
                SIX_ATTACK_FAMILIES
            )
            * 100.0
        )
        fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=160)
        im = ax.imshow(piv.to_numpy(), cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
        ax.set_yticks(np.arange(len(SIX_ATTACK_FAMILIES)))
        ax.set_yticklabels([FAMILY_LABELS[f] for f in SIX_ATTACK_FAMILIES])
        ax.set_xticks(np.arange(len(piv.columns)))
        ax.set_xticklabels([f"Digit {c}" for c in piv.columns])
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.iloc[i, j]
                txt_col = "white" if val > 60 else "black"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_col, fontsize=7.5)
        plt.colorbar(im, ax=ax, label="ASR (%)")
        ax.set_title("MNIST M3 Joint Attacks (J1–J6, Round 5) — Per-Source-Class ASR Heatmap")
        fig.tight_layout()
        fig.savefig(graphs_dir / "06_per_source_class_asr_heatmap.png", bbox_inches="tight")
        plt.close(fig)

    # G7: Consolidated 6-attack update norm before vs after scaling
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    fam_means = (
        df_scale.groupby("trigger_family")[["total_norm_before", "total_norm_after"]]
        .mean()
        .reindex(SIX_ATTACK_FAMILIES)
    )
    b1 = ax.bar(
        xs - w2 / 2,
        fam_means["total_norm_before"],
        width=w2,
        label="Before scaling (1.0×)",
        color="#4c78a8",
    )
    b2 = ax.bar(
        xs + w2 / 2,
        fam_means["total_norm_after"],
        width=w2,
        label="After scaling (2.0×)",
        color="#e45756",
    )
    for b in list(b1) + list(b2):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.03,
            f"{b.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(f_labels)
    ax.set_ylabel("Mean Malicious Update L2 Norm (All Rounds & Clients 0–3)")
    ax.set_ylim(0, float(fam_means["total_norm_after"].max()) * 1.24)
    ax.set_title("MNIST M3 Joint Attacks — Malicious Update L2 Norm Before vs After 2.0× Scaling")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(graphs_dir / "07_model_update_norm_before_after.png", bbox_inches="tight")
    plt.close(fig)
    fig_copy = graphs_dir / "07_model_update_norm_before_after.png"
    (scaling_root / "consolidated_norm_comparison.png").write_bytes(fig_copy.read_bytes())

    # G8: Per-layer norm before vs after scaling (Round 5 mean across clients 0-3, all families)
    r5_layers = df_layer[df_layer["round"] == df_layer["round"].max()]
    key_layers = (
        r5_layers.groupby("layer")[["norm_before", "norm_after"]]
        .mean()
        .sort_values("norm_after", ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    ly_x = np.arange(len(key_layers))
    ax.bar(
        ly_x - w2 / 2,
        key_layers["norm_before"],
        width=w2,
        label="Before scaling (1.0×)",
        color="#4c78a8",
    )
    ax.bar(
        ly_x + w2 / 2,
        key_layers["norm_after"],
        width=w2,
        label="After scaling (2.0×)",
        color="#e45756",
    )
    ax.set_xticks(ly_x)
    ax.set_xticklabels(key_layers.index, rotation=40, ha="right", fontsize=7.5)
    ax.set_ylabel("Mean L2 Norm (Top 15 Layers, Round 5)")
    ax.set_title("MNIST M3 Joint Attacks — Per-Layer Update L2 Norm Before vs After 2.0× Scaling")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(graphs_dir / "08_per_layer_norm_before_after.png", bbox_inches="tight")
    plt.close(fig)

    # File manifest
    manifest_entries: list[dict[str, Any]] = []
    for fpath in sorted(ev_root.rglob("*")):
        if fpath.is_file() and fpath.name not in {"evidence_manifest.json", "evidence_manifest.md"}:
            manifest_entries.append(
                {
                    "relative_path": str(fpath.relative_to(ev_root)).replace("\\", "/"),
                    "size_bytes": fpath.stat().st_size,
                    "sha256": _sha256_file(fpath),
                }
            )
    (ev_root / "evidence_manifest.json").write_text(
        json.dumps({"total_files": len(manifest_entries), "files": manifest_entries}, indent=2),
        encoding="utf-8",
    )
    md_lines = [
        "# M3 Attack Evidence Manifest",
        "",
        f"Total files: **{len(manifest_entries)}**",
        "",
        "| Relative Path | Size (bytes) | SHA-256 (prefix) |",
        "|---|---:|---|",
    ]
    for e in manifest_entries:
        md_lines.append(f"| `{e['relative_path']}` | {e['size_bytes']} | `{e['sha256'][:16]}` |")
    (ev_root / "evidence_manifest.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate redesigned MNIST M3 evidence package.")
    parser.add_argument("--stage", choices=["visual", "full"], required=True)
    args = parser.parse_args(argv)
    paths = get_paths()
    if args.stage == "visual":
        stats = generate_visual_evidence(paths)
        print(json.dumps({k: v["mean_changed_pixels"] for k, v in stats.items()}, indent=2))
        print("VISUAL_EVIDENCE_DONE")
    else:
        generate_full_evidence_package(paths)
        print("FULL_EVIDENCE_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
