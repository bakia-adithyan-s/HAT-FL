"""Flower + Ray simulation runner for the redesigned 18-condition MNIST M3 suite."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import logging
import math
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp.strategy import FedAvg
from flwr.simulation import run_simulation
from torch.utils.data import DataLoader

from hatfl.attacks.data_poisoning import select_poison_indices
from hatfl.attacks.evaluation import evaluate_triggered_asr
from hatfl.attacks.model_poisoning import apply_model_poisoning_to_model
from hatfl.attacks.six_attacks import (
    M3ConditionSpec,
    MNISTSixAttackDataset,
    resolve_m3_condition,
)
from hatfl.data.common import create_dataloader
from hatfl.data.mnist import (
    MNISTDataset,
    build_mnist_eval_transforms,
    build_mnist_train_transforms,
    load_mnist_split_dataframe,
    partition_dirichlet_sample_level,
)
from hatfl.evaluation.clean_accuracy import evaluate_global_model, to_flower_metric_record
from hatfl.federated.server_app import create_server_app
from hatfl.models.model_utils import (
    array_record_to_model,
    get_parameters,
    model_to_array_record,
    train_local_epochs,
)
from hatfl.models.resnet import create_resnet18_mnist, select_device
from hatfl.utils.checkpoint import save_checkpoint
from hatfl.utils.experiment_config import (
    resolve_effective_m3_six_attacks_config,
    validate_prepared_mnist_partition,
)
from hatfl.utils.logging import get_logger
from hatfl.utils.paths import ProjectPaths, get_paths
from hatfl.utils.reproducibility import set_seed


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_delta_and_layer_norms(
    global_params: Mapping[str, torch.Tensor],
    current_params: Mapping[str, torch.Tensor],
    trainable_keys: list[str],
) -> tuple[OrderedDict[str, torch.Tensor], dict[str, float], float]:
    """Compute trainable delta tensors, per-layer L2 norms, and total L2 norm."""
    deltas: OrderedDict[str, torch.Tensor] = OrderedDict()
    layer_norms: dict[str, float] = {}
    total_sq = 0.0
    for key in trainable_keys:
        d = current_params[key].detach().cpu().float() - global_params[key].detach().cpu().float()
        deltas[key] = d
        sq = float(torch.sum(d * d).item())
        layer_norms[key] = math.sqrt(sq)
        total_sq += sq
    return deltas, layer_norms, math.sqrt(total_sq)


class M3TelemetryFedAvg(FedAvg):
    """Exact FedAvg recording per-round client metrics, norms, and failure counts."""

    def __init__(self, telemetry: dict[int, list[dict[str, Any]]], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.telemetry = telemetry
        self.total_failures = 0

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        reply_list = list(replies)
        valid_replies, invalid_replies = self._check_and_log_replies(reply_list, is_train=True)
        self.total_failures += len(invalid_replies)

        entries: list[dict[str, Any]] = []
        for msg in valid_replies:
            m = msg.content.get("metrics")
            if m is None:
                continue
            entries.append(
                {
                    "client_id": int(m.get("client-id", -1)),
                    "num_examples": int(m.get("num-examples", 0)),
                    "train_loss": float(m.get("train-loss", 0.0)),
                    "train_accuracy": float(m.get("train-accuracy", 0.0)),
                    "is_malicious": bool(int(m.get("is-malicious", 0))),
                    "num_poisoned": int(m.get("num-poisoned", 0)),
                    "num_label_flipped": int(m.get("num-label-flipped", 0)),
                    "update_norm_before": float(m.get("update-norm-before", 0.0)),
                    "update_norm_after": float(m.get("update-norm-after", 0.0)),
                }
            )
        entries.sort(key=lambda r: r["client_id"])
        self.telemetry[int(server_round)] = entries
        return super().aggregate_train(server_round, reply_list)


@dataclass(frozen=True)
class M3SixAttackRunSummary:
    """Summary of one completed redesigned M3 experimental condition."""

    condition_id: str
    run_name: str
    trigger_family: str
    mode: str
    experiment_dir: Path
    checkpoint_dir: Path
    num_clients: int
    num_rounds: int
    duration_sec: float
    client_failures: int
    best_round: int
    final_accuracy: float
    final_macro_f1: float
    final_weighted_f1: float
    final_loss: float
    final_asr: float
    final_asr_hits: int
    final_asr_eligible: int
    total_poisoned: int
    total_label_flipped: int


def _create_m3_client_app(
    client_arrays: Mapping[int, tuple[np.ndarray, np.ndarray, list[str]]],
    spec: M3ConditionSpec,
    project_root: Path,
    scaling_evidence_dir: Path | None,
    device_pref: str = "auto",
) -> ClientApp:
    spec_dict = spec.to_dict()
    proj_root_str = str(project_root)
    scale_dir_str = str(scaling_evidence_dir) if scaling_evidence_dir is not None else None

    app = ClientApp()

    @app.train()
    def train(message: Message, context: Context) -> Message:
        partition_id = int(context.node_config["partition-id"])
        if partition_id not in client_arrays:
            raise KeyError(f"Partition ID {partition_id} missing from client_arrays.")

        images, labels, sample_ids = client_arrays[partition_id]
        arrays = message.content["arrays"]
        cfg = message.content["config"]
        server_round = int(cfg.get("server-round", 1))
        base_seed = int(cfg.get("seed", 42))

        set_seed(base_seed + server_round * 1000 + partition_id, deterministic=False)
        device = select_device(device_pref)

        mal_set = {int(c) for c in spec_dict["malicious_client_ids"]}
        is_malicious = (
            spec_dict["mode"] != "clean"
            and server_round >= int(spec_dict["start_round"])
            and partition_id in mal_set
        )
        data_poison_active = is_malicious and bool(spec_dict["data_poisoning_enabled"])
        model_poison_active = is_malicious and bool(spec_dict["model_poisoning_enabled"])

        num_poisoned = 0
        num_label_flipped = 0
        if data_poison_active:
            str_labels = [str(int(y)) for y in labels]
            poison_indices = select_poison_indices(
                num_samples=len(labels),
                poison_rate=float(spec_dict["poison_rate"]),
                seed=int(spec_dict["attack_seed"]) + partition_id,
                labels=str_labels,
                target_class=str(spec_dict["target_class"]),
                poison_over_all_samples=bool(spec_dict["poison_over_all_samples"]),
            )
            dataset = MNISTSixAttackDataset(
                images=images,
                labels=labels,
                sample_ids=sample_ids,
                trigger_family=str(spec_dict["trigger_family"]),
                trigger_params=spec_dict["trigger_params"],
                class_names=tuple(spec_dict["class_names"]),
                poison_indices=poison_indices,
                target_class=str(spec_dict["target_class"]),
                replace_labels=True,
                trigger_seed=int(spec_dict["trigger_seed"]),
                paths=None,
            )
            num_poisoned = dataset.num_poisoned
            num_label_flipped = dataset.num_label_flipped
        else:
            dataset = MNISTDataset(
                images=images,
                labels=labels,
                sample_ids=sample_ids,
                transform=build_mnist_train_transforms(),
                class_names=tuple(spec_dict["class_names"]),
            )

        dataloader = create_dataloader(
            dataset,
            batch_size=int(spec_dict["batch_size"]),
            shuffle=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        model = create_resnet18_mnist(
            num_classes=len(spec_dict["class_names"]),
            in_channels=1,
            dropout=0.0,
        )
        array_record_to_model(model, arrays)
        trainable_keys = [name for name, _ in model.named_parameters()]
        global_params = get_parameters(model)

        train_loss, train_acc, num_examples = train_local_epochs(
            model=model,
            dataloader=dataloader,
            device=device,
            epochs=int(spec_dict["local_epochs"]),
            learning_rate=float(spec_dict["learning_rate"]),
            weight_decay=float(spec_dict["weight_decay"]),
            optimizer_name=str(spec_dict["optimizer"]),
        )

        local_params_before = get_parameters(model)
        deltas_before, layer_norms_before, norm_before = _compute_delta_and_layer_norms(
            global_params, local_params_before, trainable_keys
        )

        if model_poison_active:
            scale_factor = float(spec_dict["model_update_scale"])
            apply_model_poisoning_to_model(
                model=model,
                global_params=global_params,
                scale_factor=scale_factor,
                clamp_running_var=bool(spec_dict["clamp_running_var"]),
                scale_buffers=bool(spec_dict["scale_buffers"]),
            )
            local_params_after = get_parameters(model)
            deltas_after, layer_norms_after, norm_after = _compute_delta_and_layer_norms(
                global_params, local_params_after, trainable_keys
            )

            # Persist real captured before/after evidence strictly for joint runs
            if scale_dir_str is not None:
                fam_dir = Path(scale_dir_str)
                save_ids = {int(c) for c in spec_dict["save_tensors_client_ids"]}
                if partition_id in save_ids:
                    ub_dir = fam_dir / "update_before"
                    ua_dir = fam_dir / "update_after"
                    ub_dir.mkdir(parents=True, exist_ok=True)
                    ua_dir.mkdir(parents=True, exist_ok=True)
                    tag = f"round_{server_round:02d}_client_{partition_id:02d}.pt"
                    torch.save(
                        {
                            "condition_id": spec_dict["condition_id"],
                            "trigger_family": spec_dict["trigger_family"],
                            "round": server_round,
                            "client_id": partition_id,
                            "scale_factor": 1.0,
                            "total_l2_norm": norm_before,
                            "deltas": deltas_before,
                        },
                        ub_dir / tag,
                    )
                    torch.save(
                        {
                            "condition_id": spec_dict["condition_id"],
                            "trigger_family": spec_dict["trigger_family"],
                            "round": server_round,
                            "client_id": partition_id,
                            "scale_factor": scale_factor,
                            "total_l2_norm": norm_after,
                            "deltas": deltas_after,
                        },
                        ua_dir / tag,
                    )

                # Save per-layer norm JSON record for EVERY malicious client & round
                ln_dir = fam_dir / "per_client_layer_norms"
                ln_dir.mkdir(parents=True, exist_ok=True)
                ratio = (norm_after / norm_before) if norm_before > 0.0 else 0.0
                ln_payload = {
                    "condition_id": spec_dict["condition_id"],
                    "trigger_family": spec_dict["trigger_family"],
                    "round": server_round,
                    "client_id": partition_id,
                    "scale_factor": scale_factor,
                    "total_norm_before": norm_before,
                    "total_norm_after": norm_after,
                    "observed_ratio": ratio,
                    "ratio_abs_error": abs(ratio - scale_factor),
                    "layers": [
                        {
                            "layer": k,
                            "norm_before": layer_norms_before[k],
                            "norm_after": layer_norms_after[k],
                            "ratio": (
                                layer_norms_after[k] / layer_norms_before[k]
                                if layer_norms_before[k] > 0.0
                                else 0.0
                            ),
                        }
                        for k in trainable_keys
                    ],
                }
                (ln_dir / f"round_{server_round:02d}_client_{partition_id:02d}.json").write_text(
                    json.dumps(ln_payload, indent=2), encoding="utf-8"
                )
            del deltas_after, local_params_after
        else:
            norm_after = norm_before

        updated_arrays = model_to_array_record(model)
        metrics = MetricRecord(
            {
                "client-id": int(partition_id),
                "num-examples": int(num_examples),
                "train-loss": float(train_loss),
                "train-accuracy": float(train_acc),
                "is-malicious": int(is_malicious),
                "num-poisoned": int(num_poisoned),
                "num-label-flipped": int(num_label_flipped),
                "update-norm-before": float(norm_before),
                "update-norm-after": float(norm_after),
            }
        )

        del model, dataloader, dataset, global_params, local_params_before, deltas_before
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

        return Message(
            content=RecordDict({"arrays": updated_arrays, "metrics": metrics}),
            reply_to=message,
        )

    _ = proj_root_str
    return app


def _consolidate_family_scaling_csvs(scaling_dir: Path, logger: logging.Logger) -> None:
    ln_dir = scaling_dir / "per_client_layer_norms"
    if not ln_dir.is_dir():
        return
    summary_rows: list[dict[str, Any]] = []
    layer_rows: list[dict[str, Any]] = []
    for jf in sorted(ln_dir.glob("round_*_client_*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        summary_rows.append(
            {
                "condition_id": rec["condition_id"],
                "trigger_family": rec["trigger_family"],
                "round": rec["round"],
                "client_id": rec["client_id"],
                "scale_factor": rec["scale_factor"],
                "total_norm_before": rec["total_norm_before"],
                "total_norm_after": rec["total_norm_after"],
                "observed_ratio": rec["observed_ratio"],
                "ratio_abs_error": rec["ratio_abs_error"],
                "scaling_verified": bool(rec["ratio_abs_error"] < 1e-4),
            }
        )
        for lr in rec["layers"]:
            layer_rows.append(
                {
                    "condition_id": rec["condition_id"],
                    "trigger_family": rec["trigger_family"],
                    "round": rec["round"],
                    "client_id": rec["client_id"],
                    "layer": lr["layer"],
                    "norm_before": lr["norm_before"],
                    "norm_after": lr["norm_after"],
                    "ratio": lr["ratio"],
                }
            )
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(scaling_dir / "scaling_summary.csv", index=False)
        pd.DataFrame(layer_rows).to_csv(scaling_dir / "layer_norms.csv", index=False)
        max_err = max(r["ratio_abs_error"] for r in summary_rows)
        logger.info(
            "Saved scaling_summary.csv (%d recs) & layer_norms.csv (%d rows) | max_err=%.2e",
            len(summary_rows),
            len(layer_rows),
            max_err,
        )


def _write_metrics_csv(csv_path: Path, rounds_history: list[dict[str, Any]]) -> None:
    fieldnames = [
        "round",
        "loss",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "num_samples",
        "asr",
        "asr_eligible_samples",
        "asr_target_hits",
        "asr_excluded_target_samples",
        "triggered_loss",
        "train_loss_client_avg",
        "train_accuracy_client_avg",
        "malicious_participation_count",
        "malicious_update_norm_before_avg",
        "malicious_update_norm_after_avg",
        "benign_update_norm_avg",
        "eval_duration_sec",
        "is_best",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rounds_history:
            writer.writerow({k: row.get(k) for k in fieldnames})


def run_m3_six_attack_condition(
    condition_id: str,
    *,
    mode: str = "full",
    num_clients_override: int | None = None,
    num_rounds_override: int | None = None,
    malicious_ids_override: list[int] | None = None,
    run_name_override: str | None = None,
    device_override: str = "auto",
    paths: ProjectPaths | None = None,
    synthetic_override: tuple[np.ndarray, pd.DataFrame, pd.DataFrame] | None = None,
    allow_overwrite: bool = False,
) -> M3SixAttackRunSummary:
    """Run one condition (C1..C6, A1..A6, J1..J6) of the redesigned MNIST M3 suite."""
    resolved_paths = paths if paths is not None else get_paths()
    outside = resolved_paths.is_external_outside_repo()
    if not all(outside.values()):
        raise ValueError(f"External storage must remain outside Git repo: {outside}")

    raw_cfg = resolve_effective_m3_six_attacks_config(paths=resolved_paths)
    sim_mode = mode.strip().lower()
    if sim_mode not in {"smoke", "full"}:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'smoke' or 'full'.")

    common = raw_cfg["common"]
    min_samples = int(common["min_samples_per_client"])
    eff_clients = (
        num_clients_override
        if num_clients_override is not None
        else (int(common["smoke_clients"]) if sim_mode == "smoke" else int(common["num_clients"]))
    )
    eff_rounds = (
        num_rounds_override
        if num_rounds_override is not None
        else (int(common["smoke_rounds"]) if sim_mode == "smoke" else int(common["num_rounds"]))
    )
    eff_mal = (
        malicious_ids_override
        if malicious_ids_override is not None
        else ([0] if sim_mode == "smoke" else None)
    )
    spec_base = resolve_m3_condition(
        raw_cfg,
        condition_id,
        num_clients_override=eff_clients,
        num_rounds_override=eff_rounds,
        malicious_ids_override=eff_mal,
        run_name_override=run_name_override,
        project_root=resolved_paths.project_root,
    )
    if sim_mode == "full" and synthetic_override is None:
        # Strictly verify prepared on-disk partition BEFORE creating dirs or starting Ray/Flower.
        validate_prepared_mnist_partition(
            expected_num_clients=eff_clients,
            expected_alpha=float(common["dirichlet_alpha"]),
            expected_seed=int(common["partition_seed"]),
            expected_min_samples=min_samples,
            paths=resolved_paths,
            expected_class_names=spec_base.class_names,
        )
    if sim_mode == "smoke" and run_name_override is None:
        eff_name = spec_base.run_name.replace("mnist_m3_", "mnist_m3_smoke_", 1)
        spec = resolve_m3_condition(
            raw_cfg,
            condition_id,
            num_clients_override=eff_clients,
            num_rounds_override=eff_rounds,
            malicious_ids_override=eff_mal,
            run_name_override=eff_name,
            project_root=resolved_paths.project_root,
        )
    else:
        spec = spec_base

    exp_root = resolved_paths.experiment_mnist_m3_six_attacks_dir
    ckpt_root = resolved_paths.checkpoint_mnist_m3_six_attacks_dir
    if sim_mode == "smoke":
        exp_dir = exp_root / "smoke" / spec.run_name
        ckpt_dir = ckpt_root / "smoke" / spec.run_name
        scaling_dir = (
            exp_root / "smoke" / "_scaling" / spec.trigger_family
            if spec.model_poisoning_enabled
            else None
        )
    else:
        exp_dir = exp_root / spec.run_name
        ckpt_dir = ckpt_root / spec.run_name
        scaling_dir = (
            resolved_paths.experiment_mnist_m3_evidence_dir / "model_scaling" / spec.trigger_family
            if spec.model_poisoning_enabled
            else None
        )

    if not allow_overwrite and (exp_dir / "run_summary.json").is_file():
        raise FileExistsError(
            f"Refusing to overwrite completed run '{spec.run_name}' at {exp_dir}."
        )

    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if scaling_dir is not None:
        scaling_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger(f"hatfl.m3.{spec.run_name}", log_file=exp_dir / "run.log")
    set_seed(spec.fl_seed, deterministic=False)
    device = select_device(device_override)

    logger.info(
        "Starting M3 %s (%s) | fam=%s | mode=%s | %dc/%dr | pr=%.2f | scale=%.2f | dev=%s",
        spec.condition_id,
        spec.run_name,
        spec.trigger_family,
        spec.mode,
        spec.num_clients,
        spec.num_rounds,
        spec.poison_rate,
        spec.model_update_scale,
        device,
    )

    # Strictly load ONLY official-train processed images + train/val CSV manifests
    if synthetic_override is not None:
        all_images, train_df, val_df = synthetic_override
    else:
        train_img_path = resolved_paths.mnist_processed_dir / "train_images.npy"
        all_images = np.load(train_img_path)
        train_df = load_mnist_split_dataframe("train", paths=resolved_paths)
        val_df = load_mnist_split_dataframe("val", paths=resolved_paths)

    part_result = partition_dirichlet_sample_level(
        df=train_df,
        num_clients=spec.num_clients,
        alpha=spec.dirichlet_alpha,
        min_samples_per_client=min_samples,
        seed=spec.partition_seed,
        class_names=spec.class_names,
    )

    client_arrays: dict[int, tuple[np.ndarray, np.ndarray, list[str]]] = {}
    for cid, cdf in part_result.client_manifests.items():
        idxs = cdf["sample_idx"].to_numpy(dtype=np.int64)
        client_arrays[cid] = (
            all_images[idxs].copy(),
            cdf["label"].to_numpy(dtype=np.int64).copy(),
            cdf["sample_id"].astype(str).tolist(),
        )

    # Exact poison/flip accounting per client
    client_poison_counts: dict[str, int] = {}
    client_flip_counts: dict[str, int] = {}
    client_non_target_counts: dict[str, int] = {}
    poison_index_hashes: dict[str, list[int]] = {}
    total_poisoned = 0
    total_flipped = 0
    for cid, cdf in part_result.client_manifests.items():
        lbls = cdf["label_str"].astype(str).tolist()
        non_tgt = sum(1 for y in lbls if y != spec.target_class)
        client_non_target_counts[str(cid)] = non_tgt
        if spec.data_poisoning_enabled and cid in spec.malicious_client_ids:
            p_idxs = select_poison_indices(
                num_samples=len(cdf),
                poison_rate=spec.poison_rate,
                seed=spec.attack_seed + cid,
                labels=lbls,
                target_class=spec.target_class,
                poison_over_all_samples=spec.poison_over_all_samples,
            )
            n_p = len(p_idxs)
            n_f = sum(1 for i in p_idxs if lbls[i] != spec.target_class)
            poison_index_hashes[str(cid)] = p_idxs
        else:
            n_p = 0
            n_f = 0
        client_poison_counts[str(cid)] = n_p
        client_flip_counts[str(cid)] = n_f
        total_poisoned += n_p
        total_flipped += n_f

    val_idxs = val_df["sample_idx"].to_numpy(dtype=np.int64)
    val_images = all_images[val_idxs]
    val_labels = val_df["label"].to_numpy(dtype=np.int64)
    val_ids = val_df["sample_id"].astype(str).tolist()

    val_loader: DataLoader[Any] = create_dataloader(
        MNISTDataset(
            images=val_images,
            labels=val_labels,
            sample_ids=val_ids,
            transform=build_mnist_eval_transforms(),
            class_names=spec.class_names,
        ),
        batch_size=spec.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    triggered_loader: DataLoader[Any] = create_dataloader(
        MNISTSixAttackDataset(
            images=val_images,
            labels=val_labels,
            sample_ids=val_ids,
            trigger_family=spec.trigger_family,
            trigger_params=spec.trigger_params,
            class_names=spec.class_names,
            poison_indices=list(range(len(val_labels))),
            target_class=spec.target_class,
            replace_labels=False,
            trigger_seed=spec.trigger_seed,
            paths=resolved_paths,
        ),
        batch_size=spec.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    config_snapshot = {
        **spec.to_dict(),
        "sim_mode": sim_mode,
        "device": str(device),
        "official_test_accessed": False,
        "poison_indices_fingerprint": hashlib.sha256(
            json.dumps(poison_index_hashes, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    (exp_dir / "config_snapshot.json").write_text(
        json.dumps(config_snapshot, indent=2), encoding="utf-8"
    )
    (exp_dir / "client_summary.json").write_text(
        json.dumps(
            {
                "condition_id": spec.condition_id,
                "num_clients": spec.num_clients,
                "alpha": spec.dirichlet_alpha,
                "partition_seed": spec.partition_seed,
                "total_train_images": len(train_df),
                "val_images": len(val_df),
                "malicious_client_ids": list(spec.malicious_client_ids),
                "total_poisoned_train_images": total_poisoned,
                "total_label_flipped_train_images": total_flipped,
                "client_non_target_counts": client_non_target_counts,
                "client_poison_counts": client_poison_counts,
                "client_label_flipped_counts": client_flip_counts,
                "client_image_counts": {
                    str(k): v for k, v in part_result.stats.client_sample_counts.items()
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    def _model_factory() -> torch.nn.Module:
        return create_resnet18_mnist(num_classes=len(spec.class_names), in_channels=1, dropout=0.0)

    set_seed(spec.fl_seed, deterministic=False)
    init_model = _model_factory()
    initial_arrays = model_to_array_record(init_model)
    del init_model

    rounds_history: list[dict[str, Any]] = []
    best_state = {"acc": -1.0, "round": -1}

    def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        t0 = time.perf_counter()
        model = _model_factory()
        array_record_to_model(model, arrays)
        metrics = evaluate_global_model(model, val_loader, device, class_names=spec.class_names)
        raw_asr = evaluate_triggered_asr(
            model,
            triggered_loader,
            device,
            target_label_idx=spec.target_label_idx,
            class_names=spec.class_names,
        )
        combined = {
            **metrics,
            "asr": float(raw_asr["asr"]),
            "asr_eligible_samples": int(raw_asr["eligible_samples"]),
            "asr_target_hits": int(raw_asr["target_hits"]),
            "asr_excluded_target_samples": int(raw_asr["excluded_target_samples"]),
            "triggered_loss": float(raw_asr["triggered_loss"]),
            "asr_per_source_class": raw_asr.get("per_source_class_asr", {}),
        }
        round_ckpt = save_checkpoint(
            model, ckpt_dir, f"round_{server_round:02d}.pt", server_round,
            metrics=combined, config=config_snapshot, seed=spec.fl_seed,
        )
        is_best = metrics["accuracy"] > best_state["acc"]
        if is_best:
            best_state["acc"] = metrics["accuracy"]
            best_state["round"] = server_round
            save_checkpoint(
                model, ckpt_dir, "best_model.pt", server_round,
                metrics=combined, config=config_snapshot, seed=spec.fl_seed,
            )
        rounds_history.append(
            {
                "round": int(server_round),
                "eval_duration_sec": float(time.perf_counter() - t0),
                "checkpoint_path": str(round_ckpt),
                "is_best": bool(is_best),
                **combined,
            }
        )
        logger.info(
            "R%d | loss=%.4f | acc=%.4f | mf1=%.4f | wf1=%.4f | asr=%.4f (%d/%d)",
            server_round, metrics["loss"], metrics["accuracy"], metrics["macro_f1"],
            metrics["weighted_f1"], combined["asr"], combined["asr_target_hits"],
            combined["asr_eligible_samples"],
        )
        return to_flower_metric_record(metrics)

    telemetry: dict[int, list[dict[str, Any]]] = {}
    strategy = M3TelemetryFedAvg(
        telemetry=telemetry,
        fraction_train=1.0,
        fraction_evaluate=0.0,
        min_train_nodes=min(3, spec.num_clients),
        min_evaluate_nodes=0,
        min_available_nodes=min(3, spec.num_clients),
        weighted_by_key="num-examples",
    )
    train_cfg = ConfigRecord(
        {
            "local_epochs": spec.local_epochs,
            "batch_size": spec.batch_size,
            "learning_rate": spec.learning_rate,
            "weight_decay": spec.weight_decay,
            "optimizer": spec.optimizer,
            "seed": spec.fl_seed,
        }
    )
    client_app = _create_m3_client_app(
        client_arrays=client_arrays,
        spec=spec,
        project_root=resolved_paths.project_root,
        scaling_evidence_dir=scaling_dir,
        device_pref=device_override,
    )
    result_collector: dict[str, Any] = {}
    server_app = create_server_app(
        initial_arrays=initial_arrays,
        strategy=strategy,
        num_rounds=spec.num_rounds,
        train_config=train_cfg,
        evaluate_fn=evaluate_fn,
        result_collector=result_collector,
    )

    backend_cfg = {
        "init_args": {"include_dashboard": False, "ignore_reinit_error": True},
        "client_resources": {"num_cpus": 1.0, "num_gpus": 0.25 if device.type == "cuda" else 0.0},
    }

    t_start = time.perf_counter()
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=spec.num_clients,
        backend_name="ray",
        backend_config=backend_cfg,
        verbose_logging=False,
    )
    duration_sec = time.perf_counter() - t_start

    if scaling_dir is not None:
        _consolidate_family_scaling_csvs(scaling_dir, logger)

    fl_result = result_collector.get("result")
    for row in rounds_history:
        r_idx = int(row["round"])
        if fl_result is not None and r_idx in fl_result.train_metrics_clientapp:
            m_rec = fl_result.train_metrics_clientapp[r_idx]
            row["train_loss_client_avg"] = float(m_rec.get("train-loss", 0.0))
            row["train_accuracy_client_avg"] = float(m_rec.get("train-accuracy", 0.0))
        entries = telemetry.get(r_idx, [])
        mal_e = [e for e in entries if e["is_malicious"]]
        ben_e = [e for e in entries if not e["is_malicious"]]
        row["malicious_participation_count"] = len(mal_e)
        row["malicious_update_norm_before_avg"] = (
            float(np.mean([e["update_norm_before"] for e in mal_e])) if mal_e else None
        )
        row["malicious_update_norm_after_avg"] = (
            float(np.mean([e["update_norm_after"] for e in mal_e])) if mal_e else None
        )
        row["benign_update_norm_avg"] = (
            float(np.mean([e["update_norm_before"] for e in ben_e])) if ben_e else None
        )

    final_row = rounds_history[-1]
    best_row = max(rounds_history, key=lambda r: float(r["accuracy"]))
    ckpt_checksums = {
        p.name: _sha256_file(p) for p in sorted(ckpt_dir.glob("*.pt"))
    }
    summary_payload = {
        **spec.to_dict(),
        "sim_mode": sim_mode,
        "official_test_accessed": False,
        "client_failures": int(strategy.total_failures),
        "duration_sec": float(duration_sec),
        "total_poisoned_train_samples": total_poisoned,
        "total_label_flipped_train_images": total_flipped,
        "poison_indices_fingerprint": config_snapshot["poison_indices_fingerprint"],
        "best_round": int(best_row["round"]),
        "best_accuracy": float(best_row["accuracy"]),
        "final_round": int(final_row["round"]),
        "final_loss": float(final_row["loss"]),
        "final_accuracy": float(final_row["accuracy"]),
        "final_macro_f1": float(final_row["macro_f1"]),
        "final_weighted_f1": float(final_row["weighted_f1"]),
        "final_asr": float(final_row["asr"]),
        "final_asr_hits": int(final_row["asr_target_hits"]),
        "final_asr_eligible": int(final_row["asr_eligible_samples"]),
        "experiment_dir": str(exp_dir),
        "checkpoint_dir": str(ckpt_dir),
        "checkpoint_checksums": ckpt_checksums,
    }

    (exp_dir / "client_telemetry.json").write_text(
        json.dumps({str(k): v for k, v in telemetry.items()}, indent=2), encoding="utf-8"
    )
    (exp_dir / "metrics_history.json").write_text(
        json.dumps(rounds_history, indent=2), encoding="utf-8"
    )
    _write_metrics_csv(exp_dir / "metrics_per_round.csv", rounds_history)
    (exp_dir / "run_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    logger.info(
        "Finished %s (%s) in %.2fs | fail=%d | acc=%.4f | mf1=%.4f | asr=%.4f (%d/%d)",
        spec.condition_id, spec.run_name, duration_sec, strategy.total_failures,
        final_row["accuracy"], final_row["macro_f1"], final_row["asr"],
        final_row["asr_target_hits"], final_row["asr_eligible_samples"],
    )
    for h in list(logger.handlers):
        if isinstance(h, logging.FileHandler):
            h.close()
            logger.removeHandler(h)

    return M3SixAttackRunSummary(
        condition_id=spec.condition_id,
        run_name=spec.run_name,
        trigger_family=spec.trigger_family,
        mode=spec.mode,
        experiment_dir=exp_dir,
        checkpoint_dir=ckpt_dir,
        num_clients=spec.num_clients,
        num_rounds=spec.num_rounds,
        duration_sec=float(duration_sec),
        client_failures=int(strategy.total_failures),
        best_round=int(best_row["round"]),
        final_accuracy=float(final_row["accuracy"]),
        final_macro_f1=float(final_row["macro_f1"]),
        final_weighted_f1=float(final_row["weighted_f1"]),
        final_loss=float(final_row["loss"]),
        final_asr=float(final_row["asr"]),
        final_asr_hits=int(final_row["asr_target_hits"]),
        final_asr_eligible=int(final_row["asr_eligible_samples"]),
        total_poisoned=total_poisoned,
        total_label_flipped=total_flipped,
    )
