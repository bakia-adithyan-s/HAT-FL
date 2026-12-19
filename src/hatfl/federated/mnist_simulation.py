"""Flower + Ray simulation runner for MNIST (M2 baseline, M3 E0..E3, M3A C1..C3 & A1..A6)."""

from __future__ import annotations

import csv
import gc
import json
import logging
import math
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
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

from hatfl.attacks.attack_config import (
    AttackConfig,
    build_attack_config_from_yaml,
    build_generalization_attack_config,
)
from hatfl.attacks.data_poisoning import select_poison_indices
from hatfl.attacks.evaluation import evaluate_triggered_asr
from hatfl.attacks.model_poisoning import apply_model_poisoning_to_model
from hatfl.data.common import create_dataloader
from hatfl.data.mnist import (
    MNIST_CLASSES,
    MNIST_IMAGE_SIZE,
    MNISTDataset,
    PoisonedMNISTDataset,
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
from hatfl.utils.config import load_config
from hatfl.utils.experiment_config import (
    resolve_effective_federated_config,
    validate_prepared_mnist_partition,
)
from hatfl.utils.logging import get_logger
from hatfl.utils.paths import ProjectPaths, get_paths
from hatfl.utils.reproducibility import set_seed

MNIST_PROTECTED_RUN_NAMES: frozenset[str] = frozenset(
    {
        "mnist_baseline_20c_5r",
        "mnist_E0_clean",
        "mnist_E1_data",
        "mnist_E2_model",
        "mnist_E3_joint",
        "mnist_C1_random_patch_clean",
        "mnist_C2_gaussian_noise_clean",
        "mnist_C3_randblend_clean",
        "mnist_A1_random_patch_data",
        "mnist_A2_gaussian_noise_data",
        "mnist_A3_randblend_data",
        "mnist_A4_random_patch_joint",
        "mnist_A5_gaussian_noise_joint",
        "mnist_A6_randblend_joint",
    }
)


@dataclass(frozen=True)
class MNISTRunSummary:
    """Structured summary of a completed MNIST Flower FedAvg simulation."""

    run_name: str
    experiment_dir: Path
    checkpoint_dir: Path
    num_clients: int
    num_rounds: int
    local_epochs: int
    batch_size: int
    learning_rate: float
    seed: int
    duration_sec: float
    rounds_history: list[dict[str, Any]]
    best_round: int
    best_accuracy: float
    best_macro_f1: float
    best_weighted_f1: float
    attack_mode: str = "clean"
    final_asr: float | None = None
    asr_at_best_round: float | None = None
    max_asr: float | None = None
    client_failures: int = 0


def _compute_trainable_update_l2_norm(
    global_params: Mapping[str, torch.Tensor],
    current_params: Mapping[str, torch.Tensor],
    trainable_keys: set[str],
) -> float:
    sq_sum = 0.0
    for key in trainable_keys:
        diff = (
            current_params[key].detach().cpu().float()
            - global_params[key].detach().cpu().float()
        )
        sq_sum += float(torch.sum(diff * diff).item())
    return math.sqrt(sq_sum)


class LoggingFedAvg(FedAvg):
    """Exact Flower FedAvg wrapper recording per-client participation, norms, and failures."""

    def __init__(self, round_telemetry: dict[int, list[dict[str, Any]]], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.round_telemetry = round_telemetry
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
        self.round_telemetry[int(server_round)] = entries
        return super().aggregate_train(server_round, reply_list)


def _create_mnist_client_app(
    client_arrays: Mapping[int, tuple[np.ndarray, np.ndarray, list[str]]],
    num_classes: int = 10,
    in_channels: int = 1,
    dropout: float = 0.0,
    class_names: Sequence[str] = MNIST_CLASSES,
    client_num_workers: int = 0,
    pin_memory: bool = True,
    device_pref: str = "auto",
    attack_cfg: AttackConfig | None = None,
) -> ClientApp:
    """Create a Flower ClientApp operating purely on client-local MNIST train arrays."""
    class_names_tuple = tuple(class_names)
    attack_cfg_dict: dict[str, Any] | None = (
        attack_cfg.to_dict() if attack_cfg is not None else None
    )

    app = ClientApp()

    @app.train()
    def train(message: Message, context: Context) -> Message:
        partition_id = int(context.node_config["partition-id"])
        if partition_id not in client_arrays:
            raise KeyError(f"Partition ID {partition_id} not found in MNIST client arrays.")

        images, labels, sample_ids = client_arrays[partition_id]
        arrays = message.content["arrays"]
        cfg = message.content["config"]

        server_round = int(cfg.get("server-round", 1))
        local_epochs = int(cfg.get("local_epochs", 1))
        batch_size = int(cfg.get("batch_size", 32))
        learning_rate = float(cfg.get("learning_rate", 3e-4))
        weight_decay = float(cfg.get("weight_decay", 1e-4))
        optimizer_name = str(cfg.get("optimizer", "adamw"))
        base_seed = int(cfg.get("seed", 42))

        set_seed(base_seed + server_round * 1000 + partition_id, deterministic=False)
        device = select_device(device_pref)

        is_malicious = False
        data_poison_active = False
        model_poison_active = False
        if attack_cfg_dict is not None and bool(attack_cfg_dict["enabled"]):
            start_round = int(attack_cfg_dict["start_round"])
            malicious_ids = {int(c) for c in attack_cfg_dict["malicious_client_ids"]}
            if server_round >= start_round and partition_id in malicious_ids:
                is_malicious = True
                data_poison_active = bool(attack_cfg_dict["data_poisoning_enabled"])
                model_poison_active = bool(attack_cfg_dict["model_poisoning_enabled"])

        num_poisoned = 0
        num_label_flipped = 0
        if data_poison_active and attack_cfg_dict is not None:
            poison_seed = int(attack_cfg_dict["seed"]) + partition_id
            trigger_seed = int(attack_cfg_dict.get("trigger_seed", attack_cfg_dict["seed"]))
            str_labels = [str(int(lbl)) for lbl in labels]
            poison_indices = select_poison_indices(
                num_samples=len(labels),
                poison_rate=float(attack_cfg_dict["poison_rate"]),
                seed=poison_seed,
                labels=str_labels,
                target_class=str(attack_cfg_dict["target_class"]),
                poison_over_all_samples=bool(attack_cfg_dict.get("poison_over_all_samples", False)),
            )
            dataset = PoisonedMNISTDataset(
                images=images,
                labels=labels,
                sample_ids=sample_ids,
                class_names=class_names_tuple,
                poison_indices=poison_indices,
                target_class=str(attack_cfg_dict["target_class"]),
                replace_labels=True,
                trigger_type=str(attack_cfg_dict["trigger_type"]),
                trigger_size=int(attack_cfg_dict["trigger_size"]),
                trigger_position=str(attack_cfg_dict["trigger_position"]),
                trigger_seed=trigger_seed,
                allowed_patch_sizes=tuple(attack_cfg_dict.get("allowed_patch_sizes", (2, 3, 4))),
                noise_mean=float(attack_cfg_dict.get("noise_mean", 0.0)),
                noise_std=float(attack_cfg_dict.get("noise_std", 25.0)),
                noise_support=str(attack_cfg_dict.get("noise_support", "full_image")),
                randblend_reference_path=attack_cfg_dict.get("randblend_reference_path"),
                randblend_alpha=float(attack_cfg_dict.get("randblend_alpha", 0.20)),
                randblend_sha256=attack_cfg_dict.get("randblend_reference_sha256"),
                trigger_light_value=int(attack_cfg_dict.get("trigger_light_value", 255)),
                trigger_dark_value=int(attack_cfg_dict.get("trigger_dark_value", 0)),
            )
            num_poisoned = dataset.num_poisoned
            num_label_flipped = dataset.num_label_flipped
        else:
            dataset = MNISTDataset(
                images=images,
                labels=labels,
                sample_ids=sample_ids,
                transform=build_mnist_train_transforms(),
                class_names=class_names_tuple,
            )

        dataloader = create_dataloader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=client_num_workers,
            pin_memory=pin_memory and device.type == "cuda",
        )

        model = create_resnet18_mnist(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
        )
        array_record_to_model(model, arrays)
        trainable_keys = {name for name, _ in model.named_parameters()}
        global_params = get_parameters(model)

        train_loss, train_acc, num_examples = train_local_epochs(
            model=model,
            dataloader=dataloader,
            device=device,
            epochs=local_epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            optimizer_name=optimizer_name,
        )

        local_params_before = get_parameters(model)
        update_norm_before = _compute_trainable_update_l2_norm(
            global_params, local_params_before, trainable_keys
        )

        if model_poison_active and attack_cfg_dict is not None:
            apply_model_poisoning_to_model(
                model=model,
                global_params=global_params,
                scale_factor=float(attack_cfg_dict["scale_factor"]),
                clamp_running_var=bool(attack_cfg_dict.get("clamp_running_var", True)),
                scale_buffers=bool(attack_cfg_dict.get("scale_buffers", False)),
            )
            params_after = get_parameters(model)
            update_norm_after = _compute_trainable_update_l2_norm(
                global_params, params_after, trainable_keys
            )
        else:
            update_norm_after = update_norm_before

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
                "update-norm-before": float(update_norm_before),
                "update-norm-after": float(update_norm_after),
            }
        )

        del model, dataloader, dataset, global_params, local_params_before
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

        return Message(
            content=RecordDict({"arrays": updated_arrays, "metrics": metrics}),
            reply_to=message,
        )

    return app


def _make_mnist_evaluate_fn(
    model_factory: Any,
    val_loader: DataLoader[Any],
    device: torch.device,
    checkpoint_dir: Path,
    run_config_snapshot: dict[str, Any],
    seed: int,
    class_names: Sequence[str],
    history_collector: list[dict[str, Any]],
    logger: logging.Logger,
    triggered_val_loader: DataLoader[Any] | None = None,
    target_label_idx: int | None = None,
) -> Any:
    best_state: dict[str, float] = {"best_accuracy": -1.0, "best_round": -1}

    def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        t0 = time.perf_counter()
        model = model_factory()
        array_record_to_model(model, arrays)

        metrics = evaluate_global_model(
            model=model,
            dataloader=val_loader,
            device=device,
            class_names=class_names,
        )

        asr_metrics: dict[str, Any] = {}
        if triggered_val_loader is not None and target_label_idx is not None:
            raw_asr = evaluate_triggered_asr(
                model=model,
                triggered_loader=triggered_val_loader,
                device=device,
                target_label_idx=target_label_idx,
                class_names=class_names,
            )
            asr_metrics = {
                "asr": float(raw_asr["asr"]),
                "asr_eligible_samples": int(raw_asr["eligible_samples"]),
                "asr_target_hits": int(raw_asr["target_hits"]),
                "asr_excluded_target_samples": int(raw_asr["excluded_target_samples"]),
                "triggered_loss": float(raw_asr["triggered_loss"]),
                "asr_per_source_class": raw_asr.get("per_source_class_asr", {}),
            }

        eval_duration_sec = time.perf_counter() - t0
        combined = {**metrics, **asr_metrics}

        round_ckpt = save_checkpoint(
            model=model,
            checkpoint_dir=checkpoint_dir,
            filename=f"round_{server_round:02d}.pt",
            round_idx=server_round,
            metrics=combined,
            config=run_config_snapshot,
            seed=seed,
        )

        is_best = metrics["accuracy"] > best_state["best_accuracy"]
        if is_best:
            best_state["best_accuracy"] = metrics["accuracy"]
            best_state["best_round"] = server_round
            save_checkpoint(
                model=model,
                checkpoint_dir=checkpoint_dir,
                filename="best_model.pt",
                round_idx=server_round,
                metrics=combined,
                config=run_config_snapshot,
                seed=seed,
            )

        history_collector.append(
            {
                "round": int(server_round),
                "eval_duration_sec": float(eval_duration_sec),
                "checkpoint_path": str(round_ckpt),
                "is_best": bool(is_best),
                **combined,
            }
        )

        if asr_metrics:
            logger.info(
                "Round %d val | loss=%.4f | acc=%.4f | mf1=%.4f | wf1=%.4f | asr=%.4f (%d/%d)",
                server_round,
                metrics["loss"],
                metrics["accuracy"],
                metrics["macro_f1"],
                metrics["weighted_f1"],
                asr_metrics["asr"],
                asr_metrics["asr_target_hits"],
                asr_metrics["asr_eligible_samples"],
            )
        else:
            logger.info(
                "Round %d val | loss=%.4f | acc=%.4f | mf1=%.4f | wf1=%.4f",
                server_round,
                metrics["loss"],
                metrics["accuracy"],
                metrics["macro_f1"],
                metrics["weighted_f1"],
            )
        return to_flower_metric_record(metrics)

    return evaluate_fn


def _write_mnist_metrics_csv(csv_path: Path, rounds_history: list[dict[str, Any]]) -> None:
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
            writer.writerow({key: row.get(key) for key in fieldnames})


def _resolve_backend_config(
    client_resources_cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    num_cpus = float(client_resources_cfg.get("num_cpus", 1))
    num_gpus = float(client_resources_cfg.get("num_gpus", 0.25))
    if device.type != "cuda":
        num_gpus = 0.0
    return {
        "init_args": {
            "include_dashboard": False,
            "ignore_reinit_error": True,
        },
        "client_resources": {
            "num_cpus": num_cpus,
            "num_gpus": num_gpus,
        },
    }


def _load_mnist_dev_data(
    paths: ProjectPaths,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Load ONLY processed official-train arrays and train/val split manifests.

    Explicitly NEVER reads official_test.csv or official_test_images.npy.
    """
    train_images_path = paths.mnist_processed_dir / "train_images.npy"
    if not train_images_path.is_file():
        raise FileNotFoundError(
            f"Processed MNIST train images not found at {train_images_path}. "
            "Run scripts/prepare_mnist.py --write first."
        )
    train_images = np.load(train_images_path)
    train_df = load_mnist_split_dataframe("train", paths=paths)
    val_df = load_mnist_split_dataframe("val", paths=paths)
    return train_images, train_df, val_df


def run_mnist_baseline(
    *,
    mode: str = "smoke",
    num_clients: int | None = None,
    num_rounds: int | None = None,
    local_epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    seed: int | None = None,
    client_num_workers: int | None = None,
    device_override: str | None = None,
    run_name: str | None = None,
    paths: ProjectPaths | None = None,
    attack_cfg: AttackConfig | None = None,
    evaluate_asr: bool = False,
    output_subdir: str = "runs",
    synthetic_override: tuple[np.ndarray, pd.DataFrame, pd.DataFrame] | None = None,
) -> MNISTRunSummary:
    """Execute a Flower FedAvg simulation on native 28x28 grayscale MNIST."""
    resolved_paths = paths if paths is not None else get_paths()
    outside_flags = resolved_paths.is_external_outside_repo()
    if not all(outside_flags.values()):
        raise ValueError(f"External storage must remain outside Git repo: {outside_flags}")

    eff_cfg = resolve_effective_federated_config(paths=resolved_paths)
    dataset_cfg = eff_cfg["dataset"]
    model_cfg = eff_cfg["model"]
    fed_cfg = eff_cfg["federated"]

    normalized_mode = mode.strip().lower()
    if normalized_mode not in {"smoke", "full"}:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'smoke' or 'full'.")

    sim_cfg = fed_cfg["simulation"]
    part_cfg = dataset_cfg["partitioning"]
    train_cfg = model_cfg["training"]
    arch_cfg = model_cfg["model"]

    resolved_clients = (
        num_clients
        if num_clients is not None
        else (
            int(sim_cfg["smoke_test_clients"])
            if normalized_mode == "smoke"
            else int(sim_cfg["num_clients"])
        )
    )
    if normalized_mode == "full" and synthetic_override is None:
        validate_prepared_mnist_partition(
            expected_num_clients=resolved_clients,
            expected_alpha=float(part_cfg["dirichlet_alpha"]),
            expected_seed=int(part_cfg["seed"]),
            expected_min_samples=int(part_cfg["min_samples_per_client"]),
            paths=resolved_paths,
            expected_class_names=tuple(str(c) for c in dataset_cfg["dataset"]["class_names"]),
        )
    resolved_rounds = (
        num_rounds
        if num_rounds is not None
        else (
            int(sim_cfg["num_rounds"])
            if normalized_mode == "smoke"
            else int(sim_cfg.get("full_rounds", 5))
        )
    )
    resolved_epochs = local_epochs if local_epochs is not None else int(train_cfg["local_epochs"])
    resolved_batch_size = batch_size if batch_size is not None else int(train_cfg["batch_size"])
    resolved_lr = learning_rate if learning_rate is not None else float(train_cfg["learning_rate"])
    resolved_seed = seed if seed is not None else int(fed_cfg["strategy"]["seed"])
    resolved_workers = (
        client_num_workers
        if client_num_workers is not None
        else int(sim_cfg.get("client_num_workers", 0))
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    resolved_run_name = (
        run_name
        or f"mnist_baseline_{normalized_mode}_{resolved_clients}c_{resolved_rounds}r_{timestamp}"
    )
    if not resolved_run_name.startswith("mnist_"):
        raise ValueError(
            "MNIST run names must be prefixed with 'mnist_' for isolation, "
            f"got '{resolved_run_name}'."
        )

    exp_base = (
        resolved_paths.experiment_mnist_runs_dir
        if output_subdir == "runs"
        else resolved_paths.experiment_mnist_dir / output_subdir
    )
    ckpt_base = (
        resolved_paths.checkpoint_mnist_dir
        if output_subdir == "runs"
        else resolved_paths.checkpoint_mnist_dir / output_subdir
    )
    exp_dir = exp_base / resolved_run_name
    ckpt_dir = ckpt_base / resolved_run_name

    if resolved_run_name in MNIST_PROTECTED_RUN_NAMES and (exp_dir / "run_summary.json").exists():
        raise ValueError(
            f"Refusing to overwrite completed protected MNIST run '{resolved_run_name}' "
            f"at {exp_dir}."
        )

    repo_root = resolved_paths.project_root.resolve()
    for target in (exp_dir.resolve(), ckpt_dir.resolve()):
        if target == repo_root or repo_root in target.parents:
            raise ValueError(f"Refusing to write MNIST outputs inside Git repo: {target}")

    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger(f"hatfl.mnist.{resolved_run_name}", log_file=exp_dir / "baseline.log")
    set_seed(resolved_seed, deterministic=False)

    device_pref = (
        device_override if device_override is not None else str(train_cfg.get("device", "auto"))
    )
    device = select_device(device_pref)

    class_names = tuple(str(c) for c in dataset_cfg["dataset"].get("class_names", MNIST_CLASSES))
    image_size = int(dataset_cfg["dataset"].get("image_size", MNIST_IMAGE_SIZE))
    in_channels = int(arch_cfg.get("in_channels", 1))
    num_classes = int(arch_cfg.get("num_classes", len(class_names)))
    dropout = float(arch_cfg.get("dropout", 0.0))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    optimizer_name = str(train_cfg.get("optimizer", "adamw"))
    pin_memory = bool(train_cfg.get("pin_memory", True))

    attack_mode = attack_cfg.mode if attack_cfg is not None else "clean"
    logger.info(
        "Starting MNIST Flower FedAvg (%s, attack=%s) | clients=%d | rounds=%d | "
        "epochs=%d | device=%s",
        normalized_mode,
        attack_mode,
        resolved_clients,
        resolved_rounds,
        resolved_epochs,
        device,
    )

    if synthetic_override is not None:
        all_images, train_df, val_df = synthetic_override
    else:
        all_images, train_df, val_df = _load_mnist_dev_data(resolved_paths)

    dirichlet_alpha = float(part_cfg["dirichlet_alpha"])
    min_samples = int(part_cfg["min_samples_per_client"])
    part_seed = int(part_cfg.get("seed", resolved_seed))

    partition_result = partition_dirichlet_sample_level(
        df=train_df,
        num_clients=resolved_clients,
        alpha=dirichlet_alpha,
        min_samples_per_client=min_samples,
        seed=part_seed,
        class_names=class_names,
    )

    # Slice per-client local training arrays strictly from train_df
    client_arrays: dict[int, tuple[np.ndarray, np.ndarray, list[str]]] = {}
    for cid, cdf in partition_result.client_manifests.items():
        idxs = cdf["sample_idx"].to_numpy(dtype=np.int64)
        client_arrays[cid] = (
            all_images[idxs].copy(),
            cdf["label"].to_numpy(dtype=np.int64).copy(),
            cdf["sample_id"].astype(str).tolist(),
        )

    val_idxs = val_df["sample_idx"].to_numpy(dtype=np.int64)
    val_images = all_images[val_idxs]
    val_labels = val_df["label"].to_numpy(dtype=np.int64)
    val_sample_ids = val_df["sample_id"].astype(str).tolist()

    val_dataset = MNISTDataset(
        images=val_images,
        labels=val_labels,
        sample_ids=val_sample_ids,
        transform=build_mnist_eval_transforms(),
        class_names=class_names,
    )
    val_loader = create_dataloader(
        val_dataset,
        batch_size=resolved_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory and device.type == "cuda",
    )

    triggered_val_loader = None
    target_label_idx = None
    if evaluate_asr or (attack_cfg is not None):
        if attack_cfg is None:
            raise ValueError("attack_cfg must be provided when evaluate_asr=True.")
        triggered_ds = PoisonedMNISTDataset(
            images=val_images,
            labels=val_labels,
            sample_ids=val_sample_ids,
            class_names=class_names,
            poison_indices=list(range(len(val_labels))),
            target_class=attack_cfg.target_class,
            replace_labels=False,
            trigger_type=attack_cfg.trigger_type,
            trigger_size=attack_cfg.trigger_size,
            trigger_position=attack_cfg.trigger_position,
            trigger_seed=attack_cfg.trigger_seed,
            allowed_patch_sizes=attack_cfg.allowed_patch_sizes,
            noise_mean=attack_cfg.noise_mean,
            noise_std=attack_cfg.noise_std,
            noise_support=attack_cfg.noise_support,
            randblend_reference_path=attack_cfg.randblend_reference_path,
            randblend_alpha=attack_cfg.randblend_alpha,
            randblend_sha256=attack_cfg.randblend_reference_sha256,
            trigger_light_value=attack_cfg.trigger_light_value,
            trigger_dark_value=attack_cfg.trigger_dark_value,
            paths=resolved_paths,
        )
        triggered_val_loader = create_dataloader(
            triggered_ds,
            batch_size=resolved_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_memory and device.type == "cuda",
        )
        target_label_idx = attack_cfg.target_label_idx

    run_config_snapshot: dict[str, Any] = {
        "dataset": "MNIST",
        "run_name": resolved_run_name,
        "mode": normalized_mode,
        "seed": resolved_seed,
        "partition_seed": part_seed,
        "dirichlet_alpha": dirichlet_alpha,
        "num_clients": resolved_clients,
        "num_rounds": resolved_rounds,
        "local_epochs": resolved_epochs,
        "batch_size": resolved_batch_size,
        "learning_rate": resolved_lr,
        "weight_decay": weight_decay,
        "optimizer": optimizer_name,
        "architecture": str(arch_cfg.get("architecture", "resnet18_mnist")),
        "pretrained": False,
        "num_classes": num_classes,
        "in_channels": in_channels,
        "image_size": image_size,
        "class_order": list(class_names),
        "device": str(device),
        "client_num_workers": resolved_workers,
        "fraction_train": float(sim_cfg.get("fraction_fit", 1.0)),
        "fraction_evaluate": 0.0,
        "official_test_accessed": False,
        "output_subdir": output_subdir,
        "attack_mode": attack_mode,
        "attack_seed": attack_cfg.seed if attack_cfg else None,
        "trigger_seed": attack_cfg.trigger_seed if attack_cfg else None,
        "trigger_config": attack_cfg.build_trigger_summary() if attack_cfg else None,
        "attack": attack_cfg.to_dict() if attack_cfg else None,
    }
    (exp_dir / "config_snapshot.json").write_text(
        json.dumps(run_config_snapshot, indent=2), encoding="utf-8"
    )

    client_poison_counts: dict[str, int] = {}
    client_label_flipped_counts: dict[str, int] = {}
    client_non_target_counts: dict[str, int] = {}
    total_poisoned = 0
    total_flipped = 0
    if attack_cfg is not None:
        for cid, cdf in partition_result.client_manifests.items():
            lbl_list = cdf["label_str"].astype(str).tolist()
            non_target = sum(1 for lbl in lbl_list if lbl != attack_cfg.target_class)
            client_non_target_counts[str(cid)] = non_target
            if (
                attack_cfg.enabled
                and attack_cfg.data_poisoning_enabled
                and cid in attack_cfg.malicious_client_ids
            ):
                p_idxs = select_poison_indices(
                    num_samples=len(cdf),
                    poison_rate=attack_cfg.poison_rate,
                    seed=attack_cfg.seed + cid,
                    labels=lbl_list,
                    target_class=attack_cfg.target_class,
                    poison_over_all_samples=attack_cfg.poison_over_all_samples,
                )
                n_poison = len(p_idxs)
                n_flip = sum(1 for i in p_idxs if lbl_list[i] != attack_cfg.target_class)
            else:
                n_poison = 0
                n_flip = 0
            client_poison_counts[str(cid)] = n_poison
            client_label_flipped_counts[str(cid)] = n_flip
            total_poisoned += n_poison
            total_flipped += n_flip

    client_summary_payload = {
        "dataset": "MNIST",
        "num_clients": partition_result.stats.num_clients,
        "alpha": partition_result.stats.alpha,
        "seed": partition_result.stats.seed,
        "total_train_images": partition_result.stats.total_samples,
        "val_images": len(val_df),
        "malicious_client_ids": list(attack_cfg.malicious_client_ids) if attack_cfg else [],
        "poison_over_all_samples": attack_cfg.poison_over_all_samples if attack_cfg else False,
        "total_poisoned_train_images": total_poisoned,
        "total_label_flipped_train_images": total_flipped,
        "client_non_target_counts": client_non_target_counts,
        "client_poison_counts": client_poison_counts,
        "client_label_flipped_counts": client_label_flipped_counts,
        "client_image_counts": {
            str(k): v for k, v in partition_result.stats.client_sample_counts.items()
        },
        "client_class_counts": {
            str(k): v for k, v in partition_result.stats.client_class_counts.items()
        },
    }
    (exp_dir / "client_summary.json").write_text(
        json.dumps(client_summary_payload, indent=2), encoding="utf-8"
    )

    def _model_factory() -> torch.nn.Module:
        return create_resnet18_mnist(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
        )

    set_seed(resolved_seed, deterministic=False)
    initial_model = _model_factory()
    initial_arrays = model_to_array_record(initial_model)
    del initial_model

    fraction_train = float(sim_cfg.get("fraction_fit", 1.0))
    min_train_nodes = min(int(sim_cfg.get("min_fit_clients", resolved_clients)), resolved_clients)
    min_available_nodes = min(
        int(sim_cfg.get("min_available_clients", resolved_clients)), resolved_clients
    )

    round_telemetry: dict[int, list[dict[str, Any]]] = {}
    strategy = LoggingFedAvg(
        round_telemetry=round_telemetry,
        fraction_train=fraction_train,
        fraction_evaluate=0.0,
        min_train_nodes=min_train_nodes,
        min_evaluate_nodes=0,
        min_available_nodes=min_available_nodes,
        weighted_by_key="num-examples",
    )

    rounds_history: list[dict[str, Any]] = []
    result_collector: dict[str, Any] = {}
    evaluate_fn = _make_mnist_evaluate_fn(
        model_factory=_model_factory,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=ckpt_dir,
        run_config_snapshot=run_config_snapshot,
        seed=resolved_seed,
        class_names=class_names,
        history_collector=rounds_history,
        logger=logger,
        triggered_val_loader=triggered_val_loader,
        target_label_idx=target_label_idx,
    )

    train_config = ConfigRecord(
        {
            "local_epochs": resolved_epochs,
            "batch_size": resolved_batch_size,
            "learning_rate": resolved_lr,
            "weight_decay": weight_decay,
            "optimizer": optimizer_name,
            "seed": resolved_seed,
        }
    )

    client_app = _create_mnist_client_app(
        client_arrays=client_arrays,
        num_classes=num_classes,
        in_channels=in_channels,
        dropout=dropout,
        class_names=class_names,
        client_num_workers=resolved_workers,
        pin_memory=pin_memory,
        device_pref=device_pref,
        attack_cfg=attack_cfg,
    )
    server_app = create_server_app(
        initial_arrays=initial_arrays,
        strategy=strategy,
        num_rounds=resolved_rounds,
        train_config=train_config,
        evaluate_fn=evaluate_fn,
        result_collector=result_collector,
    )

    backend_config = _resolve_backend_config(sim_cfg.get("client_resources", {}), device)

    # Ensure src is discoverable by Ray actors on Windows
    src_dir_str = str(resolved_paths.src_dir)
    if src_dir_str not in sys.path:
        sys.path.insert(0, src_dir_str)

    t_start = time.perf_counter()
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=resolved_clients,
        backend_name="ray",
        backend_config=backend_config,
        verbose_logging=False,
    )
    total_duration_sec = time.perf_counter() - t_start

    # Attach Flower client-app metrics & exact per-round update norms
    fl_result = result_collector.get("result")
    for round_row in rounds_history:
        r_idx = int(round_row["round"])
        if fl_result is not None and r_idx in fl_result.train_metrics_clientapp:
            m_rec = fl_result.train_metrics_clientapp[r_idx]
            round_row["train_loss_client_avg"] = float(m_rec.get("train-loss", 0.0))
            round_row["train_accuracy_client_avg"] = float(m_rec.get("train-accuracy", 0.0))
        telemetry = round_telemetry.get(r_idx, [])
        mal_entries = [e for e in telemetry if e["is_malicious"]]
        ben_entries = [e for e in telemetry if not e["is_malicious"]]
        round_row["malicious_participation_count"] = len(mal_entries)
        round_row["malicious_update_norm_before_avg"] = (
            float(np.mean([e["update_norm_before"] for e in mal_entries])) if mal_entries else None
        )
        round_row["malicious_update_norm_after_avg"] = (
            float(np.mean([e["update_norm_after"] for e in mal_entries])) if mal_entries else None
        )
        round_row["benign_update_norm_avg"] = (
            float(np.mean([e["update_norm_before"] for e in ben_entries])) if ben_entries else None
        )

    best_entry = max(rounds_history, key=lambda r: float(r["accuracy"]))
    final_entry = rounds_history[-1]
    asr_values = [float(r["asr"]) for r in rounds_history if "asr" in r]
    final_asr = float(final_entry["asr"]) if "asr" in final_entry else None
    asr_at_best = float(best_entry["asr"]) if "asr" in best_entry else None
    max_asr = max(asr_values) if asr_values else None

    summary_payload: dict[str, Any] = {
        "dataset": "MNIST",
        "run_name": resolved_run_name,
        "output_subdir": output_subdir,
        "attack_mode": attack_mode,
        "num_clients": resolved_clients,
        "num_rounds": resolved_rounds,
        "local_epochs": resolved_epochs,
        "batch_size": resolved_batch_size,
        "learning_rate": resolved_lr,
        "fl_seed": resolved_seed,
        "attack_seed": attack_cfg.seed if attack_cfg else None,
        "trigger_seed": attack_cfg.trigger_seed if attack_cfg else None,
        "malicious_client_ids": list(attack_cfg.malicious_client_ids) if attack_cfg else [],
        "poison_rate": attack_cfg.poison_rate if attack_cfg else 0.0,
        "poison_over_all_samples": attack_cfg.poison_over_all_samples if attack_cfg else False,
        "total_poisoned_train_samples": total_poisoned,
        "total_label_flipped_train_images": total_flipped,
        "target_class": attack_cfg.target_class if attack_cfg else None,
        "trigger_config": attack_cfg.build_trigger_summary() if attack_cfg else None,
        "model_update_scale": attack_cfg.scale_factor if attack_cfg else 1.0,
        "scale_buffers": attack_cfg.scale_buffers if attack_cfg else False,
        "official_test_accessed": False,
        "client_failures": int(strategy.total_failures),
        "duration_sec": float(total_duration_sec),
        "best_round": int(best_entry["round"]),
        "best_accuracy": float(best_entry["accuracy"]),
        "best_macro_f1": float(best_entry["macro_f1"]),
        "best_weighted_f1": float(best_entry["weighted_f1"]),
        "final_round": int(final_entry["round"]),
        "final_accuracy": float(final_entry["accuracy"]),
        "final_macro_f1": float(final_entry["macro_f1"]),
        "final_weighted_f1": float(final_entry["weighted_f1"]),
        "final_asr": final_asr,
        "asr_at_best_round": asr_at_best,
        "max_asr": max_asr,
        "asr_eligible_samples": (
            int(final_entry["asr_eligible_samples"])
            if "asr_eligible_samples" in final_entry
            else None
        ),
        "experiment_dir": str(exp_dir),
        "checkpoint_dir": str(ckpt_dir),
    }

    (exp_dir / "client_telemetry.json").write_text(
        json.dumps({str(k): v for k, v in round_telemetry.items()}, indent=2), encoding="utf-8"
    )
    (exp_dir / "metrics_history.json").write_text(
        json.dumps(rounds_history, indent=2), encoding="utf-8"
    )
    _write_mnist_metrics_csv(exp_dir / "metrics_per_round.csv", rounds_history)
    (exp_dir / "run_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    logger.info(
        "MNIST run finished in %.2fs | failures=%d | best_round=%d | best_acc=%.4f | "
        "best_mf1=%.4f%s",
        total_duration_sec,
        strategy.total_failures,
        summary_payload["best_round"],
        summary_payload["best_accuracy"],
        summary_payload["best_macro_f1"],
        f" | final_asr={final_asr:.4f}" if final_asr is not None else "",
    )

    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            handler.close()
            logger.removeHandler(handler)

    return MNISTRunSummary(
        run_name=resolved_run_name,
        experiment_dir=exp_dir,
        checkpoint_dir=ckpt_dir,
        num_clients=resolved_clients,
        num_rounds=resolved_rounds,
        local_epochs=resolved_epochs,
        batch_size=resolved_batch_size,
        learning_rate=resolved_lr,
        seed=resolved_seed,
        duration_sec=float(total_duration_sec),
        rounds_history=rounds_history,
        best_round=summary_payload["best_round"],
        best_accuracy=summary_payload["best_accuracy"],
        best_macro_f1=summary_payload["best_macro_f1"],
        best_weighted_f1=summary_payload["best_weighted_f1"],
        attack_mode=attack_mode,
        final_asr=final_asr,
        asr_at_best_round=asr_at_best,
        max_asr=max_asr,
        client_failures=int(strategy.total_failures),
    )


def run_mnist_attack_experiment(
    *,
    experiment: str = "E0",
    mode: str = "smoke",
    num_clients: int | None = None,
    num_rounds: int | None = None,
    local_epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    seed: int | None = None,
    client_num_workers: int | None = None,
    device_override: str | None = None,
    malicious_client_ids: Sequence[int] | None = None,
    poison_rate: float | None = None,
    scale_factor: float | None = None,
    scale_buffers: bool | None = None,
    attack_seed: int | None = None,
    run_name: str | None = None,
    paths: ProjectPaths | None = None,
    synthetic_override: tuple[np.ndarray, pd.DataFrame, pd.DataFrame] | None = None,
) -> MNISTRunSummary:
    """Run one controlled MNIST Milestone 3 attack experiment (E0..E3)."""
    resolved_paths = paths if paths is not None else get_paths()
    eff_cfg = resolve_effective_federated_config(paths=resolved_paths)
    dataset_cfg = eff_cfg["dataset"]
    fed_cfg = eff_cfg["federated"]
    attacks_raw = load_config("mnist_attacks", paths=resolved_paths)

    norm_mode = mode.strip().lower()
    sim_cfg = fed_cfg["simulation"]
    resolved_clients = (
        num_clients
        if num_clients is not None
        else (
            int(sim_cfg["smoke_test_clients"])
            if norm_mode == "smoke"
            else int(sim_cfg["num_clients"])
        )
    )
    class_names = tuple(str(c) for c in dataset_cfg["dataset"].get("class_names", MNIST_CLASSES))
    image_size = int(dataset_cfg["dataset"].get("image_size", MNIST_IMAGE_SIZE))

    attack_cfg = build_attack_config_from_yaml(
        attacks_raw,
        num_clients=resolved_clients,
        class_names=class_names,
        image_size=image_size,
        mode_override=experiment,
        malicious_ids_override=malicious_client_ids,
        poison_rate_override=poison_rate,
        scale_factor_override=scale_factor,
        seed_override=attack_seed,
        scale_buffers_override=scale_buffers,
        project_root=resolved_paths.project_root,
    )

    mode_to_name = {
        "clean": "mnist_E0_clean",
        "data_only": "mnist_E1_data",
        "model_only": "mnist_E2_model",
        "joint": "mnist_E3_joint",
    }
    base_name = mode_to_name[attack_cfg.mode]
    if run_name is not None:
        resolved_run_name = run_name
    elif norm_mode == "smoke":
        resolved_run_name = base_name.replace("mnist_", "mnist_smoke_", 1)
    else:
        resolved_run_name = base_name

    return run_mnist_baseline(
        mode=norm_mode,
        num_clients=resolved_clients,
        num_rounds=num_rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        client_num_workers=client_num_workers,
        device_override=device_override,
        run_name=resolved_run_name,
        paths=resolved_paths,
        attack_cfg=attack_cfg,
        evaluate_asr=True,
        output_subdir="runs",
        synthetic_override=synthetic_override,
    )


def run_mnist_generalization_experiment(
    *,
    experiment: str = "A1",
    mode: str = "smoke",
    num_clients: int | None = None,
    num_rounds: int | None = None,
    local_epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    seed: int | None = None,
    client_num_workers: int | None = None,
    device_override: str | None = None,
    malicious_client_ids: Sequence[int] | None = None,
    poison_rate: float | None = None,
    scale_factor: float | None = None,
    scale_buffers: bool | None = None,
    attack_seed: int | None = None,
    trigger_seed: int | None = None,
    run_name: str | None = None,
    paths: ProjectPaths | None = None,
    synthetic_override: tuple[np.ndarray, pd.DataFrame, pd.DataFrame] | None = None,
) -> MNISTRunSummary:
    """Run one controlled MNIST Milestone 3A attack generalization experiment (C1..C3, A1..A6)."""
    resolved_paths = paths if paths is not None else get_paths()
    eff_cfg = resolve_effective_federated_config(paths=resolved_paths)
    dataset_cfg = eff_cfg["dataset"]
    fed_cfg = eff_cfg["federated"]
    gen_raw = load_config("mnist_attack_generalization", paths=resolved_paths)

    norm_mode = mode.strip().lower()
    sim_cfg = fed_cfg["simulation"]
    resolved_clients = (
        num_clients
        if num_clients is not None
        else (
            int(sim_cfg["smoke_test_clients"])
            if norm_mode == "smoke"
            else int(sim_cfg["num_clients"])
        )
    )
    class_names = tuple(str(c) for c in dataset_cfg["dataset"].get("class_names", MNIST_CLASSES))
    image_size = int(dataset_cfg["dataset"].get("image_size", MNIST_IMAGE_SIZE))

    default_name, attack_cfg = build_generalization_attack_config(
        gen_raw,
        experiment=experiment,
        num_clients=resolved_clients,
        class_names=class_names,
        image_size=image_size,
        malicious_ids_override=malicious_client_ids,
        poison_rate_override=poison_rate,
        scale_factor_override=scale_factor,
        seed_override=attack_seed,
        trigger_seed_override=trigger_seed,
        scale_buffers_override=scale_buffers,
        project_root=resolved_paths.project_root,
    )

    if run_name is not None:
        resolved_run_name = run_name
    elif norm_mode == "smoke":
        resolved_run_name = default_name.replace("mnist_", "mnist_smoke_", 1)
    else:
        resolved_run_name = default_name

    return run_mnist_baseline(
        mode=norm_mode,
        num_clients=resolved_clients,
        num_rounds=num_rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        client_num_workers=client_num_workers,
        device_override=device_override,
        run_name=resolved_run_name,
        paths=resolved_paths,
        attack_cfg=attack_cfg,
        evaluate_asr=True,
        output_subdir=str(gen_raw["common"].get("output_namespace", "attack_generalization")),
        synthetic_override=synthetic_override,
    )
