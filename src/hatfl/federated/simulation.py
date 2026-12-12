"""Flower + Ray simulation orchestration, artifact logging, and baseline runner."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from flwr.app import ConfigRecord
from flwr.simulation import run_simulation

from hatfl.data.ham10000 import (
    HAM10000_CLASSES,
    HAM10000Dataset,
    create_dataloader,
    load_split_dataframe,
)
from hatfl.data.partitioner import partition_dirichlet_lesion_grouped
from hatfl.data.transforms import get_transforms
from hatfl.federated.client_app import create_client_app
from hatfl.federated.server_app import create_server_app
from hatfl.federated.strategy import create_fedavg_strategy, make_server_evaluate_fn
from hatfl.models.model_utils import model_to_array_record
from hatfl.models.resnet import create_resnet18, select_device
from hatfl.utils.config import load_config
from hatfl.utils.logging import get_logger
from hatfl.utils.paths import ProjectPaths, get_paths
from hatfl.utils.reproducibility import set_seed


@dataclass(frozen=True)
class BaselineRunSummary:
    """Structured summary of a completed Flower FedAvg baseline simulation."""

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
        "train_loss_client_avg",
        "train_accuracy_client_avg",
        "eval_duration_sec",
        "is_best",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rounds_history:
            writer.writerow({key: row.get(key) for key in fieldnames})


def run_federated_baseline(
    *,
    mode: str = "smoke",
    num_clients: int | None = None,
    num_rounds: int | None = None,
    local_epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    seed: int | None = None,
    pretrained: bool | None = None,
    client_num_workers: int | None = None,
    device_override: str | None = None,
    run_name: str | None = None,
    paths: ProjectPaths | None = None,
    train_df_override: pd.DataFrame | None = None,
    val_df_override: pd.DataFrame | None = None,
    images_dir_override: Path | None = None,
) -> BaselineRunSummary:
    """Execute a Flower FedAvg simulation baseline on HAM10000 (or synthetic overrides)."""
    resolved_paths = paths if paths is not None else get_paths()

    outside_flags = resolved_paths.is_external_outside_repo()
    if not all(outside_flags.values()):
        raise ValueError(
            f"Experiment and checkpoint roots must stay outside Git repo: {outside_flags}"
        )

    dataset_cfg = load_config("dataset", paths=resolved_paths)
    model_cfg = load_config("model", paths=resolved_paths)
    fed_cfg = load_config("federated", paths=resolved_paths)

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
    resolved_pretrained = pretrained if pretrained is not None else bool(arch_cfg["pretrained"])
    resolved_client_workers = (
        client_num_workers
        if client_num_workers is not None
        else int(sim_cfg.get("client_num_workers", 0))
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    resolved_run_name = (
        run_name
        or f"baseline_{normalized_mode}_{resolved_clients}c_{resolved_rounds}r_{timestamp}"
    )

    exp_dir = resolved_paths.experiment_runs_dir / resolved_run_name
    ckpt_dir = resolved_paths.checkpoint_root / resolved_run_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger(f"hatfl.baseline.{resolved_run_name}", log_file=exp_dir / "baseline.log")
    set_seed(resolved_seed, deterministic=False)

    device_pref = (
        device_override if device_override is not None else str(train_cfg.get("device", "auto"))
    )
    device = select_device(device_pref)

    class_names = tuple(dataset_cfg["dataset"].get("class_names", HAM10000_CLASSES))
    image_size = int(dataset_cfg["dataset"].get("image_size", 224))
    in_channels = int(arch_cfg.get("in_channels", 3))
    num_classes = int(arch_cfg.get("num_classes", len(class_names)))
    dropout = float(arch_cfg.get("dropout", 0.0))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    optimizer_name = str(train_cfg.get("optimizer", "adamw"))
    pin_memory = bool(train_cfg.get("pin_memory", True))

    logger.info(
        "Starting Flower FedAvg baseline (%s) | clients=%d | rounds=%d | epochs=%d | device=%s",
        normalized_mode,
        resolved_clients,
        resolved_rounds,
        resolved_epochs,
        device,
    )

    # Load ONLY train and val manifests; test.csv is strictly excluded during baseline FL rounds.
    train_df = (
        train_df_override.copy()
        if train_df_override is not None
        else load_split_dataframe("train", paths=resolved_paths)
    )
    val_df = (
        val_df_override.copy()
        if val_df_override is not None
        else load_split_dataframe("val", paths=resolved_paths)
    )
    images_dir = (
        images_dir_override
        if images_dir_override is not None
        else resolved_paths.dataset_images_dir
    )

    dirichlet_alpha = float(part_cfg["dirichlet_alpha"])
    min_samples = int(part_cfg["min_samples_per_client"])
    part_seed = int(part_cfg.get("seed", resolved_seed))

    partition_result = partition_dirichlet_lesion_grouped(
        df=train_df,
        num_clients=resolved_clients,
        alpha=dirichlet_alpha,
        min_samples_per_client=min_samples,
        seed=part_seed,
        class_names=class_names,
    )

    val_dataset = HAM10000Dataset(
        manifest=val_df,
        images_dir=images_dir,
        transform=get_transforms("val", image_size=image_size),
        class_names=class_names,
        return_metadata=False,
    )
    val_loader = create_dataloader(
        val_dataset,
        batch_size=resolved_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory and device.type == "cuda",
    )

    run_config_snapshot: dict[str, Any] = {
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
        "architecture": str(arch_cfg.get("architecture", "resnet18")),
        "pretrained": resolved_pretrained,
        "num_classes": num_classes,
        "in_channels": in_channels,
        "image_size": image_size,
        "class_order": list(class_names),
        "device": str(device),
        "client_num_workers": resolved_client_workers,
        "fraction_train": float(sim_cfg.get("fraction_fit", 1.0)),
        "fraction_evaluate": 0.0,
    }
    (exp_dir / "config_snapshot.json").write_text(
        json.dumps(run_config_snapshot, indent=2), encoding="utf-8"
    )
    client_summary_payload = {
        "num_clients": partition_result.stats.num_clients,
        "alpha": partition_result.stats.alpha,
        "seed": partition_result.stats.seed,
        "total_train_images": partition_result.stats.total_images,
        "total_train_lesions": partition_result.stats.total_lesions,
        "val_images": len(val_df),
        "val_lesions": int(val_df["lesion_id"].nunique()) if "lesion_id" in val_df.columns else 0,
        "client_image_counts": {
            str(k): v for k, v in partition_result.stats.client_image_counts.items()
        },
        "client_lesion_counts": {
            str(k): v for k, v in partition_result.stats.client_lesion_counts.items()
        },
        "client_class_counts": {
            str(k): v for k, v in partition_result.stats.client_class_counts.items()
        },
    }
    (exp_dir / "client_summary.json").write_text(
        json.dumps(client_summary_payload, indent=2), encoding="utf-8"
    )

    def _model_factory() -> torch.nn.Module:
        return create_resnet18(
            num_classes=num_classes,
            in_channels=in_channels,
            pretrained=False,
            dropout=dropout,
        )

    initial_model = create_resnet18(
        num_classes=num_classes,
        in_channels=in_channels,
        pretrained=resolved_pretrained,
        dropout=dropout,
    )
    initial_arrays = model_to_array_record(initial_model)
    del initial_model

    fraction_train = float(sim_cfg.get("fraction_fit", 1.0))
    min_train_nodes = min(int(sim_cfg.get("min_fit_clients", resolved_clients)), resolved_clients)
    min_available_nodes = min(
        int(sim_cfg.get("min_available_clients", resolved_clients)), resolved_clients
    )

    strategy = create_fedavg_strategy(
        fraction_train=fraction_train,
        fraction_evaluate=0.0,
        min_train_nodes=min_train_nodes,
        min_evaluate_nodes=0,
        min_available_nodes=min_available_nodes,
    )

    rounds_history: list[dict[str, Any]] = []
    result_collector: dict[str, Any] = {}

    evaluate_fn = make_server_evaluate_fn(
        model_factory=_model_factory,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=ckpt_dir,
        run_config_snapshot=run_config_snapshot,
        seed=resolved_seed,
        class_names=class_names,
        history_collector=rounds_history,
        logger=logger,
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

    client_app = create_client_app(
        client_manifests=partition_result.client_manifests,
        images_dir=images_dir,
        src_dir=resolved_paths.src_dir,
        num_classes=num_classes,
        in_channels=in_channels,
        dropout=dropout,
        image_size=image_size,
        class_names=class_names,
        client_num_workers=resolved_client_workers,
        pin_memory=pin_memory,
        device_pref=device_pref,
    )
    server_app = create_server_app(
        initial_arrays=initial_arrays,
        strategy=strategy,
        num_rounds=resolved_rounds,
        train_config=train_config,
        evaluate_fn=evaluate_fn,
        result_collector=result_collector,
    )

    backend_config = _resolve_backend_config(
        client_resources_cfg=sim_cfg.get("client_resources", {}),
        device=device,
    )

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

    # Attach aggregated client training metrics per round
    fl_result = result_collector.get("result")
    if fl_result is not None:
        for round_row in rounds_history:
            r_idx = int(round_row["round"])
            if r_idx in fl_result.train_metrics_clientapp:
                m_rec = fl_result.train_metrics_clientapp[r_idx]
                round_row["train_loss_client_avg"] = float(m_rec.get("train-loss", 0.0))
                round_row["train_accuracy_client_avg"] = float(m_rec.get("train-accuracy", 0.0))

    if not rounds_history:
        raise RuntimeError("Simulation finished without recording server evaluation history.")

    best_entry = max(rounds_history, key=lambda r: float(r["accuracy"]))
    summary_payload = {
        "run_name": resolved_run_name,
        "duration_sec": float(total_duration_sec),
        "best_round": int(best_entry["round"]),
        "best_accuracy": float(best_entry["accuracy"]),
        "best_macro_f1": float(best_entry["macro_f1"]),
        "best_weighted_f1": float(best_entry["weighted_f1"]),
        "final_round": int(rounds_history[-1]["round"]),
        "final_accuracy": float(rounds_history[-1]["accuracy"]),
        "final_macro_f1": float(rounds_history[-1]["macro_f1"]),
        "experiment_dir": str(exp_dir),
        "checkpoint_dir": str(ckpt_dir),
    }

    (exp_dir / "metrics_history.json").write_text(
        json.dumps(rounds_history, indent=2), encoding="utf-8"
    )
    _write_metrics_csv(exp_dir / "metrics_per_round.csv", rounds_history)
    (exp_dir / "run_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    logger.info(
        "Baseline run finished in %.2fs | best_round=%d | best_acc=%.4f | best_macro_f1=%.4f",
        total_duration_sec,
        summary_payload["best_round"],
        summary_payload["best_accuracy"],
        summary_payload["best_macro_f1"],
    )

    return BaselineRunSummary(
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
    )
