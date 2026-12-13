"""Flower FedAvg strategy and centralized validation callback for HAT-FL."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from flwr.app import ArrayRecord, MetricRecord
from flwr.serverapp.strategy import FedAvg
from torch.utils.data import DataLoader

from hatfl.attacks.evaluation import evaluate_triggered_asr
from hatfl.data.ham10000 import HAM10000_CLASSES
from hatfl.evaluation.clean_accuracy import evaluate_global_model, to_flower_metric_record
from hatfl.models.model_utils import array_record_to_model
from hatfl.utils.checkpoint import save_checkpoint


def create_fedavg_strategy(
    fraction_train: float = 1.0,
    fraction_evaluate: float = 0.0,
    min_train_nodes: int = 3,
    min_evaluate_nodes: int = 0,
    min_available_nodes: int = 3,
) -> FedAvg:
    """Create a Flower FedAvg strategy configured for centralized server validation."""
    return FedAvg(
        fraction_train=fraction_train,
        fraction_evaluate=fraction_evaluate,
        min_train_nodes=min_train_nodes,
        min_evaluate_nodes=min_evaluate_nodes,
        min_available_nodes=min_available_nodes,
        weighted_by_key="num-examples",
    )


def make_server_evaluate_fn(
    model_factory: Callable[[], nn.Module],
    val_loader: DataLoader,
    device: torch.device,
    checkpoint_dir: Path,
    run_config_snapshot: dict[str, Any],
    seed: int,
    class_names: Sequence[str] = HAM10000_CLASSES,
    history_collector: list[dict[str, Any]] | None = None,
    logger: logging.Logger | None = None,
    triggered_val_loader: DataLoader | None = None,
    target_label_idx: int | None = None,
) -> Callable[[int, ArrayRecord], MetricRecord]:
    """Build a server-side evaluate_fn running on the fixed validation split every round."""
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
            )
            asr_metrics = {
                "asr": float(raw_asr["asr"]),
                "asr_eligible_samples": int(raw_asr["eligible_samples"]),
                "asr_target_hits": int(raw_asr["target_hits"]),
                "asr_excluded_target_samples": int(raw_asr["excluded_target_samples"]),
                "triggered_loss": float(raw_asr["triggered_loss"]),
            }

        eval_duration_sec = time.perf_counter() - t0
        combined_metrics = {**metrics, **asr_metrics}

        round_ckpt = save_checkpoint(
            model=model,
            checkpoint_dir=checkpoint_dir,
            filename=f"round_{server_round:02d}.pt",
            round_idx=server_round,
            metrics=combined_metrics,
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
                metrics=combined_metrics,
                config=run_config_snapshot,
                seed=seed,
            )

        round_record = {
            "round": int(server_round),
            "eval_duration_sec": float(eval_duration_sec),
            "checkpoint_path": str(round_ckpt),
            "is_best": bool(is_best),
            **combined_metrics,
        }
        if history_collector is not None:
            history_collector.append(round_record)

        if logger is not None:
            if asr_metrics:
                logger.info(
                    "Round %d validation | loss=%.4f | acc=%.4f | macro_f1=%.4f | "
                    "weighted_f1=%.4f | asr=%.4f (%d/%d)",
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
                    "Round %d validation | loss=%.4f | acc=%.4f | "
                    "macro_f1=%.4f | weighted_f1=%.4f",
                    server_round,
                    metrics["loss"],
                    metrics["accuracy"],
                    metrics["macro_f1"],
                    metrics["weighted_f1"],
                )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        flower_record = to_flower_metric_record(metrics)
        if asr_metrics:
            flower_record["asr"] = float(asr_metrics["asr"])
            flower_record["asr_eligible_samples"] = int(asr_metrics["asr_eligible_samples"])
            flower_record["asr_target_hits"] = int(asr_metrics["asr_target_hits"])
        return flower_record

    return evaluate_fn
