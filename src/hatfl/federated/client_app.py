"""Flower ClientApp implementation supporting clean and backdoor-attacked clients."""

from __future__ import annotations

import gc
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from flwr.app import Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from hatfl.attacks.attack_config import AttackConfig
from hatfl.attacks.data_poisoning import PoisonedHAM10000Dataset, select_poison_indices
from hatfl.attacks.model_poisoning import apply_model_poisoning_to_model
from hatfl.data.ham10000 import HAM10000_CLASSES, HAM10000Dataset, create_dataloader
from hatfl.data.transforms import get_transforms
from hatfl.models.model_utils import (
    array_record_to_model,
    get_parameters,
    model_to_array_record,
    train_local_epochs,
)
from hatfl.models.resnet import create_resnet18, select_device
from hatfl.utils.logging import get_logger
from hatfl.utils.reproducibility import set_seed


def build_compact_client_records(
    client_manifests: Mapping[int, pd.DataFrame],
) -> dict[int, list[tuple[str, str]]]:
    """Extract compact (image_id, dx) tuples per client for lightweight Ray serialization."""
    compact: dict[int, list[tuple[str, str]]] = {}
    for cid, df in client_manifests.items():
        compact[int(cid)] = list(
            zip(df["image_id"].astype(str).tolist(), df["dx"].astype(str).tolist(), strict=True)
        )
    return compact


def create_client_app(
    client_manifests: Mapping[int, pd.DataFrame],
    images_dir: Path,
    src_dir: Path,
    num_classes: int = 7,
    in_channels: int = 3,
    dropout: float = 0.0,
    image_size: int = 224,
    class_names: Sequence[str] = HAM10000_CLASSES,
    client_num_workers: int = 0,
    pin_memory: bool = True,
    device_pref: str = "auto",
    attack_cfg: AttackConfig | None = None,
) -> ClientApp:
    """Create a Flower ClientApp executing local training on assigned train partitions only."""
    compact_records = build_compact_client_records(client_manifests)
    images_dir_str = str(images_dir)
    src_dir_str = str(src_dir)
    class_names_tuple = tuple(class_names)
    attack_cfg_dict: dict[str, Any] | None = (
        attack_cfg.to_dict() if attack_cfg is not None else None
    )

    app = ClientApp()

    @app.train()
    def train(message: Message, context: Context) -> Message:
        if src_dir_str not in sys.path:
            sys.path.insert(0, src_dir_str)

        partition_id = int(context.node_config["partition-id"])
        if partition_id not in compact_records:
            raise KeyError(f"Partition ID {partition_id} not found in client manifests.")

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

        client_df = pd.DataFrame(compact_records[partition_id], columns=["image_id", "dx"])

        is_malicious = False
        data_poison_active = False
        model_poison_active = False
        if attack_cfg_dict is not None and bool(attack_cfg_dict["enabled"]):
            start_round = int(attack_cfg_dict["start_round"])
            malicious_ids = set(int(c) for c in attack_cfg_dict["malicious_client_ids"])
            if server_round >= start_round and partition_id in malicious_ids:
                is_malicious = True
                data_poison_active = bool(attack_cfg_dict["data_poisoning_enabled"])
                model_poison_active = bool(attack_cfg_dict["model_poisoning_enabled"])

        if is_malicious:
            actor_logger = get_logger(f"hatfl.client_{partition_id:02d}")
            actor_logger.info(
                "Malicious client %d | round=%d | mode=%s | data_poison=%s (rate=%.2f) | "
                "model_poison=%s (scale=%.2f) | target=%s",
                partition_id,
                server_round,
                attack_cfg_dict["mode"],
                data_poison_active,
                float(attack_cfg_dict["poison_rate"]),
                model_poison_active,
                float(attack_cfg_dict["scale_factor"]),
                attack_cfg_dict["target_class"],
            )

        if data_poison_active and attack_cfg_dict is not None:
            poison_seed = int(attack_cfg_dict["seed"]) + partition_id
            trigger_seed = int(attack_cfg_dict.get("trigger_seed", attack_cfg_dict["seed"]))
            poison_indices = select_poison_indices(
                num_samples=len(client_df),
                poison_rate=float(attack_cfg_dict["poison_rate"]),
                seed=poison_seed,
                labels=client_df["dx"].tolist(),
                target_class=str(attack_cfg_dict["target_class"]),
                poison_over_all_samples=bool(attack_cfg_dict.get("poison_over_all_samples", True)),
            )
            dataset = PoisonedHAM10000Dataset(
                manifest=client_df,
                images_dir=Path(images_dir_str),
                split="train",
                image_size=image_size,
                class_names=class_names_tuple,
                poison_indices=poison_indices,
                target_class=str(attack_cfg_dict["target_class"]),
                replace_labels=True,
                trigger_type=str(attack_cfg_dict["trigger_type"]),
                trigger_size=int(attack_cfg_dict["trigger_size"]),
                trigger_position=str(attack_cfg_dict["trigger_position"]),
                trigger_seed=trigger_seed,
                allowed_patch_sizes=tuple(
                    attack_cfg_dict.get("allowed_patch_sizes", (3, 5, 7, 9))
                ),
                noise_mean=float(attack_cfg_dict.get("noise_mean", 0.0)),
                noise_std=float(attack_cfg_dict.get("noise_std", 25.0)),
                noise_support=str(attack_cfg_dict.get("noise_support", "full_image")),
                randblend_reference_path=attack_cfg_dict.get("randblend_reference_path"),
                randblend_alpha=float(attack_cfg_dict.get("randblend_alpha", 0.20)),
                randblend_sha256=attack_cfg_dict.get("randblend_reference_sha256"),
                trigger_light_value=int(attack_cfg_dict.get("trigger_light_value", 255)),
                trigger_dark_value=int(attack_cfg_dict.get("trigger_dark_value", 0)),
            )
        else:
            dataset = HAM10000Dataset(
                manifest=client_df,
                images_dir=Path(images_dir_str),
                transform=get_transforms("train", image_size=image_size),
                class_names=class_names_tuple,
                return_metadata=False,
            )

        dataloader = create_dataloader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=client_num_workers,
            pin_memory=pin_memory and device.type == "cuda",
        )

        # Clients receive all weights from the server ArrayRecord; pretrained download is skipped.
        model = create_resnet18(
            num_classes=num_classes,
            in_channels=in_channels,
            pretrained=False,
            dropout=dropout,
        )
        array_record_to_model(model, arrays)

        global_params = get_parameters(model) if model_poison_active else None

        train_loss, train_acc, num_examples = train_local_epochs(
            model=model,
            dataloader=dataloader,
            device=device,
            epochs=local_epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            optimizer_name=optimizer_name,
        )

        if model_poison_active and global_params is not None and attack_cfg_dict is not None:
            apply_model_poisoning_to_model(
                model=model,
                global_params=global_params,
                scale_factor=float(attack_cfg_dict["scale_factor"]),
                clamp_running_var=bool(attack_cfg_dict.get("clamp_running_var", True)),
                scale_buffers=bool(attack_cfg_dict.get("scale_buffers", False)),
            )

        updated_arrays = model_to_array_record(model)
        metrics = MetricRecord(
            {
                "num-examples": int(num_examples),
                "train-loss": float(train_loss),
                "train-accuracy": float(train_acc),
            }
        )

        del model, dataloader, dataset, global_params
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

        return Message(
            content=RecordDict({"arrays": updated_arrays, "metrics": metrics}),
            reply_to=message,
        )

    return app
