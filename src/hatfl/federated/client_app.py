"""Flower ClientApp implementation for local HAM10000 federated training."""

from __future__ import annotations

import gc
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
import torch
from flwr.app import Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from hatfl.data.ham10000 import HAM10000_CLASSES, HAM10000Dataset, create_dataloader
from hatfl.data.transforms import get_transforms
from hatfl.models.model_utils import (
    array_record_to_model,
    model_to_array_record,
    train_local_epochs,
)
from hatfl.models.resnet import create_resnet18, select_device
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
) -> ClientApp:
    """Create a Flower ClientApp executing local training on assigned train partitions only."""
    compact_records = build_compact_client_records(client_manifests)
    images_dir_str = str(images_dir)
    src_dir_str = str(src_dir)
    class_names_tuple = tuple(class_names)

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

        train_loss, train_acc, num_examples = train_local_epochs(
            model=model,
            dataloader=dataloader,
            device=device,
            epochs=local_epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            optimizer_name=optimizer_name,
        )

        updated_arrays = model_to_array_record(model)
        metrics = MetricRecord(
            {
                "num-examples": int(num_examples),
                "train-loss": float(train_loss),
                "train-accuracy": float(train_acc),
            }
        )

        del model, dataloader, dataset
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

        return Message(
            content=RecordDict({"arrays": updated_arrays, "metrics": metrics}),
            reply_to=message,
        )

    return app
