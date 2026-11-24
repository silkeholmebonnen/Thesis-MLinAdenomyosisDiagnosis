import torch
import torch.nn as nn
import pytorch_lightning as pl

import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)

from src.resnet.resnet import Ultrasound3DCNN

def train_model(
    train_loader,
    val_loader,
    lr=1e-4,
    epochs=100,
    patience=15,
    pos_weight=1.0,
    output_dir="results/resnet_3d",
    weight_decay=1e-3,
    pretrained_model="resnet_18"
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = Ultrasound3DCNN(
        lr=lr,
        pos_weight=pos_weight,
        weight_decay=weight_decay,
        pretrained_model=pretrained_model
    )

    checkpoint = ModelCheckpoint(
        dirpath=output_dir,
        filename="best",
        monitor="val_loss",
        mode="min",
        save_top_k=1
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=patience
    )

    logger = CSVLogger(
        save_dir=str(output_dir),
        name="training_logs"
    )

    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="gpu",
        devices=1,
        precision="16-mixed",
        profiler="simple",
        callbacks=[checkpoint, early_stopping],
        default_root_dir=str(output_dir),
        log_every_n_steps=1,
        logger=logger
    )

    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader
    )

    plot_loss(logger, output_dir)

    best_model = Ultrasound3DCNN.load_from_checkpoint(
        checkpoint.best_model_path
    )

    return best_model


def plot_loss(logger, output_dir):
    metrics = pd.read_csv(
        Path(logger.log_dir) / "metrics.csv"
    )

    train_loss = metrics.dropna(subset=["train_loss"])
    val_loss = metrics.dropna(subset=["val_loss"])

    plt.figure(figsize=(8, 5))

    plt.plot(
        train_loss["epoch"],
        train_loss["train_loss"],
        label="Training loss"
    )

    plt.plot(
        val_loss["epoch"],
        val_loss["val_loss"],
        label="Validation loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig(
        Path(output_dir) / "loss_curve.png",
        dpi=300
    )
    plt.close()