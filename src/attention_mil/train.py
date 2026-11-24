
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger

from pathlib import Path
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)

import pandas as pd
import matplotlib.pyplot as plt

from src.attention_mil.binary_attention_mil import BinaryAttentionMIL


def train_model(
    train_loader,
    val_loader,
    input_dim=768,
    hidden_dim=128,
    lr=1e-3,
    epochs=100,
    patience=15,
    pos_weight=1.0,
    output_dir="results/attention_mil",
    weight_decay=1e-3
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = BinaryAttentionMIL(
        feature_dim=input_dim,
        hidden_dim=hidden_dim,
        lr=lr,
        pos_weight=pos_weight,
        weight_decay=weight_decay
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
        save_dir=output_dir,
        name="training_logs"
    )

    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="auto",
        devices=1,
        callbacks=[checkpoint, early_stopping],
        default_root_dir=output_dir,
        log_every_n_steps=1,
        logger=logger
    )

    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader
    )

    plot_loss(logger, output_dir)

    best_model = BinaryAttentionMIL.load_from_checkpoint(
        checkpoint.best_model_path
    )

    return best_model

def plot_loss(logger, output_dir):
    metrics = pd.read_csv(logger.log_dir + "/metrics.csv")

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

    plt.savefig(output_dir / "loss_curve.png", dpi=300)
    plt.close()