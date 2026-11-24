
import torch
import torch.nn as nn
import pytorch_lightning as pl


class BinaryAttentionMIL(pl.LightningModule):
    def __init__(
        self,
        feature_dim=768,
        hidden_dim=128,
        lr=1e-3,
        pos_weight=1.0, 
        weight_decay=1e-2
    ):
        super().__init__()

        self.save_hyperparameters()

        self.attention = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

        self.classifier = nn.Linear(feature_dim, 1)

        self.loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], dtype=torch.float32)
        )

    def forward(self, x):
        # x: [batch, slices, 768]

        scores = self.attention(x)
        # [batch, slices, 1]

        weights = torch.softmax(scores, dim=1)

        pooled = torch.sum(weights * x, dim=1)
        # [batch, 768]

        logits = self.classifier(pooled)
        # [batch, 1]

        return logits, weights

    def training_step(self, batch, batch_idx):
        features, labels = batch

        logits, _ = self(features)

        labels = labels.float().view_as(logits)
        loss = self.loss_fn(logits, labels)

        self.log(
            "train_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=features.size(0)
        )

        return loss

    def validation_step(self, batch, batch_idx):
        features, labels = batch

        logits, _ = self(features)

        labels = labels.float().view_as(logits)
        loss = self.loss_fn(logits, labels)

        self.log(
            "val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=features.size(0)
        )

        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay
        )
