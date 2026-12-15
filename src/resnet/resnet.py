import pytorch_lightning as pl
import torch
from monai.networks.nets import ResNetFeatures
from torch import nn

from src.utils.utils import REPO_ROOT


def medicalnet_weights_path(pretrained_model):
    """Local MedicalNet weights (pretrained on 23 medical 3D datasets).

    Expects pretrained_weights/{pretrained_model}_23dataset.pth, downloaded from
    https://huggingface.co/TencentMedicalNet (see src/resnet/README.md).
    """
    path = REPO_ROOT / "pretrained_weights" / f"{pretrained_model}_23dataset.pth"
    if not path.exists():
        raise FileNotFoundError(
            f"Pretrained weights not found: {path}. "
            "See src/resnet/README.md for where to download them."
        )
    return path


class Ultrasound3DCNN(pl.LightningModule):
    def __init__(
        self,
        num_classes=1,
        lr=1e-4,
        pos_weight=1.0,
        weight_decay=1e-3,
        pretrained_model="resnet_18",
    ):
        super().__init__()

        self.save_hyperparameters()

        if pretrained_model == "resnet_18":
            feature_dim = 512
            model_name = "resnet18"
        elif pretrained_model == "resnet_50":
            feature_dim = 2048
            model_name = "resnet50"

        self.backbone = ResNetFeatures(
            model_name=model_name,
            pretrained=False,
            spatial_dims=3,
            in_channels=1,
        )

        checkpoint = torch.load(
            medicalnet_weights_path(pretrained_model),
            map_location="cpu",
            weights_only=True,  # the checkpoint only holds tensors
        )

        state_dict = checkpoint.get("state_dict", checkpoint)
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}

        self.backbone.load_state_dict(state_dict, strict=False)

        self.pool = nn.AdaptiveAvgPool3d(1)

        self.classifier = nn.Linear(feature_dim, num_classes)

        self.loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], dtype=torch.float32)
        )

    def forward(self, x):
        # x: [B, 1, D, H, W]

        features = self.backbone(x)[-1]
        # [B, 512, D', H', W']

        pooled = self.pool(features).flatten(1)
        # [B, 512]

        logits = self.classifier(pooled)

        return logits

    def training_step(self, batch, batch_idx):
        X, y = batch

        logits = self(X)
        loss = self.loss_fn(logits, y)

        self.log("train_loss", loss, on_step=False, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_idx):
        X, y = batch

        logits = self(X)
        loss = self.loss_fn(logits, y)

        self.log("val_loss", loss, on_step=False, on_epoch=True)

        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
