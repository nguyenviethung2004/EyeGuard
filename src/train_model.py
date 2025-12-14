from src.data_process.transforms import get_transforms
from src.data_process.dataset import get_loaders
from src.utils.validation import validate
import torch.nn as nn
import torch.optim as optim
import torch
from src.train.train_loop import train_one_epoch
from src.utils.metrics import compute_metrics
from src.utils.logger import log_metrics
from src.utils.wandb_logging import wandb_log
import wandb
from src.models.resnet import ResNet50FineTuning
from src.models.efficientnet import EfficientNetB0FineTuning
train_tf, val_tf = get_transforms()

train_loader, val_loader = get_loaders(
    train_dir="data/train",
    val_dir="data/val",
    batch_size=16,
    train_tf=train_tf,
    val_tf=val_tf
)

def train_model(model, train_loader, val_loader, num_epochs=100, lr=1e-4, device="cuda"):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.0001)

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=1
    )

    best_val_f1 = 0

    for epoch in range(1, num_epochs + 1):

        train_loss, train_acc, t_prec, t_rec, t_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc, v_prec, v_rec, v_f1 = validate(
            model, val_loader, criterion, device
        )

        scheduler.step(epoch)

        train_metrics = compute_metrics([], [])  
        train_metrics = {
            "accuracy": train_acc,
            "precision": t_prec,
            "recall": t_rec,
            "f1": t_f1
        }

        val_metrics = {
            "accuracy": val_acc,
            "precision": v_prec,
            "recall": v_rec,
            "f1": v_f1
        }

        log_metrics(epoch, train_loss, val_loss, train_metrics, val_metrics)

        wandb_log(
            epoch,
            train_loss,
            val_loss,
            train_metrics,
            val_metrics,
            lr=optimizer.param_groups[0]["lr"]
        )

        if v_f1 > best_val_f1:
            best_val_f1 = v_f1
            torch.save(model.state_dict(), "best_model.pth")
            print("✔ Saved new BEST model")

    print("\nTRAINING DONE!")
    print(f"Best Val F1 = {best_val_f1:.4f} epoch {epoch}")


wandb.init(
    project="Eye_Class",
    name="resnet50", 
    config={
        "model": "resnet50",
        "batch_size": 16,
        "lr": 1e-4,
        "epochs": 100,
        "weight_decay": 0.0001,
    }
)

model = ResNet50FineTuning(5)
model = EfficientNetB0FineTuning(5)
train_model(model, train_loader, val_loader)
