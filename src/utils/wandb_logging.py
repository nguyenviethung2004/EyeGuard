import wandb

def wandb_log(epoch, train_loss, val_loss, train_metrics, val_metrics, lr=None):
    log_data = {
        "epoch": epoch,

        # TRAIN
        "train/loss": train_loss,
        "train/accuracy": train_metrics["accuracy"],
        "train/precision": train_metrics["precision"],
        "train/recall": train_metrics["recall"],
        "train/f1": train_metrics["f1"],

        # VAL
        "val/loss": val_loss,
        "val/accuracy": val_metrics["accuracy"],
        "val/precision": val_metrics["precision"],
        "val/recall": val_metrics["recall"],
        "val/f1": val_metrics["f1"],
    }

    if lr is not None:
        log_data["learning_rate"] = lr

    wandb.log(log_data)
