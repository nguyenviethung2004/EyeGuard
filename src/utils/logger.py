import wandb
import torch
def log_metrics(epoch, train_loss, val_loss, train_metrics, val_metrics):
    print(f"\nEpoch {epoch}")

    print("\nTRAIN METRICS")
    print(f"Loss:      {train_loss:.4f}")
    print(f"Accuracy:  {train_metrics['accuracy']:.4f}")
    print(f"Precision: {train_metrics['precision']:.4f}")
    print(f"Recall:    {train_metrics['recall']:.4f}")
    print(f"F1 Score:  {train_metrics['f1']:.4f}")

    print("\nVALIDATION METRICS")
    print(f"Loss:      {val_loss:.4f}")
    print(f"Accuracy:  {val_metrics['accuracy']:.4f}")
    print(f"Precision: {val_metrics['precision']:.4f}")
    print(f"Recall:    {val_metrics['recall']:.4f}")
    print(f"F1 Score:  {val_metrics['f1']:.4f}")
    print("Confusion Matrix:")

# cm = confusion_matrix(all_labels, all_preds)

# wandb.log({
#     "epoch": epoch,
#     "confusion_matrix": wandb.plot.confusion_matrix(
#         y_true=all_labels,
#         preds=all_preds,
#         class_names=[0,1,2,3,4]  # danh sách class của bạn
#     )
# })


def log_confusion_matrix(cm, class_names, name):
    table = wandb.Table(columns=["Actual", "Predicted", "Count"])
    
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            table.add_data(class_names[i], class_names[j], int(cm[i][j]))

    wandb.log({name: table})
device = "cuda" if torch.cuda.is_available() else "cpu"
class_names = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]


# log_confusion_matrix(train_cm, class_names, "Train Confusion Matrix")
# log_confusion_matrix(val_cm, class_names, "Validation Confusion Matrix")