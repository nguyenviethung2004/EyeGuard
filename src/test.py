import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from src.models.resnet import ResNet50FineTuning
from src.data_process.dataset import DRDataset, get_test_loader
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode

test_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


test_loader = get_test_loader(
    test_dir=r"D:\Model\mode_eye\data\data_split_zip",
    transform=test_transform,
    batch_size=16
)

def compute_confusion_matrix(model, dataloader, device, num_classes):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = torch.argmax(F.softmax(outputs, dim=1), dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    return cm

if __name__ == "__main__": 
    device = "cuda" if torch.cuda.is_available() else "cpu"

    num_classes = 5
    model = ResNet50FineTuning(num_class=num_classes)
    model.load_state_dict(torch.load(r"D:\Model\mode_eye\data\best_model.pth", map_location=device))
    model.to(device)
    model.eval()
    
    cm = compute_confusion_matrix(model, test_loader, device, num_classes)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["0","1","2","3","4"],
                yticklabels=["0","1","2","3","4"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - Test Set")
    plt.show()
