import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
import torch
import torch.nn.functional as F
from PIL import Image
from src.models.resnet import ResNet50FineTuning

test_transform = T.Compose([
    T.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

def predict_one_image(image_path: str, model, device, transform, class_names=None):


    model.eval()

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)  
    image = image.to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = F.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()

    if class_names is not None:
        return class_names[pred_class], confidence
    return pred_class, confidence



if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    num_classes = 5
    model = ResNet50FineTuning(num_class=num_classes)
    model.load_state_dict(
        torch.load(
            r"D:\Model\mode_eye\models\best_model_resnet.pth",
            map_location=device
        )
    )
    model.to(device)

    class_names = [
        "No DR",
        "Mild",
        "Moderate",
        "Severe",
        "Proliferative DR"
    ]


    image_path = r"D:\Model\mode_eye\data\data_split_zip\0\ba0107fb1bfd.png"

    pred, conf = predict_one_image(
        image_path=image_path,
        model=model,
        device=device,
        transform=test_transform,
        class_names=class_names
    )

    print(f"Dự đoán: {pred}")
    print(f"Độ tin cậy: {conf:.4f}")
