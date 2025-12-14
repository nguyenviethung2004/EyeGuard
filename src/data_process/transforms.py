import torchvision.transforms as T
from torchvision.transforms import InterpolationMode

def get_transforms():

    train_transform = T.Compose([
        T.ToPILImage(),

        T.RandomResizedCrop(
            size=224,
            scale=(0.85, 1.0),
            ratio=(0.9, 1.1),
            interpolation=InterpolationMode.BICUBIC
        ),

        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(10, interpolation=InterpolationMode.BICUBIC),

        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    eval_transform = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    return train_transform, eval_transform

