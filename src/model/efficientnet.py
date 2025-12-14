import torch
import torch.nn as nn
import torchvision.models as models

class EfficientNetB0FineTuning(nn.Module):
    def __init__(self, num_classes=5, unfreeze_from=5):
        super(EfficientNetB0FineTuning, self).__init__()

        backbone = models.efficientnet_b0(weights="IMAGENET1K_V1")
        self.features = backbone.features

        for param in self.features.parameters():
            param.requires_grad = False
        
        for param in self.model.features[unfreeze_from:].parameters():
            param.requires_grad = True

        self.avgpool = backbone.avgpool

        self.classifier = nn.Sequential(
            nn.Linear(1280, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x