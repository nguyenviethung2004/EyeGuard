import torch
import torch.nn as nn
import torchvision.models as models

class ResNet50FineTuning(nn.Module):
    def __init__(self, num_class=5):
        super(ResNet50FineTuning, self).__init__()
        pretrained_model = models.resnet50(pretrained=True)

        self.conv1 = pretrained_model.conv1
        self.bn1 = pretrained_model.bn1
        self.relu = pretrained_model.relu
        self.maxpool = pretrained_model.maxpool

        self.layer1 = pretrained_model.layer1
        self.layer2 = pretrained_model.layer2
        self.layer3 = pretrained_model.layer3
        self.layer4 = pretrained_model.layer4
        self.avgpool = pretrained_model.avgpool

        for layer in [self.layer1, self.layer2, self.layer3]:
            for param in layer.parameters():
                param.requires_grad = False

        for param in self.layer4.parameters():
            param.requires_grad = True
        
        self.fc = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(128, num_class),
        )

        for param in self.fc.parameters():
            param.requires_grad = True

        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.fc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)  
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
    

# model = ResNet50FineTuning(5)

# from torchsummary import summary
# # Hiển thị kiến trúc mô hình
# summary(model, (3, 224, 224), device="cuda" if torch.cuda.is_available() else "cpu")