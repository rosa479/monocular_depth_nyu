import torch.nn as nn
import torchvision.models as tvm


class ResNetEncoder(nn.Module):
    def __init__(self, num_layers=18, pretrained=True):
        super().__init__()
        assert num_layers in (18, 34, 50)
        resnets = {18: tvm.resnet18, 34: tvm.resnet34, 50: tvm.resnet50}
        weights = {
            18: tvm.ResNet18_Weights.IMAGENET1K_V1,
            34: tvm.ResNet34_Weights.IMAGENET1K_V1,
            50: tvm.ResNet50_Weights.IMAGENET1K_V1,
        }
        encoder = resnets[num_layers](weights=weights[num_layers] if pretrained else None)

        self.layer0 = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4

        self.num_ch_enc = [64, 64, 128, 256, 512] if num_layers < 50 else [64, 256, 512, 1024, 2048]

    def forward(self, x):
        feats = []
        x = self.layer0(x)
        feats.append(x)         # 1/2
        x = self.pool(x)
        x = self.layer1(x)
        feats.append(x)         # 1/4
        x = self.layer2(x)
        feats.append(x)         # 1/8
        x = self.layer3(x)
        feats.append(x)         # 1/16
        x = self.layer4(x)
        feats.append(x)         # 1/32
        return feats
