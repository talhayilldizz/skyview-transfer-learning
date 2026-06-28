import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights
import config
import torch

def get_model():
    model = models.resnet18(
        weights = ResNet18_Weights.DEFAULT
    )

    for param in model.parameters():
        param.requires_grad = False
    
    num_ftrs = model.fc.in_features

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(p=0.2, inplace=True),
        torch.nn.Linear(
            in_features=num_ftrs,
            out_features=config.NUM_CLASSES,
            bias=True
        )
    )

    return model.to(config.DEVICE)