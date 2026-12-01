
import torch.nn as nn
from torchvision.models import regnet_y_400mf, RegNet_Y_400MF_Weights


NUM_CLASSES = 120


def create_model(pretrained=True):
    if pretrained:
        weights = RegNet_Y_400MF_Weights.DEFAULT
    else:
        weights = None

    model = regnet_y_400mf(weights=weights)

    # Заменяем последний классификационный слой
    # на слой для 120 пород собак
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    return model
