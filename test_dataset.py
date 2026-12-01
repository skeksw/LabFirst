
import torch
from src.dataset import create_dataloaders

train_loader, val_loader, test_loader = create_dataloaders(
    batch_size=8
)

images, labels = next(iter(train_loader))

print("Размер изображений:", images.shape)
print("Размер меток:", labels.shape)
print("Количество обучающих пакетов:", len(train_loader))
print("Количество валидационных пакетов:", len(val_loader))
print("Количество тестовых пакетов:", len(test_loader))

print("Устройство:", "CUDA" if torch.cuda.is_available() else "CPU")
