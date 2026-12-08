
import torch
from src.model import create_model

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Создаём модель с предобученными весами
model = create_model(pretrained=True)
model = model.to(device)

# Проверяем работу модели
images = torch.randn(8, 3, 224, 224).to(device)

with torch.no_grad():
    outputs = model(images)

print("Устройство:", device)
print("Размер выходного тензора:", outputs.shape)

print(
    "Количество параметров:",
    sum(p.numel() for p in model.parameters())
)
