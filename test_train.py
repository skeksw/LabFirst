
import torch

from src.dataset import create_dataloaders
from src.model import create_model
from src.train import train_model


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Загружаем датасет
train_loader, val_loader, test_loader = create_dataloaders(
    batch_size=8
)

# Создаём предобученную RegNet
model = create_model(pretrained=True)

# Оптимизатор Adam
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Тест: одна эпоха
history = train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer,
    experiment_name="test_adam",
    epochs=1,
    device=device
)
