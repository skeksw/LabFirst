
import torch

from src.dataset import create_dataloaders
from src.model import create_model
from src.train import train_model


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, val_loader, test_loader = create_dataloaders(
    batch_size=8
)

# Предобученная RegNet
model = create_model(pretrained=True)

# Оптимизатор RAdam
optimizer = torch.optim.RAdam(
    model.parameters(),
    lr=0.0001
)

train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer,
    experiment_name="experiment2_pretrained_radam",
    epochs=15,
    device=device
)
