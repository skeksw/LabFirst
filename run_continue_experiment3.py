
import csv
from pathlib import Path

import torch

from src.dataset import create_dataloaders
from src.model import create_model
from src.train import run_epoch
import torch.nn as nn


# Настройки
ADDITIONAL_EPOCHS = 25
BATCH_SIZE = 8
LEARNING_RATE = 0.0001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Пути
original_dir = Path("results/experiment3_scratch_adam")
output_dir = Path("results/experiment3_scratch_adam_extended")

output_dir.mkdir(parents=True, exist_ok=True)

checkpoint_path = original_dir / "best_model.pth"
original_history_path = original_dir / "history.csv"

best_model_path = output_dir / "best_model.pth"
latest_model_path = output_dir / "latest_model.pth"
history_path = output_dir / "history.csv"


# Загружаем данные
train_loader, val_loader, test_loader = create_dataloaders(
    batch_size=BATCH_SIZE
)

# Создаём модель без предобучения
model = create_model(pretrained=False).to(device)

# Создаём оптимизатор
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Загружаем сохранённую модель
checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

start_epoch = checkpoint["epoch"]
best_val_accuracy = checkpoint["val_accuracy"]

print("Загружена модель из первоначального эксперимента.")
print(f"Эпоха сохранения: {start_epoch}")
print(f"Лучшая Val Accuracy: {best_val_accuracy:.4f}")
print(f"Устройство: {device}")


# Загружаем историю первых 15 эпох
with open(original_history_path, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    history = list(reader)

print(f"Загружено записей истории: {len(history)}")


# Сохраняем исходную лучшую модель в новую папку
torch.save(checkpoint, best_model_path)
torch.save(checkpoint, latest_model_path)

criterion = nn.CrossEntropyLoss()

# Продолжение обучения
for epoch in range(start_epoch, start_epoch + ADDITIONAL_EPOCHS):

    print(f"\nЭпоха {epoch + 1}")

    import time
    start_time = time.time()

    train_loss, train_accuracy = run_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device,
        train=True
    )

    val_loss, val_accuracy = run_epoch(
        model,
        val_loader,
        criterion,
        optimizer,
        device,
        train=False
    )

    epoch_time = time.time() - start_time

    row = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "time_sec": epoch_time
    }

    history.append(row)

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val Accuracy: {val_accuracy:.4f}")
    print(f"Время эпохи: {epoch_time:.1f} сек.")

    # Сохраняем последнюю модель
    latest_checkpoint = {
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_accuracy": val_accuracy,
        "val_loss": val_loss
    }

    torch.save(latest_checkpoint, latest_model_path)

    # Сохраняем лучшую модель
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        torch.save(latest_checkpoint, best_model_path)
        print("Сохранена новая лучшая модель.")

    # Записываем общую историю
    with open(history_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy",
                "time_sec"
            ]
        )

        writer.writeheader()
        writer.writerows(history)


print("\nПродолжение обучения завершено.")
print(f"Лучшая Val Accuracy: {best_val_accuracy:.4f}")
print(f"Результаты сохранены в: {output_dir}")
