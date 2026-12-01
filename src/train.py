
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    use_amp = device.type == "cuda"

    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type,
                enabled=use_amp
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += batch_size

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    experiment_name,
    epochs=5,
    device=None,
    output_dir="results"
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    experiment_dir = Path(output_dir) / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    history_path = experiment_dir / "history.csv"
    best_model_path = experiment_dir / "best_model.pth"

    history = []
    best_val_accuracy = 0.0

    print(f"\nЭксперимент: {experiment_name}")
    print(f"Устройство: {device}")
    print(f"Количество эпох: {epochs}")

    for epoch in range(epochs):
        start_time = time.time()

        print(f"\nЭпоха {epoch + 1}/{epochs}")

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

        # Сохранение лучшей модели по Val Accuracy
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_accuracy,
                    "val_loss": val_loss
                },
                best_model_path
            )

            print("Сохранена новая лучшая модель.")

        # Запись истории обучения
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

    print("\nОбучение завершено.")
    print(f"Лучшая Val Accuracy: {best_val_accuracy:.4f}")
    print(f"Модель сохранена: {best_model_path}")
    print(f"История сохранена: {history_path}")

    return history
