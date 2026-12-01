
import csv
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.dataset import create_dataloaders
from src.model import create_model


# --------------------------------------------------
# Настройки
# --------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EXPERIMENTS = {
    "experiment1_pretrained_adam": "Adam + ImageNet",
    "experiment2_pretrained_radam": "RAdam + ImageNet",
    "experiment3_scratch_adam": "Adam + обучение с нуля"
}

RESULTS_DIR = Path("results")
TEST_RESULTS_DIR = RESULTS_DIR / "test_results"
TEST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Загрузка тестовой выборки
# --------------------------------------------------

_, _, test_loader = create_dataloaders(batch_size=8)


# --------------------------------------------------
# Функция тестирования одной модели
# --------------------------------------------------

def evaluate_model(model, test_loader, device):
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)

    accuracy = accuracy_score(all_labels, all_predictions)

    precision_macro = precision_score(
        all_labels, all_predictions,
        average="macro",
        zero_division=0
    )

    precision_weighted = precision_score(
        all_labels, all_predictions,
        average="weighted",
        zero_division=0
    )

    recall_macro = recall_score(
        all_labels, all_predictions,
        average="macro",
        zero_division=0
    )

    recall_weighted = recall_score(
        all_labels, all_predictions,
        average="weighted",
        zero_division=0
    )

    f1_macro = f1_score(
        all_labels, all_predictions,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        all_labels, all_predictions,
        average="weighted",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "precision_weighted": precision_weighted,
        "recall_macro": recall_macro,
        "recall_weighted": recall_weighted,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "labels": all_labels,
        "predictions": all_predictions
    }


# --------------------------------------------------
# Получение названий классов
# --------------------------------------------------

with open("data/splits/classes.txt", "r", encoding="utf-8") as file:
    class_names = [line.strip() for line in file if line.strip()]


# --------------------------------------------------
# Тестирование всех экспериментов
# --------------------------------------------------

summary = []

for experiment_name, display_name in EXPERIMENTS.items():

    print("\n" + "=" * 60)
    print(f"Эксперимент: {display_name}")
    print("=" * 60)

    model = create_model(pretrained=False)
    model = model.to(device)

    model_path = RESULTS_DIR / experiment_name / "best_model.pth"

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    # Поддерживаем разные форматы сохранения весов
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    metrics = evaluate_model(model, test_loader, device)

    print(f"Accuracy:           {metrics['accuracy']:.4f}")
    print(f"Precision Macro:    {metrics['precision_macro']:.4f}")
    print(f"Precision Weighted: {metrics['precision_weighted']:.4f}")
    print(f"Recall Macro:       {metrics['recall_macro']:.4f}")
    print(f"Recall Weighted:    {metrics['recall_weighted']:.4f}")
    print(f"F1 Macro:          {metrics['f1_macro']:.4f}")
    print(f"F1 Weighted:       {metrics['f1_weighted']:.4f}")

    # Полный отчёт по классам
    report = classification_report(
        metrics["labels"],
        metrics["predictions"],
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )

    report_path = TEST_RESULTS_DIR / f"{experiment_name}_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    # Матрица ошибок
    cm = confusion_matrix(
        metrics["labels"],
        metrics["predictions"],
        labels=list(range(len(class_names)))
    )

    np.save(
        TEST_RESULTS_DIR / f"{experiment_name}_confusion_matrix.npy",
        cm
    )

    # Сохранение предсказаний
    predictions_path = TEST_RESULTS_DIR / f"{experiment_name}_predictions.csv"

    with open(predictions_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true_label", "predicted_label"])

        for true_label, predicted_label in zip(
            metrics["labels"],
            metrics["predictions"]
        ):
            writer.writerow([true_label, predicted_label])

    summary.append({
        "experiment": display_name,
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["precision_macro"],
        "precision_weighted": metrics["precision_weighted"],
        "recall_macro": metrics["recall_macro"],
        "recall_weighted": metrics["recall_weighted"],
        "f1_macro": metrics["f1_macro"],
        "f1_weighted": metrics["f1_weighted"]
    })

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------
# Сводная таблица
# --------------------------------------------------

summary_path = TEST_RESULTS_DIR / "summary.csv"

with open(summary_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

print("\n" + "=" * 60)
print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
print("=" * 60)

for row in summary:
    print(f"\n{row['experiment']}")
    print(f"Accuracy:         {row['accuracy']:.4f}")
    print(f"Precision Macro:  {row['precision_macro']:.4f}")
    print(f"Recall Macro:     {row['recall_macro']:.4f}")
    print(f"F1 Macro:        {row['f1_macro']:.4f}")

print(f"\nРезультаты сохранены в: {TEST_RESULTS_DIR}")
