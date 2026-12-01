
import numpy as np
import pandas as pd
from pathlib import Path

experiments = {
    "Adam + ImageNet":
        "results/test_results/experiment1_pretrained_adam_confusion_matrix.npy",

    "RAdam + ImageNet":
        "results/test_results/experiment2_pretrained_radam_confusion_matrix.npy",

    "Adam + обучение с нуля":
        "results/test_results/experiment3_scratch_adam_confusion_matrix.npy"
}

classes = [
    line.strip()
    for line in Path("data/splits/classes.txt")
    .read_text(encoding="utf-8").splitlines()
]

output_dir = Path("results/test_results/error_analysis")
output_dir.mkdir(parents=True, exist_ok=True)

for name, matrix_path in experiments.items():

    cm = np.load(matrix_path)

    # Точность распознавания каждой породы
    class_accuracy = []

    for i, class_name in enumerate(classes):
        total = cm[i].sum()
        correct = cm[i, i]

        accuracy = correct / total if total > 0 else 0

        class_accuracy.append({
            "class": class_name,
            "correct": int(correct),
            "total": int(total),
            "accuracy": accuracy
        })

    accuracy_df = pd.DataFrame(class_accuracy)
    accuracy_df = accuracy_df.sort_values("accuracy")

    # Наиболее частые ошибки между классами
    errors = []

    for true_idx in range(len(classes)):
        for pred_idx in range(len(classes)):

            if true_idx == pred_idx:
                continue

            count = int(cm[true_idx, pred_idx])

            if count > 0:
                errors.append({
                    "true_class": classes[true_idx],
                    "predicted_class": classes[pred_idx],
                    "errors": count
                })

    errors_df = pd.DataFrame(errors)

    if not errors_df.empty:
        errors_df = errors_df.sort_values(
            "errors", ascending=False
        )

    # Название файла
    filename = (
        name.lower()
        .replace(" + ", "_")
        .replace(" ", "_")
    )

    accuracy_df.to_csv(
        output_dir / f"{filename}_class_accuracy.csv",
        index=False,
        encoding="utf-8-sig"
    )

    errors_df.head(20).to_csv(
        output_dir / f"{filename}_top_errors.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\n{name}")
    print("\n10 пород с наименьшей точностью:")
    print(accuracy_df.head(10).to_string(index=False))

    print("\n10 наиболее частых ошибок:")
    print(errors_df.head(10).to_string(index=False))

print("\nАнализ ошибок завершён.")
