
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Загружаем результаты тестирования
df = pd.read_csv("results/test_results/summary.csv")

metrics = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro"
]

labels = [
    "Accuracy",
    "Precision (Macro)",
    "Recall (Macro)",
    "F1 (Macro)"
]

experiments = df["experiment"].tolist()

# Создаём график
fig, ax = plt.subplots(figsize=(12, 6))

x = range(len(metrics))
width = 0.25

for i, experiment in enumerate(experiments):
    values = df.loc[i, metrics].values * 100

    positions = [
        pos + (i - 1) * width
        for pos in x
    ]

    bars = ax.bar(
        positions,
        values,
        width,
        label=experiment
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=8
    )

ax.set_ylabel("Значение метрики, %")
ax.set_title("Сравнение моделей на тестовой выборке")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 110)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

# Сохраняем график
output_path = Path("results/test_results/metrics_comparison.png")
plt.savefig(output_path, dpi=300)
plt.show()

print(f"График сохранён: {output_path}")
