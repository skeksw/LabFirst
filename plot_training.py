
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# Папки экспериментов
experiments = {
    "Adam + ImageNet": "results/experiment1_pretrained_adam/history.csv",
    "RAdam + ImageNet": "results/experiment2_pretrained_radam/history.csv",
    "Adam + обучение с нуля": "results/experiment3_scratch_adam/history.csv"
}

output_dir = Path("results/training_plots")
output_dir.mkdir(parents=True, exist_ok=True)


# Загружаем истории обучения
histories = {}

for name, path in experiments.items():
    df = pd.read_csv(path)
    histories[name] = df

    print(f"\n{name}")
    print("Столбцы:", list(df.columns))
    print("Количество эпох:", len(df))


# --------------------------------------------------
# График Loss
# --------------------------------------------------

plt.figure(figsize=(12, 7))

for name, df in histories.items():
    epochs = df["epoch"]

    plt.plot(
        epochs,
        df["train_loss"],
        marker="o",
        markersize=3,
        label=f"{name} — Train"
    )

    plt.plot(
        epochs,
        df["val_loss"],
        marker="s",
        markersize=3,
        linestyle="--",
        label=f"{name} — Val"
    )

plt.title("Изменение функции потерь при обучении моделей")
plt.xlabel("Эпоха")
plt.ylabel("Loss")
plt.xticks(range(1, 16))
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=8)
plt.tight_layout()

plt.savefig(output_dir / "loss_comparison.png", dpi=300)
plt.show()


# --------------------------------------------------
# График Accuracy
# --------------------------------------------------

plt.figure(figsize=(12, 7))

for name, df in histories.items():
    epochs = df["epoch"]

    plt.plot(
        epochs,
        df["train_accuracy"] * 100,
        marker="o",
        markersize=3,
        label=f"{name} — Train"
    )

    plt.plot(
        epochs,
        df["val_accuracy"] * 100,
        marker="s",
        markersize=3,
        linestyle="--",
        label=f"{name} — Val"
    )

plt.title("Изменение точности при обучении моделей")
plt.xlabel("Эпоха")
plt.ylabel("Accuracy, %")
plt.xticks(range(1, 16))
plt.ylim(0, 100)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=8)
plt.tight_layout()

plt.savefig(output_dir / "accuracy_comparison.png", dpi=300)
plt.show()


print("\nГрафики сохранены в:", output_dir)
