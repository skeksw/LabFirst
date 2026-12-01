
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# Файлы матриц ошибок
experiments = {
    "Adam + ImageNet": (
        "results/test_results/experiment1_pretrained_adam_confusion_matrix.npy",
        "adam_imagenet"
    ),
    "RAdam + ImageNet": (
        "results/test_results/experiment2_pretrained_radam_confusion_matrix.npy",
        "radam_imagenet"
    ),
    "Adam + обучение с нуля": (
        "results/test_results/experiment3_scratch_adam_confusion_matrix.npy",
        "adam_scratch"
    )
}

# Названия классов
classes_path = Path("data/splits/classes.txt")
classes = [
    line.strip()
    for line in classes_path.read_text(encoding="utf-8").splitlines()
]

# Папка для сохранения
output_dir = Path("results/test_results/confusion_matrices")
output_dir.mkdir(parents=True, exist_ok=True)


for name, (matrix_path, filename) in experiments.items():

    # Загружаем матрицу ошибок
    cm = np.load(matrix_path)

    # Нормализация по строкам (по истинным классам)
    row_sums = cm.sum(axis=1, keepdims=True)

    cm_normalized = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0
    )

    # Построение тепловой карты
    fig, ax = plt.subplots(figsize=(20, 18))

    image = ax.imshow(
        cm_normalized,
        interpolation="nearest",
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    # Цветовая шкала
    fig.colorbar(
        image,
        ax=ax,
        label="Доля предсказаний"
    )

    # Подписи осей
    ax.set_title(
        f"Матрица ошибок: {name}",
        fontsize=16,
        pad=15
    )

    ax.set_xlabel("Предсказанный класс", fontsize=12)
    ax.set_ylabel("Истинный класс", fontsize=12)

    # Подписи классов
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))

    ax.set_xticklabels(
        classes,
        rotation=90,
        fontsize=5
    )

    ax.set_yticklabels(
        classes,
        fontsize=5
    )

    plt.tight_layout()

    # Сохранение
    output_path = output_dir / f"{filename}.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print(f"{name}: сохранено {output_path}")


print("\nВсе матрицы ошибок построены.")
