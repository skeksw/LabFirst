
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import random


# Фиксируем случайный выбор изображений
random.seed(42)

# Загружаем тестовую выборку
test_df = pd.read_csv("data/splits/test.csv")

# Названия классов
classes = [
    line.strip()
    for line in Path("data/splits/classes.txt")
    .read_text(encoding="utf-8").splitlines()
]

# Результаты экспериментов
experiments = {
    "Adam + ImageNet":
        "results/test_results/experiment1_pretrained_adam_predictions.csv",

    "RAdam + ImageNet":
        "results/test_results/experiment2_pretrained_radam_predictions.csv",

    "Adam + обучение с нуля":
        "results/test_results/experiment3_scratch_adam_predictions.csv"
}

output_dir = Path("results/test_results/prediction_examples")
output_dir.mkdir(parents=True, exist_ok=True)


def get_class_name(index):
    return classes[int(index)]


def show_examples(df, predictions, experiment_name, filename):
    # Проверяем соответствие количества строк
    if len(df) != len(predictions):
        raise ValueError("Количество предсказаний не совпадает с test.csv")

    correct_indices = predictions.index[
        predictions["true_label"] == predictions["predicted_label"]
    ].tolist()

    incorrect_indices = predictions.index[
        predictions["true_label"] != predictions["predicted_label"]
    ].tolist()

    # Выбираем до 5 примеров каждого типа
    correct_samples = random.sample(
        correct_indices,
        min(5, len(correct_indices))
    )

    incorrect_samples = random.sample(
        incorrect_indices,
        min(5, len(incorrect_indices))
    )

    selected = correct_samples + incorrect_samples

    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    fig.suptitle(
        f"Примеры классификации: {experiment_name}",
        fontsize=15
    )

    for i, index in enumerate(selected):
        row = df.iloc[index]
        prediction = predictions.iloc[index]

        image_path = Path(row["path"])

        # На случай Windows-путей
        if not image_path.exists():
            image_path = Path(str(row["path"]).replace("\\", "/"))

        image = Image.open(image_path).convert("RGB")

        ax = axes.flat[i]
        ax.imshow(image)
        ax.axis("off")

        true_name = get_class_name(prediction["true_label"])
        predicted_name = get_class_name(prediction["predicted_label"])

        status = "Правильно" if i < len(correct_samples) else "Ошибка"

        ax.set_title(
            f"{status}\nИстинный: {true_name.split('-', 1)[-1]}\n"
            f"Предсказан: {predicted_name.split('-', 1)[-1]}",
            fontsize=8
        )

    # Скрываем пустые ячейки
    for i in range(len(selected), 10):
        axes.flat[i].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    output_path = output_dir / filename

    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print(f"Сохранено: {output_path}")


for experiment_name, predictions_path in experiments.items():

    predictions = pd.read_csv(predictions_path)

    # Проверяем, совпадают ли истинные метки
    if not (test_df["label"].to_numpy() ==
            predictions["true_label"].to_numpy()).all():
        raise ValueError(
            f"Порядок тестовых изображений не совпадает: {experiment_name}"
        )

    filename = (
        experiment_name.lower()
        .replace(" + ", "_")
        .replace(" ", "_")
        .replace("ё", "е")
        + ".png"
    )

    show_examples(
        test_df,
        predictions,
        experiment_name,
        filename
    )


print("\nПримеры классификации сохранены.")
