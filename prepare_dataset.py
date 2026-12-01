
import csv
import random
from pathlib import Path
from PIL import Image, UnidentifiedImageError

# Настройки
DATASET_DIR = Path("data/Images")
OUTPUT_DIR = Path("data/splits")

SEED = 42
random.seed(SEED)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def check_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (OSError, UnidentifiedImageError, ValueError):
        return False


def main():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Не найдена папка датасета: {DATASET_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    classes = sorted(
        p.name for p in DATASET_DIR.iterdir() if p.is_dir()
    )

    print(f"Найдено классов: {len(classes)}")

    if len(classes) != 120:
        raise ValueError("Ожидалось 120 классов!")

    train_rows = []
    val_rows = []
    test_rows = []

    total_images = 0
    bad_images = []

    for label, class_name in enumerate(classes):
        class_dir = DATASET_DIR / class_name

        images = sorted(
            p for p in class_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )

        valid_images = []

        for image_path in images:
            if check_image(image_path):
                valid_images.append(image_path)
            else:
                bad_images.append(str(image_path))

        random.shuffle(valid_images)

        n = len(valid_images)

        if n < 3:
            raise ValueError(
                f"Недостаточно изображений в классе {class_name}"
            )

        n_train = int(n * 0.70)
        n_val = int(n * 0.15)

        train_images = valid_images[:n_train]
        val_images = valid_images[n_train:n_train + n_val]
        test_images = valid_images[n_train + n_val:]

        for path in train_images:
            train_rows.append([str(path), label, class_name])

        for path in val_images:
            val_rows.append([str(path), label, class_name])

        for path in test_images:
            test_rows.append([str(path), label, class_name])

        total_images += n

        print(
            f"{class_name}: "
            f"train={len(train_images)}, "
            f"val={len(val_images)}, "
            f"test={len(test_images)}"
        )

    def save_csv(filename, rows):
        with open(
            OUTPUT_DIR / filename,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["path", "label", "class_name"])
            writer.writerows(rows)

    save_csv("train.csv", train_rows)
    save_csv("val.csv", val_rows)
    save_csv("test.csv", test_rows)

    with open(OUTPUT_DIR / "classes.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(classes))

    print("\n===== РЕЗУЛЬТАТ =====")
    print(f"Всего изображений: {total_images}")
    print(f"Обучающая выборка: {len(train_rows)}")
    print(f"Валидационная выборка: {len(val_rows)}")
    print(f"Тестовая выборка: {len(test_rows)}")
    print(f"Повреждённых изображений: {len(bad_images)}")

    if bad_images:
        with open(
            OUTPUT_DIR / "bad_images.txt",
            "w",
            encoding="utf-8"
        ) as file:
            file.write("\n".join(bad_images))

    print("\nРазделение завершено!")


if __name__ == "__main__":
    main()
