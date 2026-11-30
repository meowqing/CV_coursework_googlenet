import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

IMAGE_SIZE = 224

ARCHIVE_PATH = PROJECT_ROOT / "data/raw/intel_image_classification.zip"
EXTRACTED_DIR = PROJECT_ROOT / "data/raw/extracted"
PROCESSED_DIR = PROJECT_ROOT / "data/processed/intel_224"


def extract_archive():

    if (EXTRACTED_DIR / "seg_train").exists() and (EXTRACTED_DIR / "seg_test").exists():
        return

    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ARCHIVE_PATH, "r") as archive:
        for member in archive.namelist():
            target = (EXTRACTED_DIR / member).resolve()

        archive.extractall(EXTRACTED_DIR)

    print("Archive extracted")


def find_split_dirs():

    train_dir = next(EXTRACTED_DIR.rglob("seg_train"), None)
    test_dir = next(EXTRACTED_DIR.rglob("seg_test"), None)

    if train_dir is None or test_dir is None:
        raise FileNotFoundError("Could not find seg_train and seg_test")

    return train_dir, test_dir


def calculate_mean_std(train_dir):

    sums = np.zeros(3)
    sums_squared = np.zeros(3)
    pixels_count = 0

    dataset = datasets.ImageFolder(train_dir)

    for path, _ in dataset.samples:
        image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0

        image = image.reshape(-1, 3)

        sums += image.sum(axis=0)
        sums_squared += (image ** 2).sum(axis=0)
        pixels_count += len(image)

    mean = sums / pixels_count
    std = np.sqrt(sums_squared / pixels_count - mean ** 2)

    return mean.tolist(), std.tolist()


def prepare_dataset(validation_fraction, seed):

    if PROCESSED_DIR.exists():
        info_path = PROCESSED_DIR / "dataset_info.json"

        if not info_path.exists():
            raise RuntimeError("Processed dataset exists but dataset_info.json is missing")

        with open(info_path, encoding="utf-8") as file:
            info = json.load(file)

        for split in ["train", "val", "test"]:
            split_dir = PROCESSED_DIR / split

            if not split_dir.exists():
                raise RuntimeError(f"Missing processed folder: {split_dir}")

            for class_name in CLASS_NAMES:
                class_dir = split_dir / class_name

                if not class_dir.exists() or not any(class_dir.iterdir()):
                    raise RuntimeError(
                        f"Processed dataset is incomplete: {class_dir}"
                    )
                
        return info

    extract_archive()
    source_train_dir, source_test_dir = find_split_dirs()
    print("Path passed to ImageFolder:", source_train_dir)

    source_train = datasets.ImageFolder(source_train_dir)
    source_test = datasets.ImageFolder(source_test_dir)

    if source_train.classes != CLASS_NAMES:
        raise RuntimeError(
            f"Unexpected classes: {source_train.classes}"
        )

    if source_train.class_to_idx != source_test.class_to_idx:
        raise RuntimeError("Train/test classes do not match")

    train_indices, val_indices = train_test_split(
        np.arange(len(source_train)),
        test_size=validation_fraction,
        random_state=seed,
        stratify=source_train.targets
    )

    splits = {
        "train": train_indices,
        "val": val_indices,
        "test": np.arange(len(source_test))
    }

    # создаём папки и сохраняем изображения 224x224
    for split_name, indices in splits.items():
        source_dataset = source_train if split_name != "test" else source_test

        split_dir = PROCESSED_DIR / split_name

        for class_name in CLASS_NAMES:
            (split_dir / class_name).mkdir(
                parents=True, exist_ok=True
            )

        for index in indices:
            source_path, label = source_dataset.samples[index]

            image = Image.open(source_path).convert("RGB")
            image = image.resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                Image.Resampling.BILINEAR
            )

            class_name = CLASS_NAMES[label]
            output_path = split_dir / class_name / f"{index}.jpg"

            image.save(output_path, quality=95)

    # Mean/std считаем только по train
    mean, std = calculate_mean_std(PROCESSED_DIR / "train")

    info = {
        "classes": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "mean": mean,
        "std": std,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "counts": {
            split: {
                class_name: len(list(
                    (PROCESSED_DIR / split / class_name).glob("*.jpg")
                ))
                for class_name in CLASS_NAMES
            }
            for split in splits
        }
    }

    with open(PROCESSED_DIR / "dataset_info.json", "w", encoding="utf-8") as file:
        json.dump(info, file, indent=4, ensure_ascii=False)

    return info


def make_transforms(experiment, mean, std):

    if experiment == "baseline":
        train_transform = transforms.Compose([
            transforms.ToTensor()
        ])

        eval_transform = transforms.Compose([
            transforms.ToTensor()
        ])

    else:
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

        eval_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

    return train_transform, eval_transform


def create_dataloaders(experiment, info, batch_size):

    mean = info["mean"]
    std = info["std"]

    train_transform, eval_transform = make_transforms(
        experiment, mean, std
    )

    train_dataset = datasets.ImageFolder(
        PROCESSED_DIR / "train",
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        PROCESSED_DIR / "val",
        transform=eval_transform
    )

    test_dataset = datasets.ImageFolder(
        PROCESSED_DIR / "test",
        transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_dataset, train_loader, val_loader, test_loader