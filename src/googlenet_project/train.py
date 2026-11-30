import argparse
import json
import os
import random
from pathlib import Path
import mlflow

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchinfo import summary

from .model import GoogLeNet
from .data import prepare_dataset, create_dataloaders
from .metrics import calculate_metrics
from .checkpoint import save_checkpoint, load_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def read_config():
    with open(PROJECT_ROOT / "config.json", encoding="utf-8") as file:
        return json.load(file)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_mlflow():
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )
    mlflow.set_experiment("GoogLeNet_Intel_Local_v2")
    return mlflow


def make_loader(dataset, indices, batch_size):
    return DataLoader(
        Subset(dataset, list(indices)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )


def evaluate(model, loader, device, classes):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0
    true_labels = []
    predictions = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * len(labels)

            true_labels.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    metrics = calculate_metrics(true_labels, predictions, classes)
    metrics["loss"] = total_loss / len(true_labels)

    return metrics, true_labels, predictions


def save_architecture(model, mlflow, image_size, device):
    mlflow.log_text(str(model), "architecture/model_architecture.txt")

    was_training = model.training

    try:
        model.eval()
        model_summary = summary(model, input_size=(1, 3, image_size, image_size), device=device, verbose=0)
        mlflow.log_text(str(model_summary), "architecture/model_summary.txt")

    finally:
        model.train(was_training)


def save_test_results(metrics, classes, true_labels, checkpoint_dir, mlflow):
    cm = np.asarray(metrics["confusion_matrix"])

    expected_support = np.bincount(true_labels, minlength=len(classes))

    if not np.array_equal(cm.sum(axis=1), expected_support):
        raise RuntimeError("Confusion matrix rows do not match true class counts")

    print("Classification report:")
    print(metrics["classification_report"])

    print("Confusion matrix:")
    print(np.array2string(cm, max_line_width=200))

    report_path = checkpoint_dir / "test_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(metrics["classification_report"])
        file.write("Confusion matrix:")
        file.write(np.array2string(cm, max_line_width=200))


    fig, ax = plt.subplots(figsize=(8, 7))

    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))

    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Test confusion matrix")

    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.tight_layout()

    cm_path = checkpoint_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    mlflow.log_metrics({
        "test_loss": metrics["loss"],
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"]
    })

    mlflow.log_artifact(str(report_path), artifact_path="test")
    mlflow.log_artifact(str(cm_path), artifact_path="test")


def get_model(experiment, model_config):
    model_cfg = model_config["experiments"][experiment]

    return GoogLeNet(
        num_classes=model_config["num_classes"],
        use_aux=model_config["use_aux"],
        normalization=model_cfg["normalization"],
        width_multiplier=model_cfg["width_multiplier"],
        extra_inception_blocks=model_cfg.get("extra_inception_blocks", 0),
        extra_inception_positions=model_cfg.get("extra_inception_positions")
    )





def train(args):
    config = read_config()
    cfg = config["training"]

    experiment = args.experiment
    seed = cfg["seed"]

    set_seed(seed)

    device = torch.device("cpu")
    torch.set_num_threads(cfg.get("cpu_threads", max(1, os.cpu_count() or 1)))

    info = prepare_dataset(validation_fraction=cfg["validation_fraction"], seed=seed)

    classes = info["classes"]
    mean = info["mean"]
    std = info["std"]

    train_dataset, train_loader, val_loader, test_loader = (
        create_dataloaders(experiment, info, cfg["batch_size"])
    )

    checkpoint_dir = PROJECT_ROOT / "checkpoints" / experiment
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    last_path = checkpoint_dir / "last_checkpoint.pt"
    best_path = checkpoint_dir / "best_model.pt"

    mlflow = get_mlflow()
    mlflow.start_run(run_name=experiment)

    model_cfg = config["model"]["experiments"][experiment]

    mlflow.log_params({
        "experiment": experiment,
        "architecture": "manual GoogLeNet / Inception v1",
        "dataset": "Intel Image Classification",
        "classes": len(classes),
        "image_size": info["image_size"],
        "batch_size": cfg["batch_size"],
        "epochs": cfg["epochs"],
        "optimizer": "SGD",
        "learning_rate": cfg["learning_rate"],
        "momentum": cfg["momentum"],
        "weight_decay": cfg["weight_decay"],
        "seed": seed,
        "train_split": len(train_dataset),
        "val_split": len(val_loader.dataset),
        "mean_rgb": str(mean),
        "std_rgb": str(std),
        "resume": args.resume,
        "augmentation": (
            "none" if experiment == "baseline"
            else "horizontal_flip,rotation10,colorjitter0.1"
        ),
        "normalization": model_cfg["normalization"],
        "width_multiplier": model_cfg["width_multiplier"],
        "extra_inception_blocks": model_cfg.get("extra_inception_blocks", 0),
        "extra_inception_positions": str(model_cfg.get("extra_inception_positions", []))
    })

    try:
        model = get_model(experiment, config["model"]).to(device)

        save_architecture(model, mlflow, info["image_size"], device)

        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=cfg["learning_rate"],
            momentum=cfg["momentum"],
            weight_decay=cfg["weight_decay"]
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=cfg["scheduler_factor"],
            patience=cfg["scheduler_patience"]
        )

        # Параметры для продолжения обучения
        start_epoch = 0
        start_cursor = 0
        permutation = None

        best_val_accuracy = 0.0
        best_val_f1 = 0.0

        if args.resume:
            if not last_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {last_path}")

            checkpoint = load_checkpoint(last_path, model, optimizer, scheduler, device)

            start_epoch = checkpoint["epoch"]
            start_cursor = checkpoint["batch_cursor"]
            permutation = checkpoint["permutation"]

            best_val_accuracy = checkpoint["best_val_accuracy"]
            best_val_f1 = checkpoint["best_val_f1"]

            if checkpoint["classes"] != classes:
                raise RuntimeError("Checkpoint class order does not match dataset")

            if checkpoint["experiment"] != experiment:
                raise RuntimeError("Checkpoint belongs to another experiment")

            print(
                f"Resuming at epoch {start_epoch + 1}, "
                f"sample position {start_cursor}"
            )

        else:
            print("Starting a fresh run.")

        batch_size = cfg["batch_size"]
        epochs = cfg["epochs"]
        checkpoint_every = cfg["checkpoint_every_batches"]
        print_every = cfg["print_every_batches"]

        # ОБУЧЕНИЕ
        for epoch in range(start_epoch, epochs):
            model.train()

            if permutation is None or epoch != start_epoch:
                permutation = np.random.permutation(len(train_dataset)).tolist()

                start_cursor = 0

            train_loader = make_loader(train_dataset, permutation[start_cursor:], batch_size)

            epoch_loss = 0.0
            correct = 0
            seen = 0

            print(f"\nEpoch {epoch + 1}/{epochs}")

            for batch_number, (images, labels) in enumerate(train_loader, start=1):
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad(set_to_none=True)

                outputs = model(images)

                if isinstance(outputs, tuple):
                    main_logits, aux1_logits, aux2_logits = outputs

                    loss = (
                        criterion(main_logits, labels)
                        + 0.3 * criterion(aux1_logits, labels)
                        + 0.3 * criterion(aux2_logits, labels)
                    )
                else:
                    main_logits = outputs
                    loss = criterion(main_logits, labels)

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * len(labels)
                correct += (main_logits.argmax(dim=1) == labels).sum().item()

                seen += len(labels)

                next_cursor = start_cursor + seen

                # Периодическое сохранение
                if (
                    next_cursor % (checkpoint_every * batch_size) == 0
                    or next_cursor == len(permutation)
                ):
                    save_checkpoint(
                        last_path,
                        model, optimizer, scheduler,
                        epoch, next_cursor, permutation,
                        best_val_accuracy, best_val_f1,
                        classes, mean, std,
                        experiment, config
                    )

                if batch_number % print_every == 0:
                    print(
                        f"  Batch {batch_number}: "
                        f"loss={loss.item():.4f}"
                    )

            train_loss = epoch_loss / seen
            train_accuracy = correct / seen

            val_metrics, _, _ = evaluate(
                model, val_loader, device, classes
            )

            scheduler.step(val_metrics["loss"])
            current_lr = optimizer.param_groups[0]["lr"]

            print(
                f"Epoch {epoch + 1}: "
                f"train loss={train_loss:.4f}, "
                f"train acc={train_accuracy:.4f}; "
                f"val loss={val_metrics['loss']:.4f}, "
                f"val acc={val_metrics['accuracy']:.4f}, "
                f"val macro-F1={val_metrics['macro_f1']:.4f}; "
                f"lr={current_lr:g}"
            )

            # Сохранение лучшей модели
            if val_metrics["accuracy"] > best_val_accuracy:
                best_val_accuracy = val_metrics["accuracy"]
                best_val_f1 = val_metrics["macro_f1"]

                save_checkpoint(
                    best_path,
                    model, optimizer, scheduler,
                    epoch + 1, 0, None,
                    best_val_accuracy, best_val_f1,
                    classes, mean, std,
                    experiment, config
                )

                print("Best model updated")

                mlflow.log_artifact(str(best_path), artifact_path="best_checkpoint")

            # Сохранение конца эпохи
            save_checkpoint(
                last_path,
                model, optimizer, scheduler,
                epoch + 1, 0, None,
                best_val_accuracy, best_val_f1,
                classes, mean, std,
                experiment, config
            )

            mlflow.log_metrics({
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "learning_rate": current_lr
                }, step=epoch + 1)

            permutation = None
            start_cursor = 0

        print("\nTraining completed.")

        # Оценка лучшей модели на test
        if not best_path.exists():
            raise FileNotFoundError("Best model checkpoint was not created")

        best = torch.load(best_path, map_location=device, weights_only=False)

        model.load_state_dict(best["model_state"])

        test_metrics, test_true, _ = evaluate(model, test_loader, device, classes)

        print(
            f"\nTEST: loss={test_metrics['loss']:.4f}, "
            f"accuracy={test_metrics['accuracy']:.4f}, "
            f"macro-F1={test_metrics['macro_f1']:.4f}"
        )

        save_test_results(test_metrics, classes, test_true, checkpoint_dir, mlflow)

    except KeyboardInterrupt:
        print("Training interrupted. Use --resume to continue.")

    finally:
        mlflow.end_run()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        choices=[
            "baseline",
            "preprocessing_augmentation",
            "batchnorm",
            "reduced",
            "reduced_2",
            "reduced_extra_block",
            "reduced_extra_block_2"
        ],
        default="baseline"
    )

    parser.add_argument("--resume", action="store_true")

    train(parser.parse_args())


if __name__ == "__main__":
    main()