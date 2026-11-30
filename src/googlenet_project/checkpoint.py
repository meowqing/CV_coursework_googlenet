import random
import numpy as np
import torch
from pathlib import Path


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}


def restore_rng(state):
    if state:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])


def save_checkpoint(path, model, optimizer, scheduler, epoch, batch_cursor, permutation,
                   best_val_accuracy, best_val_f1, classes, mean, std, experiment, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(), "epoch": epoch, "batch_cursor": batch_cursor,
        "permutation": permutation, "best_val_accuracy": best_val_accuracy,
        "best_val_f1": best_val_f1, "classes": classes, "mean": mean, "std": std,
        "experiment": experiment, "config": config, "rng_state": rng_state()
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer, scheduler, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    restore_rng(checkpoint.get("rng_state"))
    return checkpoint