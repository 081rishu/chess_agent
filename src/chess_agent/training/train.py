
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from chess_agent.training.chess_dataset import ChessDataset, chess_collate_fn
from chess_agent.training.model import ChessMoveModel


# -----------------------------
# Configuration (defaults; overridable via CLI, see parse_args)
# -----------------------------

BATCH_SIZE = 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 30
PATIENCE = 5
NUM_WORKERS = 0

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA_DIR = ROOT / "data" / "chess_data" / "splits"
CHECKPOINT_DIR = ROOT / "checkpoints"


# -----------------------------
# CLI
# -----------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train ChessMoveModel on move-imitation data."
    )

    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Debug only: cap number of train batches per epoch.",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None,
        help="Debug only: cap number of val batches per epoch.",
    )

    return parser.parse_args()


# -----------------------------
# Reproducibility
# -----------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------
# Metrics
# -----------------------------

def calculate_metrics(logits, targets):
    predictions = logits.argsort(dim=1, descending=True)

    top1 = (predictions[:, :1] == targets.unsqueeze(1)).any(dim=1)
    top3 = (predictions[:, :3] == targets.unsqueeze(1)).any(dim=1)
    top5 = (predictions[:, :5] == targets.unsqueeze(1)).any(dim=1)

    return (
        top1.sum().item(),
        top3.sum().item(),
        top5.sum().item(),
    )


# -----------------------------
# Training / Validation
# -----------------------------

def run_epoch(model, loader, criterion, optimizer=None, max_batches=None):
    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_examples = 0

    top1_correct = 0
    top3_correct = 0
    top5_correct = 0

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break

            boards = batch["boards"].to(DEVICE)
            from_squares = batch["from_squares"].to(DEVICE)
            to_squares = batch["to_squares"].to(DEVICE)
            promotions = batch["promotions"].to(DEVICE)
            mask = batch["candidate_mask"].to(DEVICE)
            targets = batch["targets"].to(DEVICE)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(
                boards,
                from_squares,
                to_squares,
                promotions,
                mask,
            )

            loss = criterion(logits, targets)

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

            batch_size = targets.size(0)

            total_loss += loss.item() * batch_size
            total_examples += batch_size

            t1, t3, t5 = calculate_metrics(logits, targets)

            top1_correct += t1
            top3_correct += t3
            top5_correct += t5

    return {
        "loss": total_loss / total_examples,
        "top1": top1_correct / total_examples,
        "top3": top3_correct / total_examples,
        "top5": top5_correct / total_examples,
    }


# -----------------------------
# Main
# -----------------------------

def main():
    args = parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = checkpoint_dir / "best_model.pt"
    log_path = checkpoint_dir / "training_log.csv"

    set_seed(args.seed)

    print("=" * 55)
    print("CHESS STYLE IMITATION TRAINING")
    print("=" * 55)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Datasets
    train_dataset = ChessDataset(
        args.data_dir / "train.jsonl"
    )

    val_dataset = ChessDataset(
        args.data_dir / "val.jsonl"
    )

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=chess_collate_fn,
        pin_memory=DEVICE.type == "cuda",
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=chess_collate_fn,
        pin_memory=DEVICE.type == "cuda",
    )

    # Model
    model = ChessMoveModel().to(DEVICE)

    parameters = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print(f"Trainable parameters: {parameters:,}")

    # Optimizer and loss
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    criterion = nn.CrossEntropyLoss()

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    log_fields = [
        "epoch",
        "train_loss",
        "train_top1",
        "train_top3",
        "train_top5",
        "val_loss",
        "val_top1",
        "val_top3",
        "val_top5",
        "lr",
    ]

    with open(log_path, "w", newline="", encoding="utf-8") as log_file:
        csv.writer(log_file).writerow(log_fields)

    # Training loop
    for epoch in range(1, args.max_epochs + 1):
        print(f"\nEpoch {epoch}/{args.max_epochs}")
        print("-" * 55)

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            max_batches=args.max_train_batches,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            max_batches=args.max_val_batches,
        )

        scheduler.step(val_metrics["loss"])

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Train | Loss: {train_metrics['loss']:.4f} | "
            f"Top-1: {train_metrics['top1']:.2%} | "
            f"Top-3: {train_metrics['top3']:.2%} | "
            f"Top-5: {train_metrics['top5']:.2%}"
        )

        print(
            f"Val   | Loss: {val_metrics['loss']:.4f} | "
            f"Top-1: {val_metrics['top1']:.2%} | "
            f"Top-3: {val_metrics['top3']:.2%} | "
            f"Top-5: {val_metrics['top5']:.2%}"
        )

        print(f"Learning rate: {current_lr:.6f}")

        with open(log_path, "a", newline="", encoding="utf-8") as log_file:
            csv.writer(log_file).writerow([
                epoch,
                train_metrics["loss"],
                train_metrics["top1"],
                train_metrics["top3"],
                train_metrics["top5"],
                val_metrics["loss"],
                val_metrics["top1"],
                val_metrics["top3"],
                val_metrics["top5"],
                current_lr,
            ])

        # Save best checkpoint
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "val_top1": val_metrics["top1"],
                    "config": {
                        "batch_size": args.batch_size,
                        "learning_rate": args.learning_rate,
                        "weight_decay": args.weight_decay,
                    },
                },
                best_model_path,
            )

            print("Best checkpoint saved!")

        else:
            epochs_without_improvement += 1

            print(
                f"No improvement: "
                f"{epochs_without_improvement}/{args.patience}"
            )

        if epochs_without_improvement >= args.patience:
            print("\nEarly stopping triggered.")
            break

    print("\n" + "=" * 55)
    print("TRAINING COMPLETE")
    print("=" * 55)

    print("Best validation loss:", round(best_val_loss, 4))
    print("Best checkpoint:", best_model_path)
    print("Training log:", log_path)


if __name__ == "__main__":
    main()
