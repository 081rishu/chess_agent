
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from chess_agent.training.chess_dataset import ChessDataset, chess_collate_fn
from chess_agent.training.model import ChessMoveModel


ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    test_dataset = ChessDataset(
        ROOT / "data/chess_data/splits/test.jsonl"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        collate_fn=chess_collate_fn,
        pin_memory=DEVICE.type == "cuda",
    )

    checkpoint_path = ROOT / "checkpoints/best_model.pt"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
    )

    model = ChessMoveModel().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_loss = 0.0
    total = 0
    correct = {1: 0, 3: 0, 5: 0}

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in test_loader:
            boards = batch["boards"].to(DEVICE)
            from_squares = batch["from_squares"].to(DEVICE)
            to_squares = batch["to_squares"].to(DEVICE)
            promotions = batch["promotions"].to(DEVICE)
            mask = batch["candidate_mask"].to(DEVICE)
            targets = batch["targets"].to(DEVICE)

            logits = model(
                boards,
                from_squares,
                to_squares,
                promotions,
                mask,
            )

            loss = criterion(logits, targets)

            predictions = logits.argsort(
                dim=1, descending=True
            )

            for k in correct:
                top_k = predictions[:, :k]
                correct[k] += (
                    top_k == targets.unsqueeze(1)
                ).any(dim=1).sum().item()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total += batch_size

    print("\nTEST RESULTS")
    print("=" * 40)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print(f"Test loss: {total_loss / total:.4f}")

    for k in correct:
        print(f"Top-{k} accuracy: {correct[k] / total:.2%}")

    print("Test positions:", total)


if __name__ == "__main__":
    main()
