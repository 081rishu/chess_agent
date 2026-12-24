
import torch

from chess_agent.training.chess_dataset import ChessDataset, chess_collate_fn
from chess_agent.training.model import ChessMoveModel
from torch.utils.data import DataLoader


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    dataset = ChessDataset(
        "data/chess_data/splits/train.jsonl"
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        collate_fn=chess_collate_fn,
    )

    batch = next(iter(loader))

    model = ChessMoveModel().to(device)

    boards = batch["boards"].to(device)
    from_squares = batch["from_squares"].to(device)
    to_squares = batch["to_squares"].to(device)
    promotions = batch["promotions"].to(device)
    mask = batch["candidate_mask"].to(device)
    targets = batch["targets"].to(device)

    logits = model(
        boards,
        from_squares,
        to_squares,
        promotions,
        mask,
    )

    loss = torch.nn.functional.cross_entropy(logits, targets)

    predictions = logits.argmax(dim=1)
    accuracy = (predictions == targets).float().mean()

    print("\nModel test")
    print("----------")
    print("Logits shape:", logits.shape)
    print("Loss:", loss.item())
    print("Batch accuracy:", accuracy.item())

    loss.backward()

    print("Backward pass: passed")
    print("GPU memory allocated:",
          round(torch.cuda.memory_allocated() / 1024**2, 2), "MB")

    print("\nModel test passed!")


if __name__ == "__main__":
    main()
