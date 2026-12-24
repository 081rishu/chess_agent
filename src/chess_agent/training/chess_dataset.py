
import json
from pathlib import Path

import chess
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


PROMOTION_MAP = {
    None: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
}


class ChessDataset(Dataset):
    def __init__(self, jsonl_path):
        self.records = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue

                record = json.loads(line)

                if "fen" not in record or "move_uci" not in record:
                    raise ValueError(
                        f"Missing FEN or move_uci at line {line_number}"
                    )

                self.records.append(record)

        print(f"Loaded {len(self.records)} positions from {jsonl_path}")

    def __len__(self):
        return len(self.records)

    @staticmethod
    def encode_board(board):
        # Shape: (18, 8, 8)
        # Rows: rank 8 at index 0, rank 1 at index 7.
        planes = np.zeros((18, 8, 8), dtype=np.float32)

        for square, piece in board.piece_map().items():
            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)

            color_offset = 0 if piece.color == chess.WHITE else 6
            channel = color_offset + piece.piece_type - 1

            planes[channel, row, col] = 1.0

        # Side to move
        planes[12, :, :] = float(board.turn == chess.WHITE)

        # Castling rights: K, Q, k, q
        planes[13, :, :] = float(
            board.has_kingside_castling_rights(chess.WHITE)
        )
        planes[14, :, :] = float(
            board.has_queenside_castling_rights(chess.WHITE)
        )
        planes[15, :, :] = float(
            board.has_kingside_castling_rights(chess.BLACK)
        )
        planes[16, :, :] = float(
            board.has_queenside_castling_rights(chess.BLACK)
        )

        # En passant square
        if board.ep_square is not None:
            row = 7 - chess.square_rank(board.ep_square)
            col = chess.square_file(board.ep_square)
            planes[17, row, col] = 1.0

        return torch.from_numpy(planes)

    def __getitem__(self, index):
        record = self.records[index]

        board = chess.Board(record["fen"])

        legal_moves = list(board.legal_moves)

        if not legal_moves:
            raise ValueError(f"No legal moves for position {record['fen']}")

        actual_move = chess.Move.from_uci(record["move_uci"])

        if actual_move not in legal_moves:
            raise ValueError(
                f"Recorded move {record['move_uci']} is illegal "
                f"for FEN {record['fen']}"
            )

        from_squares = []
        to_squares = []
        promotions = []

        target_index = None

        for i, move in enumerate(legal_moves):
            from_squares.append(move.from_square)
            to_squares.append(move.to_square)
            promotions.append(PROMOTION_MAP[move.promotion])

            if move == actual_move:
                target_index = i

        if target_index is None:
            raise RuntimeError("Could not find the actual move among candidates")

        return {
            "board": self.encode_board(board),
            "from_squares": torch.tensor(from_squares, dtype=torch.long),
            "to_squares": torch.tensor(to_squares, dtype=torch.long),
            "promotions": torch.tensor(promotions, dtype=torch.long),
            "target": target_index,
        }


def chess_collate_fn(batch):
    batch_size = len(batch)
    max_candidates = max(len(item["from_squares"]) for item in batch)

    boards = torch.stack([item["board"] for item in batch])

    from_squares = torch.zeros(
        (batch_size, max_candidates), dtype=torch.long
    )
    to_squares = torch.zeros(
        (batch_size, max_candidates), dtype=torch.long
    )
    promotions = torch.zeros(
        (batch_size, max_candidates), dtype=torch.long
    )

    candidate_mask = torch.zeros(
        (batch_size, max_candidates), dtype=torch.bool
    )

    targets = torch.tensor(
        [item["target"] for item in batch], dtype=torch.long
    )

    for i, item in enumerate(batch):
        count = len(item["from_squares"])

        from_squares[i, :count] = item["from_squares"]
        to_squares[i, :count] = item["to_squares"]
        promotions[i, :count] = item["promotions"]
        candidate_mask[i, :count] = True

    return {
        "boards": boards,
        "from_squares": from_squares,
        "to_squares": to_squares,
        "promotions": promotions,
        "candidate_mask": candidate_mask,
        "targets": targets,
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    train_path = project_root / "data/chess_data/splits/train.jsonl"

    dataset = ChessDataset(train_path)

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        collate_fn=chess_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    batch = next(iter(loader))

    print("\nBatch validation")
    print("----------------")

    for name, tensor in batch.items():
        print(f"{name}: {tuple(tensor.shape)} | {tensor.dtype}")

    batch_size = batch["targets"].shape[0]
    target_is_legal = batch["candidate_mask"][
        torch.arange(batch_size), batch["targets"]
    ]

    print("\nAll targets are legal:", target_is_legal.all().item())
    print(
        "Legal candidates per position:",
        batch["candidate_mask"].sum(dim=1).tolist()
    )

    if not target_is_legal.all():
        raise RuntimeError("A target points to a padded candidate!")

    print("\nDataset loader test passed!")
