"""
Simple interactive CLI to play against the trained agent (NN shortlist +
shallow negamax search, see `agent.py`) from the terminal.

Usage:
    python -m chess_agent.engine.play [--depth 2] [--top-k 10]

You'll be asked which color you want to play (default White). Enter moves
in either SAN (e.g. `Nf3`, `O-O`, `exd5`) or UCI (e.g. `g1f3`, `e2e4`).
"""

import argparse
from pathlib import Path

import chess
import torch

from chess_agent.engine.agent import load_model, select_move


def parse_move(board, text):
    """Parse `text` as either SAN or UCI against `board`. Returns a
    `chess.Move` or raises `ValueError` if it's not a legal move in either
    notation."""
    text = text.strip()

    try:
        return board.parse_san(text)
    except ValueError:
        pass

    try:
        move = chess.Move.from_uci(text.lower())
    except ValueError:
        raise ValueError(f"Could not parse '{text}' as SAN or UCI")

    if move not in board.legal_moves:
        raise ValueError(f"'{text}' is not a legal move")

    return move


def announce_result(board):
    outcome = board.outcome(claim_draw=True)

    if outcome is None:
        print("Game not over.")
        return

    if outcome.winner is None:
        print(f"Game over: draw ({outcome.termination.name}).")
    else:
        winner = "White" if outcome.winner == chess.WHITE else "Black"
        print(f"Game over: {winner} wins ({outcome.termination.name}).")


def main():
    parser = argparse.ArgumentParser(description="Play against the chess agent.")
    parser.add_argument(
        "--checkpoint",
        default=str(
            Path(__file__).resolve().parent.parent.parent.parent
            / "checkpoints"
            / "best_model.pt"
        ),
        help="Path to the trained checkpoint.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=2,
        help="Negamax search depth below the root move (default: 2).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of NN-ranked candidate moves to search among (default: 10).",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device}...")
    model = load_model(args.checkpoint, device)

    color_input = input("Play as White or Black? [White]: ").strip().lower()
    human_is_white = color_input not in ("black", "b")
    human_color = chess.WHITE if human_is_white else chess.BLACK
    print(f"You are playing {'White' if human_is_white else 'Black'}.")

    board = chess.Board()
    print(board)
    print()

    while not board.is_game_over(claim_draw=True):
        if board.turn == human_color:
            move_text = input("Your move (SAN or UCI): ")
            try:
                move = parse_move(board, move_text)
            except ValueError as exc:
                print(f"Invalid move: {exc}")
                continue
            board.push(move)
        else:
            print("Agent is thinking...")
            move = select_move(
                model, board, device, top_k=args.top_k, search_depth=args.depth
            )
            san = board.san(move)
            board.push(move)
            print(f"Agent plays: {san}")

        print()
        print(board)
        turn_name = "White" if board.turn == chess.WHITE else "Black"
        print(f"{turn_name} to move.")
        print()

    announce_result(board)


if __name__ == "__main__":
    main()
