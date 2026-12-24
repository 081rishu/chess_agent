
import argparse
import chess
import chess.pgn
import json
from pathlib import Path

from chess_agent.data.time_class import classify_time_control

USERNAME = "01rishu"
TIME_CLASS_CHOICES = ["bullet", "blitz", "rapid", "classical", "daily"]


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare per-ply training examples from PGN games.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/chess_data/01rishu_all_games.pgn"),
        help="Path to the combined PGN file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/chess_data/positions.jsonl"),
        help="Path to write the positions.jsonl output.",
    )
    parser.add_argument(
        "--time-class",
        action="append",
        default=None,
        help=(
            "Restrict output to game(s) of the given time class(es): "
            + ", ".join(TIME_CLASS_CHOICES)
            + ". Repeatable or comma-separated. Default: no filter (all games)."
        ),
    )
    args = parser.parse_args()

    if args.time_class:
        classes = set()
        for value in args.time_class:
            classes.update(part.strip() for part in value.split(","))
        for value in classes:
            if value not in TIME_CLASS_CHOICES:
                parser.error(
                    f"invalid --time-class value: {value!r} "
                    f"(choose from {', '.join(TIME_CLASS_CHOICES)})"
                )
        args.time_class = classes

    return args


args = parse_args()
INPUT_PATH = args.input
OUTPUT_PATH = args.output
TIME_CLASS_FILTER = args.time_class

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

games_count = 0
examples_count = 0
color_counts = {"white": 0, "black": 0}

with INPUT_PATH.open("r", encoding="utf-8", errors="replace") as pgn, \
     OUTPUT_PATH.open("w", encoding="utf-8") as output:

    while True:
        game = chess.pgn.read_game(pgn)

        if game is None:
            break

        headers = game.headers
        white = headers.get("White", "").strip().lower()
        black = headers.get("Black", "").strip().lower()

        if white == USERNAME.lower():
            user_color = chess.WHITE
            color_name = "white"
        elif black == USERNAME.lower():
            user_color = chess.BLACK
            color_name = "black"
        else:
            continue

        if TIME_CLASS_FILTER is not None:
            time_class = classify_time_control(headers.get("TimeControl", ""))
            if time_class not in TIME_CLASS_FILTER:
                continue

        games_count += 1
        color_counts[color_name] += 1

        result = headers.get("Result", "*")
        if result == "*":
            user_result = "unknown"
        elif result == "1/2-1/2":
            user_result = "draw"
        elif (result == "1-0") == user_color:
            user_result = "win"
        else:
            user_result = "loss"

        board = game.board()

        for ply, move in enumerate(game.mainline_moves()):
            if board.turn == user_color:
                example = {
                    "game_id": games_count,
                    "date": headers.get(
                        "UTCDate", headers.get("Date", "")
                    ),
                    "time_control": headers.get("TimeControl", ""),
                    "color": color_name,
                    "result": user_result,
                    "ply": ply,
                    "fen": board.fen(),
                    "move_uci": move.uci(),
                    "move_san": board.san(move),
                    "elo_self": headers.get(
                        "WhiteElo" if user_color else "BlackElo", ""
                    ),
                    "elo_opponent": headers.get(
                        "BlackElo" if user_color else "WhiteElo", ""
                    ),
                    "opening_eco": headers.get("ECO", ""),
                }

                output.write(json.dumps(example) + "\n")
                examples_count += 1

            board.push(move)

print(f"Games processed: {games_count}")
print(f"White games: {color_counts['white']}")
print(f"Black games: {color_counts['black']}")
print(f"Training examples: {examples_count}")
print(f"Saved to: {OUTPUT_PATH}")
