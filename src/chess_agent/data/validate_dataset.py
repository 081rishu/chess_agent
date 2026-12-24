
import argparse
import json
import chess
from collections import Counter
from pathlib import Path

from chess_agent.data.time_class import classify_time_control


def parse_args():
    parser = argparse.ArgumentParser(description="Validate prepared positions dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/chess_data/positions.jsonl"),
        help="Path to the positions.jsonl file to validate.",
    )
    return parser.parse_args()


args = parse_args()
INPUT_PATH = args.input

stats = Counter()
invalid_fens = []
illegal_moves = []
duplicate_positions = Counter()
unique_moves = set()
unique_positions = set()

color_counts = Counter()
result_counts = Counter()
opening_counts = Counter()
time_control_counts = Counter()
time_class_counts = Counter()
missing_fields = Counter()

required_fields = [
    "game_id",
    "fen",
    "move_uci",
    "move_san",
    "color",
    "result",
    "date",
    "time_control",
    "opening_eco",
]

with INPUT_PATH.open("r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):

        if not line.strip():
            continue

        stats["total_examples"] += 1

        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            stats["invalid_json"] += 1
            continue

        # Check required fields
        for field in required_fields:
            if field not in record or record[field] in (None, ""):
                missing_fields[field] += 1

        fen = record.get("fen", "")
        move_uci = record.get("move_uci", "")

        # Validate FEN
        try:
            board = chess.Board(fen)

            if not board.is_valid():
                invalid_fens.append({
                    "line": line_number,
                    "fen": fen,
                    "status": board.status()
                })
                continue

        except (ValueError, TypeError):
            invalid_fens.append({
                "line": line_number,
                "fen": fen,
                "status": "FEN parsing failed"
            })
            continue

        stats["valid_fens"] += 1

        # Validate move notation
        try:
            move = chess.Move.from_uci(move_uci)
        except (ValueError, TypeError):
            illegal_moves.append({
                "line": line_number,
                "fen": fen,
                "move": move_uci,
                "reason": "Invalid UCI notation"
            })
            continue

        # Validate legality
        if move not in board.legal_moves:
            illegal_moves.append({
                "line": line_number,
                "fen": fen,
                "move": move_uci,
                "reason": "Illegal move in position"
            })
            continue

        stats["legal_moves"] += 1

        # Verify SAN consistency
        expected_san = board.san(move)
        if expected_san != record.get("move_san"):
            stats["san_mismatches"] += 1

        # Track positions and moves
        position_key = (
            board.board_fen(),
            board.turn,
            board.castling_xfen(),
            board.epd()
        )

        unique_positions.add(position_key)
        duplicate_positions[position_key] += 1
        unique_moves.add(move_uci)

        color_counts[record.get("color", "unknown")] += 1
        result_counts[record.get("result", "unknown")] += 1
        opening_counts[record.get("opening_eco", "unknown")] += 1
        time_control_counts[
            record.get("time_control", "unknown")
        ] += 1
        time_class_counts[
            classify_time_control(record.get("time_control", ""))
        ] += 1

# Summary
print("\n========== DATASET VALIDATION ==========")

print(f"Total examples:       {stats['total_examples']}")
print(f"Valid FENs:            {stats['valid_fens']}")
print(f"Legal moves:           {stats['legal_moves']}")
print(f"Invalid JSON:          {stats['invalid_json']}")
print(f"Invalid FENs:          {len(invalid_fens)}")
print(f"Illegal moves:         {len(illegal_moves)}")
print(f"SAN mismatches:        {stats['san_mismatches']}")

print("\n========== UNIQUENESS ==========")

print(f"Unique positions:      {len(unique_positions)}")
print(f"Repeated positions:    {sum(v > 1 for v in duplicate_positions.values())}")
print(f"Unique UCI moves:      {len(unique_moves)}")

print("\n========== COLOR DISTRIBUTION ==========")

for color, count in color_counts.most_common():
    print(f"{color}: {count}")

print("\n========== RESULTS ==========")

for result, count in result_counts.most_common():
    print(f"{result}: {count}")

print("\n========== TIME CONTROLS (raw) ==========")

for control, count in time_control_counts.most_common():
    print(f"{control}: {count}")

print("\n========== TIME CLASS BREAKDOWN ==========")

total_positions = sum(time_class_counts.values())
for time_class, count in time_class_counts.most_common():
    pct = (count / total_positions * 100) if total_positions else 0
    print(f"{time_class}: {count} ({pct:.1f}%)")

print("\n========== TOP OPENINGS ==========")

for opening, count in opening_counts.most_common(10):
    print(f"{opening}: {count}")

print("\n========== MISSING METADATA ==========")

for field, count in missing_fields.most_common():
    print(f"{field}: {count}")

print("\n========== ERROR SAMPLES ==========")

for error in invalid_fens[:5]:
    print("Invalid FEN:", error)

for error in illegal_moves[:5]:
    print("Illegal move:", error)

print("\n========== FINAL STATUS ==========")

if (
    stats["total_examples"] > 0
    and stats["invalid_json"] == 0
    and not invalid_fens
    and not illegal_moves
    and stats["san_mismatches"] == 0
):
    print("PASS: Dataset passed validation.")
else:
    print("WARNING: Dataset contains validation issues.")
