
import argparse
import chess.pgn
from collections import Counter
from pathlib import Path

from chess_agent.data.time_class import classify_time_control

USERNAME = "01rishu"


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect chess.com PGN dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/chess_data/01rishu_all_games.pgn"),
        help="Path to the combined PGN file.",
    )
    return parser.parse_args()


args = parse_args()
PGN_PATH = args.input

stats = Counter()
results = Counter()
colors = Counter()
time_controls = Counter()
time_classes = Counter()
time_class_results = Counter()
openings = Counter()
monthly_games = Counter()
parse_errors = 0

with PGN_PATH.open("r", encoding="utf-8", errors="replace") as pgn:
    while True:
        game = chess.pgn.read_game(pgn)

        if game is None:
            break

        stats["games"] += 1

        if game.errors:
            parse_errors += 1

        headers = game.headers
        white = headers.get("White", "").lower()
        black = headers.get("Black", "").lower()
        result = headers.get("Result", "*")

        results[result] += 1
        time_controls[headers.get("TimeControl", "Unknown")] += 1
        time_class = classify_time_control(headers.get("TimeControl", ""))
        time_classes[time_class] += 1
        openings[headers.get("ECO", "Unknown")] += 1

        date = headers.get("UTCDate", headers.get("Date", "Unknown"))
        if date != "Unknown" and len(date) >= 7:
            monthly_games[date[:7]] += 1

        if white == USERNAME.lower():
            colors["White"] += 1
            if result == "1-0":
                stats["wins"] += 1
                time_class_results[(time_class, "win")] += 1
            elif result == "0-1":
                stats["losses"] += 1
                time_class_results[(time_class, "loss")] += 1
            elif result == "1/2-1/2":
                stats["draws"] += 1
                time_class_results[(time_class, "draw")] += 1

        elif black == USERNAME.lower():
            colors["Black"] += 1
            if result == "0-1":
                stats["wins"] += 1
                time_class_results[(time_class, "win")] += 1
            elif result == "1-0":
                stats["losses"] += 1
                time_class_results[(time_class, "loss")] += 1
            elif result == "1/2-1/2":
                stats["draws"] += 1
                time_class_results[(time_class, "draw")] += 1
        else:
            stats["username_unmatched"] += 1

        stats["plies"] += game.end().ply()

print("\n=== DATASET SUMMARY ===")
print(f"Total games: {stats['games']}")
print(f"Total moves (plies): {stats['plies']}")
print(f"Games with parsing errors: {parse_errors}")
print(f"Games not matched to your username: {stats['username_unmatched']}")
print(f"Games as White: {colors['White']}")
print(f"Games as Black: {colors['Black']}")

print("\n=== RESULTS ===")
print(f"Wins: {stats['wins']}")
print(f"Losses: {stats['losses']}")
print(f"Draws: {stats['draws']}")
print(f"Unresolved/other results: {results['*']}")

print("\n=== TIME CONTROLS (raw) ===")
for control, count in time_controls.most_common():
    print(f"{control}: {count}")

print("\n=== TIME CLASS BREAKDOWN ===")
total_games = stats["games"]
for time_class, count in time_classes.most_common():
    pct = (count / total_games * 100) if total_games else 0
    print(f"{time_class}: {count} ({pct:.1f}%)")

print("\n=== WIN/LOSS/DRAW RATE BY TIME CLASS ===")
for time_class, _ in time_classes.most_common():
    wins = time_class_results[(time_class, "win")]
    losses = time_class_results[(time_class, "loss")]
    draws = time_class_results[(time_class, "draw")]
    decided = wins + losses + draws
    if decided == 0:
        continue
    print(
        f"{time_class}: "
        f"wins {wins} ({wins / decided * 100:.1f}%), "
        f"losses {losses} ({losses / decided * 100:.1f}%), "
        f"draws {draws} ({draws / decided * 100:.1f}%)"
    )

print("\n=== GAMES PER MONTH ===")
for month, count in sorted(monthly_games.items()):
    print(f"{month}: {count}")

print("\n=== MOST COMMON OPENING CODES ===")
for eco, count in openings.most_common(10):
    print(f"{eco}: {count}")
