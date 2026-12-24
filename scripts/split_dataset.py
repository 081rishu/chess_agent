
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(description="Split positions.jsonl into train/val/test by game.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/chess_data/positions.jsonl"),
        help="Path to the positions.jsonl file to split.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/chess_data/splits"),
        help="Directory to write train.jsonl/val.jsonl/test.jsonl into.",
    )
    return parser.parse_args()


args = parse_args()
INPUT_PATH = args.input
OUTPUT_DIR = args.output

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Group all positions belonging to the same game
games = defaultdict(list)

with INPUT_PATH.open("r", encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue

        record = json.loads(line)
        games[record["game_id"]].append(record)

# Extract date for chronological sorting
game_metadata = []

for game_id, records in games.items():
    dates = [r["date"] for r in records if r.get("date")]

    date = min(dates) if dates else "Unknown"

    game_metadata.append({
        "game_id": game_id,
        "date": date,
        "records": records
    })

# Sort chronologically, using a seeded shuffle for games
# with identical dates.
random.seed(SEED)
random.shuffle(game_metadata)

game_metadata.sort(key=lambda x: x["date"])

total_games = len(game_metadata)

train_end = int(total_games * TRAIN_RATIO)
val_end = train_end + int(total_games * VAL_RATIO)

train_games = game_metadata[:train_end]
val_games = game_metadata[train_end:val_end]
test_games = game_metadata[val_end:]

splits = {
    "train": train_games,
    "val": val_games,
    "test": test_games
}

# Save positions
for split_name, split_games in splits.items():

    output_path = OUTPUT_DIR / f"{split_name}.jsonl"

    with output_path.open("w", encoding="utf-8") as output:
        for game in split_games:
            for record in game["records"]:
                output.write(json.dumps(record) + "\n")

    positions = sum(len(g["records"]) for g in split_games)

    dates = [g["date"] for g in split_games if g["date"] != "Unknown"]

    print(f"\n{split_name.upper()}")
    print(f"Games: {len(split_games)}")
    print(f"Positions: {positions}")
    print(f"Date range: {min(dates) if dates else 'Unknown'}"
          f" to {max(dates) if dates else 'Unknown'}")

# Check game-level isolation
game_sets = {
    name: {g["game_id"] for g in group}
    for name, group in splits.items()
}

assert not (game_sets["train"] & game_sets["val"])
assert not (game_sets["train"] & game_sets["test"])
assert not (game_sets["val"] & game_sets["test"])

print("\n========== FINAL SUMMARY ==========")
print(f"Total games: {total_games}")
print(f"Total positions: {sum(len(g['records']) for g in game_metadata)}")
print("Game-level isolation: PASSED")
print(f"Output directory: {OUTPUT_DIR}")
