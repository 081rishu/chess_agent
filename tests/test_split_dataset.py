import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "split_dataset.py"


def _make_positions(num_games=20, records_per_game=3):
    records = []
    for game_id in range(1, num_games + 1):
        for ply in range(records_per_game):
            records.append({
                "game_id": game_id,
                "date": f"2024-{(game_id % 12) + 1:02d}-{ply + 1:02d}",
            })
    return records


def test_split_dataset_keeps_games_isolated(tmp_path):
    input_path = tmp_path / "positions.jsonl"
    output_dir = tmp_path / "splits"

    with input_path.open("w", encoding="utf-8") as f:
        for record in _make_positions():
            f.write(json.dumps(record) + "\n")

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input", str(input_path),
            "--output", str(output_dir),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr

    split_game_ids = {}
    for split_name in ("train", "val", "test"):
        split_path = output_dir / f"{split_name}.jsonl"
        assert split_path.exists()

        game_ids = set()
        with split_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    game_ids.add(json.loads(line)["game_id"])

        split_game_ids[split_name] = game_ids

    assert not (split_game_ids["train"] & split_game_ids["val"])
    assert not (split_game_ids["train"] & split_game_ids["test"])
    assert not (split_game_ids["val"] & split_game_ids["test"])

    all_ids = set().union(*split_game_ids.values())
    assert all_ids == set(range(1, 21))
