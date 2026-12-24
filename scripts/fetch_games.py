import requests
import os
from pathlib import Path

api_url = "https://api.chess.com/pub/player/01rishu"
output_dir = Path("data/chess_data")
output_dir.mkdir(exist_ok=True)

HEADERS = {
    "User-Agent": "PersonalChessBotResearch/1.0"
}

# Fetch the available monthly archives
response = requests.get(
    f"{api_url}/games/archives",
    headers=HEADERS,
    timeout=30,
)
response.raise_for_status()

archives = response.json()["archives"]
print(f"Found {len(archives)} monthly archives")

all_games = []

for i, archive_url in enumerate(archives, start=1):
    # Each monthly archive has a corresponding PGN endpoint
    pgn_url = f"{archive_url}/pgn"

    try:
        response = requests.get(
            pgn_url,
            headers=HEADERS,
            timeout=60,
        )
        response.raise_for_status()

        pgn = response.text.strip()

        if pgn:
            # Save each month separately
            month_file = output_dir / f"month_{i:03}.pgn"
            month_file.write_text(pgn + "\n", encoding="utf-8")
            all_games.append(pgn)

        print(f"[{i}/{len(archives)}] Downloaded {archive_url}")

    except requests.RequestException as error:
        print(f"Failed: {archive_url}: {error}")

combined_file = output_dir / "01rishu_all_games.pgn"
combined_file.write_text(
    "\n\n".join(all_games) + "\n" if all_games else "",
    encoding="utf-8",
)

print(f"\nSaved dataset to: {combined_file}")
print(f"Monthly archives downloaded: {len(all_games)}")
