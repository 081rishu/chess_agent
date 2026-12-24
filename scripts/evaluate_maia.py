
import argparse
import json
from collections import defaultdict
from pathlib import Path

import chess
import chess.engine
import chess.pgn


PGN_PATH = Path("data/chess_data/01rishu_all_games.pgn")
TEST_PATH = Path("data/chess_data/splits/test.jsonl")
OUTPUT_DIR = Path("data/chess_data/maia_results")

MAIA_DIR = Path.home() / "maia3"
MAIA_PYTHON = MAIA_DIR / "venv" / "bin" / "python"
MAIA_MODEL = "maia3-5m"

ELO_LEVELS = [830, 1200, 1500]
MULTIPV = 5
ENGINE_TIMEOUT = 180
MOVE_TIME = 0.01


def load_test_positions():
    positions = []

    with TEST_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                positions.append(json.loads(line))

    return positions


def load_pgn_games():
    games = {}

    with PGN_PATH.open(encoding="utf-8") as f:
        game_id = 0

        while True:
            game = chess.pgn.read_game(f)

            if game is None:
                break

            headers = game.headers
            username = "01rishu"

            if headers.get("White", "").lower() == username.lower():
                user_color = chess.WHITE
            elif headers.get("Black", "").lower() == username.lower():
                user_color = chess.BLACK
            else:
                continue

            game_id += 1

            board = game.board()
            positions_by_ply = {}

            for ply, move in enumerate(game.mainline_moves()):
                if board.turn == user_color:
                    positions_by_ply[ply] = {
                        "fen": board.fen(),
                        "board": board.copy(stack=True),
                        "move_uci": move.uci(),
                    }

                board.push(move)

            games[game_id] = positions_by_ply

    return games


def load_cache(path):
    cache = {}

    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    cache[item["key"]] = item

    return cache


def save_cache_item(path, cache, key, predictions):
    item = {
        "key": key,
        "predictions": predictions,
    }

    cache[key] = item

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item) + "\n")


def make_engine():
    if not MAIA_PYTHON.exists():
        raise FileNotFoundError(
            f"Maia Python interpreter not found: {MAIA_PYTHON}"
        )

    command = [
        str(MAIA_PYTHON),
        "-m",
        "maia3.uci",
        "--model",
        MAIA_MODEL,
        "--use-uci-history",
        "--device",
        "cuda",
        "--multipv",
        str(MULTIPV),
    ]

    return chess.engine.SimpleEngine.popen_uci(
        command,
        timeout=ENGINE_TIMEOUT,
        cwd=str(MAIA_DIR),
    )


def get_predictions(engine, board, self_elo, opponent_elo, move_time):
    engine.configure({
        "SelfElo": self_elo,
        "OppoElo": opponent_elo,
    })

    results = engine.analyse(
        board,
        chess.engine.Limit(time=move_time),
        multipv=MULTIPV,
    )

    return [
        result["pv"][0].uci()
        for result in results
        if result.get("pv")
    ]


def calculate_metrics(records):
    total = len(records)

    if not total:
        return {}

    top1 = sum(r["top1"] for r in records)
    top3 = sum(r["top3"] for r in records)
    top5 = sum(r["top5"] for r in records)

    return {
        "positions": total,
        "top1": round(100 * top1 / total, 2),
        "top3": round(100 * top3 / total, 2),
        "top5": round(100 * top5 / total, 2),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Maia-3 against historical Chess.com moves."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit the number of test positions. 0 means all positions.",
    )

    parser.add_argument(
        "--move-time",
        type=float,
        default=MOVE_TIME,
        help="Time allocated per Maia prediction in seconds.",
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit cannot be negative")

    if args.move_time <= 0:
        parser.error("--move-time must be greater than zero")

    move_time = args.move_time

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cache_path = OUTPUT_DIR / "predictions.jsonl"
    report_path = OUTPUT_DIR / "benchmark.json"

    print("Loading test positions...")
    test_positions = load_test_positions()

    if args.limit:
        test_positions = test_positions[:args.limit]

    print("Test positions:", len(test_positions))

    print("Loading original PGN games...")
    games = load_pgn_games()

    print("Games loaded:", len(games))

    cache = load_cache(cache_path)
    print("Cached predictions:", len(cache))

    # Validate every test position against its original PGN game.
    validated = []

    for record in test_positions:
        game_id = record["game_id"]
        ply = record["ply"]

        if game_id not in games:
            raise ValueError(f"Game {game_id} missing from original PGN")

        if ply not in games[game_id]:
            raise ValueError(
                f"Position missing: game={game_id}, ply={ply}"
            )

        original = games[game_id][ply]

        if original["fen"] != record["fen"]:
            raise ValueError(
                f"FEN mismatch: game={game_id}, ply={ply}"
            )

        if original["move_uci"] != record["move_uci"]:
            raise ValueError(
                f"Move mismatch: game={game_id}, ply={ply}"
            )

        validated.append((record, original["board"]))

    print("PGN validation: PASSED")

    engine = None
    results_by_elo = defaultdict(list)

    # Avoid sending identical Elo configuration repeatedly.
    current_config = None

    try:
        print("\nStarting Maia-3...")
        engine = make_engine()
        print("Maia-3 engine started successfully.")

        for elo in ELO_LEVELS:
            print(f"\n===== Maia SelfElo: {elo} =====")

            for index, (record, board) in enumerate(validated, 1):
                game_id = record["game_id"]
                ply = record["ply"]

                opponent_elo = int(record["elo_opponent"] or elo)

                key = f"{game_id}:{ply}:{elo}:{opponent_elo}"

                if key in cache:
                    predictions = cache[key]["predictions"]

                else:
                    config = (elo, opponent_elo)

                    if config != current_config:
                        engine.configure({
                            "SelfElo": elo,
                            "OppoElo": opponent_elo,
                        })
                        current_config = config

                    raw_results = engine.analyse(
                        board,
                        chess.engine.Limit(time=move_time),
                        multipv=MULTIPV,
                    )

                    predictions = [
                        result["pv"][0].uci()
                        for result in raw_results
                        if result.get("pv")
                    ]

                    save_cache_item(
                        cache_path,
                        cache,
                        key,
                        predictions,
                    )

                actual = record["move_uci"]

                result = {
                    "game_id": game_id,
                    "ply": ply,
                    "color": record["color"],
                    "rating": int(record["elo_self"] or 0),
                    "actual": actual,
                    "predictions": predictions,
                    "top1": bool(
                        predictions and predictions[0] == actual
                    ),
                    "top3": actual in predictions[:3],
                    "top5": actual in predictions[:5],
                }

                results_by_elo[elo].append(result)

                if index % 100 == 0 or index == len(validated):
                    metrics = calculate_metrics(
                        results_by_elo[elo]
                    )

                    print(
                        f"{index}/{len(validated)} positions | "
                        f"Top-1: {metrics['top1']}% | "
                        f"Top-3: {metrics['top3']}% | "
                        f"Top-5: {metrics['top5']}%"
                    )

    finally:
        if engine is not None:
            engine.quit()

    report = {}

    for elo, records in results_by_elo.items():
        overall = calculate_metrics(records)

        white = calculate_metrics([
            r for r in records if r["color"] == "white"
        ])

        black = calculate_metrics([
            r for r in records if r["color"] == "black"
        ])

        report[str(elo)] = {
            "overall": overall,
            "white": white,
            "black": black,
        }

        print(f"\n===== RESULTS: {elo} Elo =====")
        print("Overall:", overall)
        print("White:", white)
        print("Black:", black)

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nBenchmark saved to:", report_path)
    print("Prediction cache:", cache_path)


if __name__ == "__main__":
    main()
