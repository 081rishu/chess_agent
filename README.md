# chess_agent

A small PyTorch pipeline that trains a chess move-prediction model on one
person's own chess.com game history, to power a "play chess vs me" feature
on a portfolio website. The model learns to imitate the moves the owner
actually played, rather than to play strong chess.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

The project is laid out as an installable package under `src/chess_agent/`
(`data`, `training`, `engine`, `benchmarks`), so the `pip install -e . --no-deps`
step registers it in the venv and every script below is run as a module with
`python -m`.

For running the test suite, also install `requirements-dev.txt`
(`pip install -r requirements-dev.txt`).

## Pipeline

Run from the repo root. The data and a trained checkpoint are already
included under `data/` and `checkpoints/` (see below), so most visitors can
skip straight to `evaluate.py` or `test_model.py`.

1. `python -m chess_agent.data.fetch_games` - downloads all monthly PGN
   archives for the owner's chess.com account via the public chess.com API.
2. `python -m chess_agent.data.inspect_data` - prints summary stats on the
   raw PGN (results, time controls/classes, openings, games per month).
3. `python -m chess_agent.data.prepare_dataset` - converts the PGN games
   into per-ply training examples (`data/chess_data/positions.jsonl`), one
   FEN + move per position where it was the owner's turn. Supports
   `--time-class` to keep only certain time controls (e.g. rapid).
4. `python -m chess_agent.data.validate_dataset` - sanity-checks
   `positions.jsonl` (valid FENs, legal moves, SAN consistency,
   duplicate/unique positions).
5. `python -m chess_agent.data.split_dataset` - splits positions into
   `train`/`val`/`test` under `data/chess_data/splits/`, grouped and
   isolated by game and ordered chronologically.
6. `python -m chess_agent.training.train --max-epochs 5` - trains
   `ChessMoveModel`, with early stopping on validation loss, writing the
   best checkpoint to `checkpoints/best_model.pt` and a per-epoch
   `training_log.csv`.
7. `python -m chess_agent.training.evaluate` - reports top-1/3/5
   move-prediction accuracy of `checkpoints/best_model.pt` on the held-out
   test split.

Each data script accepts `--input`/`--output` to override default paths; run
any of them with `--help` for details.

Also included:
- `python -m chess_agent.training.test_model` - a quick forward/backward
  smoke test of the model architecture on a single batch.
- `python -m chess_agent.benchmarks.evaluate_maia` - an optional comparison
  of the trained model against the external [Maia](https://maiachess.com/)
  engine on the same test positions. Requires a separate local Maia install
  (not part of this repo); skip it if you don't have one.

## Data

The data under `data/chess_data/` is the owner's real chess.com game
history (raw monthly PGNs, the combined PGN, extracted positions, and
train/val/test splits). The raw PGN history is about 98% rapid (10-minute)
time control, with a small mix of blitz/bullet/daily; `positions.jsonl` and
the splits are built with
`python -m chess_agent.data.prepare_dataset --time-class rapid`, so the
dataset actually trained on is 100% rapid games for a stylistically
consistent model. You don't need to run `fetch_games.py` yourself unless you
want to retrain on different data.

## Model

`ChessMoveModel` (`src/chess_agent/training/model.py`) is a small CNN: a convolutional stem
plus a few residual blocks produce a board embedding, which is combined with
embeddings of each legal move's from-square, to-square, and promotion piece,
then scored by a small MLP to pick among the legal candidate moves.

Current checkpoint (`checkpoints/best_model.pt`, epoch 9, trained on the
rapid-only dataset) on the test split:

| Metric | Accuracy |
|---|---|
| Top-1 | 18.32% |
| Top-3 | 40.68% |
| Top-5 | 51.27% |

## Playing against it

Pure argmax on the model's move scores plays legal, "in style" moves but has
no lookahead: in self-play testing it reached clearly winning positions and
then shuffled into draws by repetition instead of finding checkmates, and
occasionally hung pieces outright. `src/chess_agent/engine/agent.py` adds a shallow search
layer on top: the model first scores and ranks every legal move in one
forward pass, then a classical alpha-beta negamax search (no neural-net
calls, just material counting) looks a few plies ahead through only the
model's top-K preferred moves to pick the best of them. This keeps the
agent playing moves the model considers "in style" while letting it convert
winning positions and dodge obvious blunders. It's a few-ply lookahead on
top of a style model, not a strong chess engine.

Play it interactively from the terminal with
`python -m chess_agent.engine.play` (`--depth` and `--top-k` to tune the
search, defaults 2 and 10).

## API

`src/chess_agent/api/` exposes the trained agent over HTTP so a separate
portfolio website's frontend can POST the current game state and get back
the agent's chosen move. It's stateless: the server keeps no per-game state,
the client sends the full list of moves played so far (as UCI strings, from
the starting position) with every request, and the server replays them onto
a fresh `chess.Board()` before asking the agent for its move. Sending the
full move list rather than a bare FEN matters because `select_move`'s
search uses `board.can_claim_draw()`, which needs real move-stack history.

Install with `pip install -r requirements-api.txt`, then run for local
development with:

```bash
uvicorn chess_agent.api.main:app --reload
```

The model (`checkpoints/best_model.pt`) is loaded once at startup via
FastAPI's `lifespan` context manager and reused across requests.

Endpoints:
- `GET /health` - readiness/uptime check. Returns
  `{"status": "ok", "device": "cuda"}` (or `"cpu"`) once the model is loaded.
- `POST /move` - request body `{"moves": ["e2e4", "e7e5"], "top_k": 10, "depth": 2}`
  (`moves` required, can be `[]` for the first move of a game; `top_k`
  clamped to 1-20 and `depth` clamped to 0-3, both optional, defaulting to
  `select_move`'s own defaults). Example response:
  ```json
  {
    "move": "g1f3",
    "san": "Nf3",
    "fen_after": "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
    "game_over": false,
    "outcome": null
  }
  ```
  Returns HTTP 400 if `moves` contains an illegal move (names the move and
  its index) or if the position is already game-over after replaying
  `moves` (no move to make); HTTP 422 if `top_k`/`depth` are outside their
  allowed ranges.

CORS is controlled by the `CHESS_AGENT_ALLOWED_ORIGINS` environment
variable (comma-separated origins), defaulting to `"*"` if unset. `"*"` is
fine for local development but **must** be set to the actual portfolio
domain(s) before deploying this publicly, so arbitrary websites can't call
the agent from a browser.

**CPU latency**: with no GPU (`device="cpu"`, the likely case for simple
production hosting), a single `select_move(top_k=10, depth=2)` call
averaged **~316 ms** and peaked at **~461 ms** across 5 sample positions
(measured on the dev machine's CPU; see `CHANGELOG.md` for the full
numbers). That's comfortably fast enough for a synchronous web request
(well under a second), so the current defaults don't need to be tuned down
for a CPU-only deployment. Model loading itself took ~48 ms on CPU (~300 ms
on CUDA, mostly CUDA context init) at `lifespan` startup, which is small
enough to not be a cold-start concern even on an auto-sleeping/serverless
host.

## Tests

```bash
pytest tests/
```

Covers time-control classification, board encoding, game-level
train/val/test isolation, the search agent's negamax sign convention,
mate-in-1 finding (both colors), a known NN-blunder-avoidance case, and
(`tests/test_api.py`) the `/health` and `/move` HTTP endpoints, including
illegal-move rejection, already-game-over rejection, out-of-range
`top_k`/`depth` rejection, and a round-trip self-consistency check. Running
the API tests requires `requirements-dev.txt`'s `httpx` (needed by
`fastapi.testclient.TestClient`).

## License

MIT, see `LICENSE`.
