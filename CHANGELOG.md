# Changelog

Log of cleanup and improvement work on this repo. Dated entries, newest on
top. This is a living doc - keep appending new entries rather than rewriting
old ones.

## 2026-12-24 - Added a FastAPI backend (src/chess_agent/api/) to serve the agent over HTTP

Built the first piece of the "play chess vs me" portfolio-site integration:
a stateless HTTP API in front of the trained agent, so the portfolio
frontend owns game state and the server just answers "what's the agent's
move here" per request.

Added:
- `src/chess_agent/api/schemas.py` - `MoveRequest` (`moves: list[str]`
  required, `top_k` clamped 1-20, `depth` clamped 0-3, both default to
  `select_move`'s own defaults of 10/2), `MoveResponse`, `HealthResponse`.
- `src/chess_agent/api/service.py` - FastAPI-independent game logic:
  `replay_moves` (replays a UCI move list onto a fresh `chess.Board()`,
  validating legality at each step) and `make_agent_move` (replay + call
  `select_move` + push + build the response dict), raising plain
  `InvalidMoveError`/`GameOverError` exceptions rather than HTTP-specific
  ones, so this module is unit-testable without the ASGI app.
- `src/chess_agent/api/main.py` - the FastAPI app. Loads
  `checkpoints/best_model.pt` once at startup via the `lifespan` context
  manager (not the deprecated `@app.on_event`), storing the model and
  `torch.device` on `app.state`. `GET /health` and `POST /move` endpoints;
  `InvalidMoveError`/`GameOverError` both map to HTTP 400, out-of-range
  `top_k`/`depth` are rejected by Pydantic as HTTP 422. CORS via
  `CORSMiddleware`, origins from `CHESS_AGENT_ALLOWED_ORIGINS` (comma-
  separated env var), defaulting to `"*"` for local dev (must be set to the
  real portfolio domain in production).
- `tests/test_api.py` - 8 new tests using `fastapi.testclient.TestClient`
  as a context manager (so `lifespan` actually runs against the real
  checkpoint): health check, a fresh-game move, illegal-move-in-history
  rejection, already-checkmate rejection (fool's mate sequence), out-of-
  range `top_k`/`depth` rejection, and a round-trip self-consistency check
  (feed the API's own returned move back into the next request).
- `requirements-api.txt` (`fastapi==0.168.4`, `uvicorn[standard]==0.58.0`);
  added `httpx==0.29.0` to `requirements-dev.txt` as a test-only dependency
  (`fastapi.testclient.TestClient` needs it).
- `README.md`: new "API" section (endpoints, example request/response, CORS
  env var, and the CPU latency finding below); test-coverage blurb updated
  to mention `test_api.py`.

Why the design choices: the request carries the full move list (UCI, from
the starting position) rather than a bare FEN, because `select_move`'s
negamax search calls `board.can_claim_draw()`, which depends on the
`chess.Board`'s actual move-stack history -- a FEN alone loses that, so
repetition detection would silently degrade if the API accepted FEN-only
requests.

Verification:
- `pytest tests/ -v`: **27 passed** (19 pre-existing + 8 new), 0 failed.
- Started the real server (`uvicorn chess_agent.api.main:app --host
  127.0.0.1 --port 8008`) and hit it with real `curl` requests (not just
  `TestClient`):
  - `GET /health` -> `{"status":"ok","device":"cuda"}`
  - `POST /move {"moves": []}` -> `{"move":"e2e4","san":"e4","fen_after":
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "game_over":false,"outcome":null}`
  - `POST /move {"moves": [], "top_k": 10, "depth": 2}` -> identical response
    (confirms explicit defaults match implicit ones).
- **CPU-only latency** (forced `device=torch.device("cpu")`, defaults
  `top_k=10, depth=2`, 5 calls across a short self-play sequence on the dev
  machine): **average 315.7 ms, max 460.9 ms** per `select_move` call.
  Comfortably fast for a synchronous web request (well under 1 second), so
  no tuning of the defaults is needed for CPU-only production hosting.
  Model-loading time at startup (the cold-start-relevant number): **~48 ms
  on CPU**, ~300 ms on CUDA (mostly CUDA context initialization, not model
  size) -- negligible either way, even for an auto-sleeping/serverless
  host.

## 2026-12-24 - Restructured scripts/ into an installable src/chess_agent package

The old flat `scripts/` layout mixed data-pipeline, model-training, and
game-playing/inference code together in one directory, which was starting to
get in the way now that an API layer (serving the trained agent to the
portfolio site) is the next planned piece of work. Reorganized into a proper
installable package with no behavior change: same checkpoint compatibility,
same CLI behavior, same test results.

- Moved (not renamed) every file under `scripts/` into
  `src/chess_agent/{data,training,engine,benchmarks}/`:
  - `data/`: `time_class.py`, `fetch_games.py`, `inspect_data.py`,
    `prepare_dataset.py`, `validate_dataset.py`, `split_dataset.py`.
  - `training/`: `chess_dataset.py`, `model.py`, `train.py`, `evaluate.py`,
    `test_model.py`.
  - `engine/`: `agent.py`, `play.py`.
  - `benchmarks/`: `evaluate_maia.py`.
  - Deleted the now-empty `scripts/` directory.
- Fixed every intra-project import to the new absolute package path (e.g.
  `from time_class import ...` -> `from chess_agent.data.time_class import
  ...`) and every `Path(__file__)`-based repo-root resolution to account for
  the new, one-level-deeper nesting (`train.py`'s `ROOT`, `evaluate.py`'s
  `ROOT`, `chess_dataset.py`'s and `play.py`'s `__file__`-based paths: 2
  hops -> 4 hops up from the file to the repo root).
- Added `pyproject.toml` (setuptools, `src` layout, package name
  `chess-agent`, no `dependencies` list — dependencies stay managed only via
  `requirements.txt`/`requirements-dev.txt`) and installed the package
  editable (`pip install -e . --no-deps`) so `import chess_agent...` and
  `python -m chess_agent.<subpkg>.<module>` work from any CWD.
- Updated `tests/` imports to the new `chess_agent.xxx.yyy` paths;
  `test_split_dataset.py` now invokes `python -m
  chess_agent.data.split_dataset` as a subprocess instead of a hardcoded
  script path. Removed `pythonpath = scripts` from `pytest.ini` (no longer
  needed with the editable install).
- Updated `README.md`'s pipeline commands from `python scripts/X.py` to
  `python -m chess_agent.<subpackage>.<module>`, and added the
  `pip install -e . --no-deps` step to Setup.

Verification: `pytest tests/` still passes all 19 tests; `test_model.py`
smoke test still passes; `evaluate.py` reproduces the exact same test
accuracy as before (top-1 18.32%, top-3 40.68%, top-5 51.27%, checkpoint
epoch 9); a short debug run of `train.py` (3 train/val batches, 1 epoch,
scratch checkpoint dir) completes with no import errors; `checkpoints/
best_model.pt` is confirmed byte-for-byte unchanged (same md5, same mtime)
by this restructuring.

## 2026-12-24 - Added shallow search on top of the model (scripts/agent.py)

A prior self-play investigation found that pure greedy argmax on the
trained model's move scores plays legal, plausible moves but has NO
lookahead: self-play games reached clearly winning positions and then
drew by repetition instead of finding checkmates, and the model made real
one-move blunders (e.g. hanging a queen with Qxb7 in a mid-game position).

Added:
- `scripts/agent.py`: `load_model`, `score_legal_moves` (one NN forward
  pass per move decision, ranks all legal moves), `evaluate_material`
  (material-only static eval), `negamax` (alpha-beta negamax, no
  neural-net calls, standard sign convention relative to `board.turn`),
  and `select_move` (NN narrows legal moves to a top-K shortlist,
  `top_k=10` by default, then a `search_depth=2`-ply negamax search picks
  the best of those K root moves — 3 total plies of lookahead including
  the root move itself; ties broken in favor of the model's own ranking
  to keep the "in style" behavior).
- `scripts/play.py`: interactive terminal CLI to play against the agent
  (SAN or UCI input, `--depth`/`--top-k` flags).
- `tests/test_agent.py`: sign-convention checks (negamax score flips sign
  with side-to-move on identical material), mate-in-1 found for both
  colors, and a regression test for the specific Qxb7 queen-hang case
  found below.

Verification findings (checkpoint `best_model.pt`, CUDA, GTX 1650 Ti):
- **Sign convention**: confirmed correct — with White up a queen,
  `negamax(depth=0)` returns +9.0 when White is to move and -9.0 when
  Black is to move on the identical position (same material, turn
  flipped).
- **Mate-in-1**: found correctly for both colors on constructed back-rank
  mate positions (`Re8#` for White, `Re1#` for Black), both via raw
  `negamax` root-move scan and via `select_move`.
- **Blunder avoidance**: found a real position (by probing the model's
  own argmax play) where the NN's #1-ranked move, `Qxb7`, hangs the queen
  to `Bxb7`. `select_move` with `search_depth>=1` picks `Qe4` instead — a
  safe alternative that was within the default `top_k=10` shortlist.
- **Full games, before/after** (150-ply cap, same RNG seed, `top_k=10`,
  `search_depth=2`):
  - Self-play, pure argmax (before): drew by **threefold repetition at
    ply 71**, despite reaching a winning position.
  - Self-play, with search (after): **checkmate (White wins) at ply 91**.
  - Agent (White) vs. uniform-random (Black), pure argmax (before): hit
    the **150-ply cap with no decision** (never converted the completely
    winning position against random moves).
  - Agent (White) vs. uniform-random (Black), with search (after):
    **checkmate (White wins) at ply 83**.
  - No illegal moves produced in any game, before or after.
- **Timing**: `select_move` (`top_k=10`, `search_depth=2`) averaged
  **~475 ms/move** (max ~1740 ms) across both post-search games on CUDA.
  That's usable for a turn-based "play vs me" web feature but too slow
  for anything real-time; `--top-k`/`--depth` are exposed as CLI flags on
  `play.py` so they can be tuned down (e.g. `top_k=6`, `depth=1`) if move
  latency needs to come down for the portfolio-site integration.

Docs: added a "Playing against it" section to `README.md` describing the
search approach and `scripts/play.py`.

## 2026-12-24 - Rebuilt dataset rapid-only and retrained

The owner decided a stylistically consistent, single-time-control dataset
was more important than the extra ~2% of (non-rapid) examples, so the
dataset was rebuilt to keep rapid games only and the model was retrained
from scratch on it.

Dataset:
- Regenerated `data/chess_data/positions.jsonl` via
  `prepare_dataset.py --time-class rapid` against
  `01rishu_all_games.pgn` (1872 rapid games out of 1906 total games in the
  raw history). `validate_dataset.py` passes with 0 invalid FENs/illegal
  moves/SAN mismatches and a time-class breakdown of 100% rapid.
  - Examples: 62,884 -> 61,922 (mixed-time-control -> rapid-only).
- Rebuilt `data/chess_data/splits/{train,val,test}.jsonl` via
  `split_dataset.py` (chronological, game-isolated). Game-level isolation
  still passes.
  - Train: 49,838 -> 48,876
  - Val: 6,432 -> 6,568
  - Test: 6,614 -> 6,478

Training:
- Retrained `ChessMoveModel` from scratch with `train.py` defaults (batch
  size 32, lr 0.001, max epochs 30, patience 5) on the new rapid-only
  splits. Early stopping triggered after epoch 14 (best validation loss at
  epoch 9, no improvement for 5 epochs after that); best checkpoint saved
  to `checkpoints/best_model.pt`, replacing the old mixed-time-control
  checkpoint (previously epoch 11).
- New test-set accuracy (`evaluate.py`, checkpoint epoch 9):
  - Top-1: 21.17% -> 18.32%
  - Top-3: 42.08% -> 40.68%
  - Top-5: 53.21% -> 51.27%
  - Accuracy dropped slightly relative to the old mixed-data checkpoint,
    consistent with training on a smaller, cleaner dataset; the owner opted
    for this for stylistic consistency over the small accuracy gain from
    including off-style blitz/bullet/daily games.
- Updated `README.md`'s Model accuracy table and Data section to describe
  the rapid-only dataset and new numbers.

## 2026-12-24

Pre-release cleanup pass before first public push.

Data inspection:
- Added `scripts/time_class.py` with `classify_time_control()`, classifying
  a PGN `TimeControl` header into bullet/blitz/rapid/classical/daily/unknown
  using chess.com's own cutoffs.
- `inspect_data.py` and `validate_dataset.py` now report a time-class
  breakdown (counts and percentages) in addition to raw time-control
  strings; `inspect_data.py` also reports win/loss/draw rate per time class.

CLI flexibility:
- `inspect_data.py`, `validate_dataset.py`, `prepare_dataset.py`, and
  `split_dataset.py` all gained `--input`/`--output` arguments instead of
  hardcoded paths.
- `prepare_dataset.py` gained an optional `--time-class` filter (repeatable
  or comma-separated) to build a dataset restricted to specific time
  controls, e.g. rapid-only.

Training:
- `train.py` gained argparse-driven hyperparameters (`--batch-size`,
  `--learning-rate`, `--weight-decay`, `--max-epochs`, `--patience`,
  `--data-dir`, `--checkpoint-dir`, `--seed`) instead of hardcoded
  constants.
- Added early stopping on validation loss (`--patience`) and a per-epoch
  `training_log.csv` written into the checkpoint directory.
- Added `--max-train-batches`/`--max-val-batches` debug flags to cap batches
  per epoch for fast smoke runs.

Dead code removal:
- Deleted `scripts/encode_dataset.py` and `data/chess_data/encoded/`: an
  older, fixed-move-encoding scheme that was incompatible with the
  candidate-move-scoring encoding `chess_dataset.py`/`model.py` actually
  use, and that nothing else in the pipeline read.
- Removed the empty `src/chess_agent/` placeholder package (unused, no
  files, not imported anywhere).

Repo hygiene / public-release prep:
- Added `.gitignore` (`venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`,
  OS/editor cruft).
- Pinned `requirements.txt` to the exact versions installed in the dev venv
  (`requests`, `python-chess`, `numpy`, `torch`); added
  `requirements-dev.txt` for `pytest` (dev-only, not needed to run the
  pipeline).
- Added `LICENSE` (MIT).
- Added a `pytest` suite under `tests/` (plus `pytest.ini` wiring
  `scripts/` onto `pythonpath`):
  - `test_time_class.py` - bullet/blitz/rapid/rapid-with-increment/
    classical/daily/unknown cases for `classify_time_control`.
  - `test_chess_dataset.py` - `ChessDataset.encode_board` output shape,
    side-to-move plane correctness before/after a move, and piece-plane
    one-hot counts against the known starting position.
  - `test_split_dataset.py` - runs `split_dataset.py` as a subprocess
    against a synthetic positions file and asserts no `game_id` appears in
    more than one of train/val/test.
  - All 13 tests pass locally.
- Added `README.md` describing the project, setup, pipeline order, data/
  model notes, and current test-set accuracy (top-1 21.17%, top-3 42.08%,
  top-5 53.21%).
