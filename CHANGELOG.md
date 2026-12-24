# Changelog

Log of cleanup and improvement work on this repo. Dated entries, newest on
top. This is a living doc - keep appending new entries rather than rewriting
old ones.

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
