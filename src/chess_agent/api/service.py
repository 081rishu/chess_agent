"""Game logic for the chess-agent API, independent of FastAPI.

Pure functions operating on `chess.Board` plus the loaded model, so they're
unit-testable without spinning up the ASGI app. FastAPI-specific concerns
(HTTP status codes, `HTTPException`) live in `main.py`; this module raises
the plain exceptions below instead.
"""

import chess

from chess_agent.engine.agent import select_move


class InvalidMoveError(Exception):
    """Raised when replaying the client-supplied move list fails because one
    of the moves isn't legal at the point it's applied."""


class GameOverError(Exception):
    """Raised when the position is already game-over after replaying the
    supplied moves, so there's no move for the agent to make."""


# `chess.Termination` member names -> short outcome strings for the API.
# Checkmate/stalemate/insufficient-material get their own precise label;
# every other termination (fifty-move rule, repetition, etc.) collapses to
# the generic "draw" the spec asks for.
_OUTCOME_LABELS = {
    chess.Termination.CHECKMATE: "checkmate",
    chess.Termination.STALEMATE: "stalemate",
    chess.Termination.INSUFFICIENT_MATERIAL: "insufficient_material",
}


def _outcome_label(outcome):
    """Map a `chess.Outcome` to one of the API's short outcome strings."""
    return _OUTCOME_LABELS.get(outcome.termination, "draw")


def replay_moves(moves):
    """Replay `moves` (a list of UCI strings) onto a fresh `chess.Board()`,
    validating each move is legal at the point it's applied.

    Returns the resulting `chess.Board`. Raises `InvalidMoveError` naming
    the bad move and its index if replay fails at any point.
    """
    board = chess.Board()

    for index, move_str in enumerate(moves):
        try:
            move = chess.Move.from_uci(move_str)
        except ValueError:
            raise InvalidMoveError(
                f"Move {index} ('{move_str}') is not a validly formatted UCI move."
            )

        if move not in board.legal_moves:
            raise InvalidMoveError(
                f"Move {index} ('{move_str}') is not legal in the position reached "
                f"after the preceding moves (FEN: {board.fen()})."
            )

        board.push(move)

    return board


def make_agent_move(model, moves, device, top_k=10, search_depth=2):
    """Replay `moves`, then have the agent pick and play its move.

    Returns a dict matching `MoveResponse`'s fields. Raises `InvalidMoveError`
    if `moves` doesn't replay cleanly, or `GameOverError` if the position is
    already game-over after replaying `moves` (no move for the agent to make).
    """
    board = replay_moves(moves)

    if board.is_game_over():
        outcome = board.outcome()
        reason = _outcome_label(outcome) if outcome is not None else "unknown"
        raise GameOverError(f"Game is already over ({reason}); no move to make.")

    move = select_move(model, board, device, top_k=top_k, search_depth=search_depth)
    san = board.san(move)  # SAN must be computed before pushing the move.
    board.push(move)

    game_over = board.is_game_over()
    outcome_str = None
    if game_over:
        outcome = board.outcome()
        outcome_str = _outcome_label(outcome) if outcome is not None else None

    return {
        "move": move.uci(),
        "san": san,
        "fen_after": board.fen(),
        "game_over": game_over,
        "outcome": outcome_str,
    }
