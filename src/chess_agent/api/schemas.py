"""Pydantic request/response models for the `/move` and `/health` endpoints.

Kept free of any FastAPI or `chess_agent.engine` imports so these models can
be reused or tested in isolation.
"""

from typing import Optional

from pydantic import BaseModel, Field


class MoveRequest(BaseModel):
    """Request body for `POST /move`.

    The client (portfolio frontend) owns all game state. `moves` is the full
    list of UCI moves played so far from the standard starting position --
    not a FEN -- so that replaying it onto a fresh `chess.Board()` rebuilds
    the exact move-stack history `select_move`'s search needs for correct
    repetition/draw detection via `board.can_claim_draw()`.
    """

    moves: list[str] = Field(
        ...,
        description=(
            "UCI moves played so far from the starting position, in order. "
            "Empty list means the agent is to make the first move of a new game."
        ),
    )
    top_k: int = Field(
        10,
        ge=1,
        le=20,
        description="Number of NN-ranked candidate moves to search among (clamped to 1-20).",
    )
    depth: int = Field(
        2,
        ge=0,
        le=3,
        description="Negamax search depth below the root move (clamped to 0-3).",
    )


class MoveResponse(BaseModel):
    """Response body for a successful `POST /move`."""

    move: str = Field(..., description="The agent's chosen move, in UCI.")
    san: str = Field(
        ..., description="The agent's chosen move in SAN, computed before it was pushed."
    )
    fen_after: str = Field(..., description="FEN of the position after the agent's move.")
    game_over: bool = Field(
        ..., description="Whether the game is over after the agent's move."
    )
    outcome: Optional[str] = Field(
        None,
        description=(
            "Short termination reason (e.g. 'checkmate', 'stalemate', "
            "'insufficient_material', 'draw') if game_over is true, else null."
        ),
    )


class HealthResponse(BaseModel):
    """Response body for `GET /health`."""

    status: str = Field(..., description="'ok' once the model is loaded and ready.")
    device: str = Field(..., description="The torch device the model is running on ('cuda' or 'cpu').")
