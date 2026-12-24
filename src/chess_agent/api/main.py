"""FastAPI app serving the trained chess agent over HTTP for the portfolio
site's "play chess vs me" frontend.

Stateless by design: the API holds no per-game state. Every request carries
the full move list from the starting position; the server replays it onto a
fresh `chess.Board()` and asks the agent for its next move. See
`src/chess_agent/api/schemas.py` for the request/response shapes and
`src/chess_agent/api/service.py` for the game logic.

Run for local development with:
    uvicorn chess_agent.api.main:app --reload
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from chess_agent.api.schemas import HealthResponse, MoveRequest, MoveResponse
from chess_agent.api.service import GameOverError, InvalidMoveError, make_agent_move
from chess_agent.engine.agent import load_model

CHECKPOINT_PATH = (
    Path(__file__).resolve().parent.parent.parent.parent / "checkpoints" / "best_model.pt"
)

# Comma-separated list of allowed CORS origins, e.g.
# "https://my-portfolio.example.com,https://www.my-portfolio.example.com".
# Defaults to "*" (allow any origin) for local dev convenience. In
# production this MUST be set to the actual portfolio domain(s) -- leaving
# it as "*" on a deployed API lets any website call it from a browser.
_ALLOWED_ORIGINS_ENV = os.environ.get("CHESS_AGENT_ALLOWED_ORIGINS", "*")
ALLOWED_ORIGINS = [origin.strip() for origin in _ALLOWED_ORIGINS_ENV.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    app.state.device = device
    app.state.model = load_model(CHECKPOINT_PATH, device)
    yield
    # No teardown needed: the model holds no external resources to release.


app = FastAPI(title="chess-agent API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", device=str(app.state.device))


@app.post("/move", response_model=MoveResponse)
def move(request: MoveRequest):
    try:
        result = make_agent_move(
            app.state.model,
            request.moves,
            app.state.device,
            top_k=request.top_k,
            search_depth=request.depth,
        )
    except InvalidMoveError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except GameOverError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return MoveResponse(**result)
