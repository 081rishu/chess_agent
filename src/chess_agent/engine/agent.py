"""
Move-selection agent: NN-ranked shortlist + shallow negamax search.

Greedy argmax on the trained model's move scores plays legal, "in style"
moves but has no lookahead at all -- in self-play testing it reached clearly
winning positions and then shuffled into draws by repetition instead of
finding mates, and made real one-move blunders (hanging pieces to a simple
reply). This module adds a classical alpha-beta negamax search layered on
top of the model:

1. The trained model scores every legal move once (single forward pass) and
   ranks them.
2. Only the top `top_k` model-preferred moves are considered as *root*
   moves -- this is what keeps the agent playing in the owner's style
   rather than turning into a generic engine.
3. Among those shortlisted root moves, a material-based negamax search with
   alpha-beta pruning picks whichever one leads to the best position
   `search_depth` plies later, tie-breaking in favor of the model's own
   preference.

The search itself never calls the neural net -- it's plain material-count
negamax, exactly like a classical chess engine's leaf evaluation.
"""

import chess
import torch

from chess_agent.training.chess_dataset import ChessDataset, PROMOTION_MAP
from chess_agent.training.model import ChessMoveModel


PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

# Large-magnitude mate score. Subtracting `depth` makes a faster mate score
# strictly better (less negative, from the mated side's perspective) than a
# slower one, so the search prefers the quickest mate among equal options.
MATE_SCORE = 10_000.0


def load_model(checkpoint_path, device):
    """Load `ChessMoveModel` weights from `checkpoint_path` onto `device`,
    in eval() mode, ready for inference."""
    model = ChessMoveModel()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def score_legal_moves(model, board, device):
    """Run exactly one forward pass of `model` over every legal move in
    `board` and return `[(move, score), ...]` sorted by descending score.

    This is the only place that calls the neural net during move
    selection -- `negamax` below is pure material search.
    """
    legal_moves = list(board.legal_moves)

    if not legal_moves:
        return []

    from_squares = [move.from_square for move in legal_moves]
    to_squares = [move.to_square for move in legal_moves]
    promotions = [PROMOTION_MAP[move.promotion] for move in legal_moves]

    board_tensor = (
        ChessDataset.encode_board(board).unsqueeze(0).to(device)
    )
    from_tensor = torch.tensor([from_squares], dtype=torch.long, device=device)
    to_tensor = torch.tensor([to_squares], dtype=torch.long, device=device)
    promotion_tensor = torch.tensor(
        [promotions], dtype=torch.long, device=device
    )
    mask_tensor = torch.ones(
        (1, len(legal_moves)), dtype=torch.bool, device=device
    )

    logits = model(
        board_tensor,
        from_tensor,
        to_tensor,
        promotion_tensor,
        mask_tensor,
    )

    scores = logits.squeeze(0).tolist()
    scored_moves = list(zip(legal_moves, scores))
    scored_moves.sort(key=lambda pair: pair[1], reverse=True)

    return scored_moves


def evaluate_material(board):
    """Return `white_material - black_material`, standard piece values,
    king=0. Pure material count -- does not itself check `is_game_over()`;
    callers (`negamax`) are responsible for handling checkmate/draw/stalemate
    as special cases before falling back to this."""
    total = 0.0

    for piece_type, value in PIECE_VALUES.items():
        total += value * len(board.pieces(piece_type, chess.WHITE))
        total -= value * len(board.pieces(piece_type, chess.BLACK))

    return total


def negamax(board, depth, alpha, beta):
    """Classical alpha-beta negamax over `board.legal_moves`, no neural-net
    calls anywhere in this function.

    Returns a score from the perspective of `board.turn` -- the side about
    to move AT THIS NODE. A positive score is good for whoever is to move
    here, regardless of color.
    """
    if board.is_checkmate():
        # The side to move here IS checkmated -- this node is as bad as
        # possible for them. Depth is subtracted so a mate found sooner
        # (larger remaining depth at the time it's detected) is scored more
        # negatively than a mate found deeper, which, after the caller's
        # negation up the tree, makes the search prefer faster mates.
        return -MATE_SCORE - depth

    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.can_claim_draw()
    ):
        return 0.0

    if depth == 0:
        material_diff = evaluate_material(board)
        return material_diff if board.turn == chess.WHITE else -material_diff

    value = -float("inf")

    for move in board.legal_moves:
        board.push(move)
        score = -negamax(board, depth - 1, -beta, -alpha)
        board.pop()

        if score > value:
            value = score

        alpha = max(alpha, value)

        if alpha >= beta:
            break

    return value


def select_move(model, board, device, top_k=10, search_depth=2):
    """Pick the agent's move for `board` (which must NOT already be
    game-over -- callers must check `board.is_game_over()` first and not
    call this when it's true).

    `search_depth` is the number of plies negamax searches *below* the root
    move: the root candidate itself (ply 1) is chosen from the model's
    top-`top_k` shortlist with no search needed to play it; `negamax` then
    looks `search_depth` plies further (opponent's reply, our follow-up,
    ... ), so with the default `search_depth=2` the agent effectively looks
    3 plies ahead in total (its own candidate move + 2 more).
    """
    scored_moves = score_legal_moves(model, board, device)

    if not scored_moves:
        raise ValueError("select_move called on a position with no legal moves")

    shortlist = scored_moves[:top_k]

    best_move = None
    best_value = -float("inf")

    # Shortlist is already sorted by descending NN score, so iterating it
    # in order and only replacing best_move on a STRICT improvement means
    # ties in search value are broken in favor of the model's own
    # preference (a deliberate style-preserving tiebreak, not arbitrary).
    for move, _nn_score in shortlist:
        board.push(move)
        # `negamax` returns the value from the perspective of the side to
        # move at the resulting position, i.e. the opponent. Negate it to
        # get the value from the original side-to-move's (our) perspective.
        value = -negamax(board, search_depth, -float("inf"), float("inf"))
        board.pop()

        if value > best_value:
            best_value = value
            best_move = move

    return best_move
