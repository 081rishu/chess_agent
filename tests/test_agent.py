import chess
import pytest
import torch

from chess_agent.engine.agent import (
    evaluate_material,
    load_model,
    negamax,
    select_move,
)

CHECKPOINT_PATH = "checkpoints/best_model.pt"
DEVICE = torch.device("cpu")


@pytest.fixture(scope="module")
def model():
    return load_model(CHECKPOINT_PATH, DEVICE)


def test_negamax_sign_convention_matches_side_to_move():
    # Same material (White up a queen) but side-to-move flipped: negamax
    # must be strongly positive when it's the side with the extra queen's
    # turn, and strongly negative when it's the other side's turn.
    board_white_to_move = chess.Board()
    board_white_to_move.remove_piece_at(chess.D8)  # remove Black's queen
    assert board_white_to_move.turn == chess.WHITE

    value_white_to_move = negamax(
        board_white_to_move, depth=0, alpha=-float("inf"), beta=float("inf")
    )
    assert value_white_to_move > 5.0

    board_black_to_move = board_white_to_move.copy()
    board_black_to_move.turn = chess.BLACK

    value_black_to_move = negamax(
        board_black_to_move, depth=0, alpha=-float("inf"), beta=float("inf")
    )
    assert value_black_to_move < -5.0

    # Symmetric magnitude: both are just +/- the material difference.
    assert value_white_to_move == pytest.approx(-value_black_to_move)
    assert value_white_to_move == pytest.approx(
        evaluate_material(board_white_to_move)
    )


def test_negamax_depth_zero_matches_material_eval_for_black_to_move():
    board = chess.Board()
    board.remove_piece_at(chess.D1)  # remove White's queen
    board.turn = chess.BLACK

    value = negamax(board, depth=0, alpha=-float("inf"), beta=float("inf"))
    # Black is up a queen and it's Black's move -> strongly positive.
    assert value > 5.0
    assert value == pytest.approx(-evaluate_material(board))


def test_negamax_finds_mate_in_one_for_white():
    # Back-rank mate: Re1-e8# is mate in 1 for White.
    board = chess.Board("6k1/5ppp/8/8/8/8/8/4R2K w - - 0 1")

    best_move, best_value = None, -float("inf")
    for move in board.legal_moves:
        board.push(move)
        value = -negamax(board, depth=1, alpha=-float("inf"), beta=float("inf"))
        board.pop()
        if value > best_value:
            best_value, best_move = value, move

    assert board.san(best_move) == "Re8#"
    board.push(best_move)
    assert board.is_checkmate()


def test_negamax_finds_mate_in_one_for_black():
    # Mirror of the White case: Re8-e1# is mate in 1 for Black.
    board = chess.Board("4r2k/8/8/8/8/8/5PPP/6K1 b - - 0 1")

    best_move, best_value = None, -float("inf")
    for move in board.legal_moves:
        board.push(move)
        value = -negamax(board, depth=1, alpha=-float("inf"), beta=float("inf"))
        board.pop()
        if value > best_value:
            best_value, best_move = value, move

    assert board.san(best_move) == "Re1#"
    board.push(best_move)
    assert board.is_checkmate()


def test_select_move_finds_mate_in_one(model):
    board = chess.Board("6k1/5ppp/8/8/8/8/8/4R2K w - - 0 1")
    move = select_move(model, board, DEVICE, top_k=10, search_depth=1)
    assert board.san(move) == "Re8#"


def test_select_move_avoids_queen_hang_blunder(model):
    # Position (found by probing the trained model's own argmax play) where
    # the NN's #1-ranked move, Qxb7, hangs the queen to Bc8xb7. A safe
    # alternative (Qe4 etc.) is within the default top_k=10 shortlist.
    fen = "r1b1kb1r/ppp2ppp/8/4n3/8/2PP1Q2/P1P2P1P/R1B1KR2 w Qkq - 1 12"
    board = chess.Board(fen)

    from chess_agent.engine.agent import score_legal_moves

    nn_top_move = score_legal_moves(model, board, DEVICE)[0][0]
    assert board.san(nn_top_move) == "Qxb7"  # confirms the NN still prefers the blunder

    chosen_move = select_move(model, board, DEVICE, top_k=10, search_depth=1)
    assert board.san(chosen_move) != "Qxb7"
