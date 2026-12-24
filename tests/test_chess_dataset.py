import chess

from chess_agent.training.chess_dataset import ChessDataset


def test_encode_board_shape():
    board = chess.Board()
    planes = ChessDataset.encode_board(board)
    assert tuple(planes.shape) == (18, 8, 8)


def test_side_to_move_plane():
    board = chess.Board()
    planes = ChessDataset.encode_board(board)
    assert bool((planes[12] == 1.0).all())  # white to move at start

    board.push_san("e4")
    planes_after = ChessDataset.encode_board(board)
    assert bool((planes_after[12] == 0.0).all())  # black to move now


def test_piece_planes_match_starting_position():
    board = chess.Board()
    planes = ChessDataset.encode_board(board)

    # Channel = color_offset (0 white / 6 black) + piece_type - 1.
    white_pawns, black_pawns = planes[0], planes[6]
    assert white_pawns.sum().item() == 8
    assert black_pawns.sum().item() == 8

    expected_counts = {
        0: 8,  # white pawn
        1: 2,  # white knight
        2: 2,  # white bishop
        3: 2,  # white rook
        4: 1,  # white queen
        5: 1,  # white king
        6: 8,  # black pawn
        7: 2,  # black knight
        8: 2,  # black bishop
        9: 2,  # black rook
        10: 1,  # black queen
        11: 1,  # black king
    }

    for channel, count in expected_counts.items():
        assert planes[channel].sum().item() == count

    total_pieces = sum(planes[c].sum().item() for c in range(12))
    assert total_pieces == 32
