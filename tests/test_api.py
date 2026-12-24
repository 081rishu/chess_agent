import chess
from fastapi.testclient import TestClient

from chess_agent.api.main import app

FOOLS_MATE_MOVES = ["f2f3", "e7e5", "g2g4", "d8h4"]


def test_health_returns_ok_and_device():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["device"] in ("cuda", "cpu")


def test_move_fresh_game_returns_legal_looking_response():
    with TestClient(app) as client:
        response = client.post("/move", json={"moves": []})
        assert response.status_code == 200
        body = response.json()

        assert 4 <= len(body["move"]) <= 5
        # Should parse as a well-formed UCI move string.
        chess.Move.from_uci(body["move"])

        # fen_after should parse as a valid board.
        board = chess.Board(body["fen_after"])
        assert isinstance(board, chess.Board)

        assert body["game_over"] is False
        assert body["outcome"] is None


def test_move_with_illegal_move_in_history_returns_400():
    with TestClient(app) as client:
        # e2e4 twice in a row: the pawn already moved, so the second one
        # is illegal.
        response = client.post("/move", json={"moves": ["e2e4", "e2e4"]})
        assert response.status_code == 400
        assert "1" in response.json()["detail"] or "e2e4" in response.json()["detail"]


def test_move_with_already_checkmate_history_returns_400():
    with TestClient(app) as client:
        response = client.post("/move", json={"moves": FOOLS_MATE_MOVES})
        assert response.status_code == 400
        detail = response.json()["detail"].lower()
        assert "checkmate" in detail or "over" in detail


def test_move_top_k_out_of_range_returns_4xx():
    with TestClient(app) as client:
        response = client.post("/move", json={"moves": [], "top_k": 21})
        assert 400 <= response.status_code < 500

        response = client.post("/move", json={"moves": [], "top_k": 0})
        assert 400 <= response.status_code < 500


def test_move_depth_out_of_range_returns_4xx():
    with TestClient(app) as client:
        response = client.post("/move", json={"moves": [], "depth": 4})
        assert 400 <= response.status_code < 500

        response = client.post("/move", json={"moves": [], "depth": -1})
        assert 400 <= response.status_code < 500


def test_move_default_top_k_and_depth_match_select_move_defaults():
    with TestClient(app) as client:
        response = client.post("/move", json={"moves": [], "top_k": 10, "depth": 2})
        assert response.status_code == 200


def test_move_round_trip_self_consistency():
    """The API's own output move should itself be valid input to the API."""
    with TestClient(app) as client:
        moves = []
        response = client.post("/move", json={"moves": moves})
        assert response.status_code == 200
        first_move = response.json()["move"]

        moves = moves + [first_move]
        response = client.post("/move", json={"moves": moves})
        assert response.status_code == 200
        second_move = response.json()["move"]

        # The second move should be legal in the position reached after the
        # first -- validated implicitly by the 200 above -- and round-trip
        # again to be sure.
        moves = moves + [second_move]
        response = client.post("/move", json={"moves": moves})
        assert response.status_code == 200
