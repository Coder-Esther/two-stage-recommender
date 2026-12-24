"""Check the service with a tiny made-up database."""

import pytest
from fastapi.testclient import TestClient

import service
from export import similar_for_items, write_database
from test_baselines import FUTURE, TRAIN, open_tiny


@pytest.fixture
def client(tmp_path, monkeypatch):
    path = tmp_path / "tiny.sqlite"
    write_database(
        path,
        about={"category": "Tiny", "trained_until": "2022-06-12"},
        items=[(name, f"Title {name}", None) for name in "abcdef"],
        popular=["a", "b", "c"],
        similar=[("d", "e", 0.5), ("d", "f", 0.4), ("b", "f", 0.3), ("b", "d", 0.9)],
        personal=[("known", ["f", "e", "a"])],
    )
    monkeypatch.setenv("RECOMMENDATIONS_DB", str(path))
    monkeypatch.setattr(service, "statistics", service.Statistics())
    return TestClient(service.app, raise_server_exceptions=False)


def ask(client, **body):
    response = client.post("/recommend", json=body)
    assert response.status_code == 200
    answer = response.json()
    return answer["source"], [item["item_id"] for item in answer["items"]]


def test_known_user_gets_their_saved_list(client):
    assert ask(client, user_id="known") == ("personal", ["f", "e", "a"])
    assert ask(client, user_id="known", count=1) == ("personal", ["f"])


def test_new_user_gets_popular_items(client):
    assert ask(client) == ("popular", ["a", "b", "c"])
    assert ask(client, user_id="stranger") == ("popular", ["a", "b", "c"])


def test_clicks_give_similar_items_then_popular_ones(client):
    # f is similar to both clicks (0.4 + 0.3), so it beats e (0.5). Clicked items are left out.
    assert ask(client, clicked_items=["d", "b"]) == ("similar to clicks", ["f", "e", "a", "c"])


def test_unknown_clicks_fall_back_to_popular_items(client):
    assert ask(client, clicked_items=["not an item"]) == ("popular", ["a", "b", "c"])


def test_text_in_a_request_is_never_run_as_sql(client):
    assert ask(client, user_id="x' OR '1'='1")[0] == "popular"
    assert ask(client, clicked_items=["d') OR 1=1 --"])[0] == "popular"


@pytest.mark.parametrize("body", [{"count": 0}, {"count": 11}, {"clicked_items": ["a"] * 21}, {"user_id": "x" * 101}])
def test_bad_requests_are_refused(client, body):
    assert client.post("/recommend", json=body).status_code == 422


def test_health_and_statistics(client):
    assert client.get("/health").json() == {"status": "ok", "category": "Tiny", "trained_until": "2022-06-12"}
    ask(client, user_id="known")
    ask(client)
    summary = client.get("/stats").json()
    assert (summary["requests"], summary["errors"]) == (2, 0)
    assert summary["sources"] == {"personal": 1, "popular": 1}
    assert summary["p95_milliseconds"] > 0


def test_missing_database_is_reported_and_counted(client, monkeypatch):
    monkeypatch.setenv("RECOMMENDATIONS_DB", "missing.sqlite")
    assert client.get("/health").status_code == 503
    assert client.post("/recommend", json={}).status_code == 503
    assert client.get("/stats").json()["errors"] == 1


def test_similar_items_match_a_hand_count(tmp_path):
    with open_tiny(tmp_path / "tiny", TRAIN + FUTURE) as con:
        # Only "friend" links x and y. x has 2 reviews and y has 1, so 1 / sqrt(2 * 1).
        assert similar_for_items(con, 1) == [("x", "y", 0.707106781), ("y", "x", 0.707106781)]
