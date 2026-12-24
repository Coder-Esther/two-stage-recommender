"""The recommendation service. It only looks answers up: src/export.py did the work.

Usage: .venv\\Scripts\\python.exe -m uvicorn service:app --app-dir src --host 127.0.0.1

Then open http://127.0.0.1:8000/docs to try it.
"""

import os
import sqlite3
import time
from collections import Counter, deque
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

DEFAULT_DATABASE = Path(__file__).resolve().parents[1] / "data" / "serving" / "musical_instruments.sqlite"
MAX_ITEMS = 10  # the export saves 10 for each user

app = FastAPI(title="Musical instrument recommendations")


class Statistics:
    """Counts since the service started, for src/monitor.py to read.

    No user IDs are kept. No lock is needed, because requests take turns.
    """

    def __init__(self):
        self.sources = Counter()
        self.errors = 0
        self.requests = 0
        self.milliseconds = deque(maxlen=10_000)  # the latest only, so memory stays small

    def add_request(self, milliseconds, failed):
        self.requests += 1
        self.errors += failed
        self.milliseconds.append(milliseconds)

    def add_source(self, source):
        self.sources[source] += 1

    def summary(self):
        times = sorted(self.milliseconds)
        slow = times[min(int(len(times) * 0.95), len(times) - 1)] if times else None
        return {
            "requests": self.requests,
            "errors": self.errors,
            "sources": dict(self.sources),
            "p95_milliseconds": slow,  # 95% of requests were at least this fast
        }


statistics = Statistics()


def open_database():
    path = Path(os.environ.get("RECOMMENDATIONS_DB", DEFAULT_DATABASE))
    if not path.exists():
        raise HTTPException(503, "Recommendations are missing. Run src/export.py first.")
    # Read-only, so a bug here can never damage the file. "immutable" skips file locks,
    # which is safe because the export replaces the file and never edits it.
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


class RecommendationRequest(BaseModel):
    user_id: str | None = Field(None, max_length=100, description="Leave empty for a visitor")
    clicked_items: list[str] = Field([], max_length=20, description="Items a new user has looked at")
    count: int = Field(MAX_ITEMS, ge=1, le=MAX_ITEMS)


class Item(BaseModel):
    item_id: str
    title: str | None
    store: str | None


class RecommendationResponse(BaseModel):
    source: str  # "personal", "similar to clicks" or "popular"
    trained_until: str
    items: list[Item]


def similar_to(db, clicked):
    """Items most similar to the clicked ones. Similar to several clicks counts more."""
    marks = ",".join("?" * len(clicked))
    rows = db.execute(
        f"SELECT other FROM similar WHERE item_id IN ({marks}) GROUP BY other ORDER BY sum(score) DESC, other",
        clicked,
    )
    return [row["other"] for row in rows if row["other"] not in clicked]


def choose_items(db, user_id, clicked, count):
    """Which list to show, and where it came from."""
    popular = [row["item_id"] for row in db.execute("SELECT item_id FROM popular ORDER BY place")]
    if user_id:
        saved = db.execute("SELECT items FROM personal WHERE user_id = ?", [user_id]).fetchone()
        if saved:
            return "personal", saved["items"].split(",")[:count]
    # Not tested offline: our data has reviews but no clicks.
    similar = similar_to(db, clicked) if clicked else []
    if similar:
        fill = [item for item in popular if item not in similar and item not in clicked]
        return "similar to clicks", (similar + fill)[:count]
    return "popular", [item for item in popular if item not in clicked][:count]


@app.middleware("http")
async def measure(request: Request, call_next):
    if request.url.path != "/recommend":  # health checks would hide slow answers
        return await call_next(request)
    started = time.perf_counter()
    failed = True  # stays true if the code below raises
    try:
        response = await call_next(request)
        failed = response.status_code >= 500
        return response
    finally:
        statistics.add_request((time.perf_counter() - started) * 1000, failed)


# POST, not GET: a GET would put the user ID in the address, and so in server logs.
# "async" makes FastAPI answer requests one after another. Without it, each request gets
# a thread, and in Docker the threads slowed each other down: a lookup is so short that
# waiting for a turn took longer than the work.
@app.post("/recommend")
async def recommend(request: RecommendationRequest) -> RecommendationResponse:
    with open_database() as db:
        source, chosen = choose_items(db, request.user_id, request.clicked_items, request.count)
        marks = ",".join("?" * len(chosen))
        details = {
            row["item_id"]: Item(**row)
            for row in db.execute(f"SELECT item_id, title, store FROM items WHERE item_id IN ({marks})", chosen)
        }
        trained_until = db.execute("SELECT value FROM about WHERE name = 'trained_until'").fetchone()["value"]
    statistics.add_source(source)
    return RecommendationResponse(
        source=source, trained_until=trained_until, items=[details[item] for item in chosen]
    )


@app.get("/health")
async def health():
    """Is the service ready, and how old are its models?"""
    with open_database() as db:
        about = {row["name"]: row["value"] for row in db.execute("SELECT name, value FROM about")}
    return {"status": "ok", **about}


@app.get("/stats")
async def stats():
    return statistics.summary()
