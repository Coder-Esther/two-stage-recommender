# Stage 6: service, Docker and monitoring

## What we built

| File | What it does |
|---|---|
| `src/export.py` | The overnight job. Works out the top 10 for every known user and saves them. |
| `src/service.py` | The web service. Looks up the saved answer and returns it. |
| `src/monitor.py` | Warns when the models or the service need attention. |
| `Dockerfile` | Packs the service so that it runs the same way on any computer. |

It serves the models tested in stage 5, trained on data up to 12 June 2022.

| Who is asking | What they get | `source` in the answer |
|---|---|---|
| Known user | Their saved list from the ranker | `personal` |
| New user | The 90-day popular list | `popular` |
| New user who clicked on items | Items similar to the clicks, then popular ones | `similar to clicks` |

The clicks part is **not tested offline**, because our data has no clicks. A known user
always gets their saved list, even if they send clicks.

## Run it

First follow stages 1, 4 and 5, which build the files this stage needs. Then save the
recommendations. This took 47 minutes on this laptop, for 1,602,861 users:

```powershell
.venv\Scripts\python.exe src\export.py Musical_Instruments
```

Start the service, then open <http://127.0.0.1:8000/docs> to try it. Press Ctrl+C to
stop it:

```powershell
.venv\Scripts\python.exe -m uvicorn service:app --app-dir src --host 127.0.0.1
```

Or run it in Docker, with Docker Desktop open:

```powershell
docker build -t instrument-recommender .
```

```powershell
docker run --rm -p 127.0.0.1:8000:8000 -v "${PWD}/data/serving:/data:ro" instrument-recommender
```

While it runs, check it from a second terminal. `--today` pretends it is another date:

```powershell
.venv\Scripts\python.exe src\monitor.py live --today 2022-06-20
```

Replay the test period:

```powershell
.venv\Scripts\python.exe src\monitor.py replay
```

## Is it serving the right thing?

- All 41,289 known users in the test split get exactly the top 10 that stage 5 scored.
- The replay over the whole test period gives Recall@10 of 2.554% for 160,481 users,
  the same as stage 5.
- 2,000 requests to the running service all returned the saved list, both on the laptop
  and in Docker.

## How fast is it?

Each test sent 2,000 requests, 8 at a time, on this laptop. The times include sending
the request and reading the answer. They are single runs, so treat them as rough.

| | Typical time | 95% took at most |
|---|---|---|
| Straight on the laptop | 19 ms | 32 ms |
| Docker, file in a Windows folder | 115 ms | 203 ms |
| Docker, file in Docker's own storage | 30 ms | 79 ms |

**The monitor found a real problem.** The first Docker version typically took 195 ms,
and the monitor warned about slow answers. The first guess, slow Windows folders, was
wrong: Docker's own storage was just as slow. Timing each step showed that threads were
waiting for each other. Answering requests in turn fixed that, and only then did the
storage make a difference. With the Windows folder the time is still close to the
monitor's limit of 200 ms.

The Docker image is 221 MB. It holds no recommendations and no machine learning
libraries.

## What would the monitor have told us?

The replay pretends that the test period is live traffic. The limits were chosen before
the replay ran and were not changed afterwards.

| Days since training | Recall@10 | Popular list | New users | New items | Warnings |
|---|---|---|---|---|---|
| 30 | 3.65% [3.32, 3.97] | 3.34% | 60.8% | 7.5% | none |
| 60 | 3.14% [2.85, 3.40] | 2.60% | 63.6% | 10.8% | old |
| 90 | 3.00% [2.73, 3.27] | 2.52% | 65.2% | 14.4% | old |
| 120 | 2.04% [1.83, 2.26] | 1.71% | 66.3% | 17.6% | old, recall dropped, many new items |
| 180 | 2.09% [1.88, 2.30] | 1.69% | 69.6% | 28.9% | old, recall dropped, many new items |
| 360 | 1.64% [1.31, 1.96] | 1.53% | 84.9% | 28.9% | old, recall dropped, many new items |

"New items" is the share of liked items that had no reviews when the models were
trained. The models can never recommend those. After four months it was already 17.6%.

The age warning came two months before the drop in recall was certain. That is useful,
because recall can only be measured after people have written their reviews. The
sensible plan here is to **retrain every month** and use the recall warning as a safety
net.

Part of the drop may come from the seasons or from who was shopping, because the popular
list dropped too. The popular list was also frozen, so this replay cannot tell those
causes apart.

## Key decisions

| Decision | Why | Alternatives |
|---|---|---|
| Work out the answers in advance | The service stays small, fast and simple. | Live scoring reacts to new reviews at once, but needs the models and all clues running. |
| Save them in one SQLite file | Comes with Python and finds one user quickly. | Redis is faster but is another program to run. DuckDB suits big summaries better than single lookups. |
| Build a new file, then swap it in | A failed export never leaves a half-finished file. | Writing over the old file is simpler but risky. |
| Keep recommendations outside the image | They hold user IDs, and can change without a rebuild. | Copying them in makes one package, but it could be published by mistake. |
| Send the user ID in the request body | Addresses are often written to logs. | A GET address is more usual for reading data. |
| Answer requests in turn | Lookups are too short to be worth threads. | Threads help when each request waits a long time. |
| Watch age, recall, new items, errors and speed | Each one catches a different problem. | Prometheus and Grafana do this for real companies, with charts and alerts. |

## Limits

- **For your own computer only.** There is no login, no encryption and no limit on
  requests. Anyone who can reach it could ask for any user's list. Don't put it online
  like this.
- New reviews change nothing until the next export.
- The statistics start again from zero when the service restarts.
- On Windows, stop the service before running the export, because Windows may refuse to
  replace a file that is in use.
- Nothing runs by itself yet. A real system would schedule the export and the monitor.
- Real quality needs a live A/B test. The replay only knows what people reviewed.

## Checks

All 92 tests passed. The service was changed once after that, to fix the speed, and the
17 service and monitor tests were run again and passed. Checksums confirm that the raw
files have not changed.

## Questions to test yourself

1. Why do we work out the recommendations overnight instead of when a user asks? Name
   one thing we lose by doing this.
2. Why is the recommendations file kept outside the Docker image?
3. The age warning came before the recall warning. Why can't we rely on recall alone to
   tell us when to retrain?
4. The first guess about why Docker was slow was wrong. How did we find that out, and
   what does it teach about fixing slow programs?
5. Your friend wants to put this service on the internet tonight. What would you tell
   them is missing?
