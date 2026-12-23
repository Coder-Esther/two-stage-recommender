# Stage 1: DuckDB pipeline and warehouse

Stage 1 turns the raw All_Beauty files into one database that every later stage
reads. All numbers here come from running the code on All_Beauty.

## Run it

Build the warehouse:

```powershell
.venv\Scripts\python.exe src\pipeline.py All_Beauty
```

Run every test:

```powershell
.venv\Scripts\python.exe -m pytest
```

## How it fits together

```
data/raw/*.jsonl  ->  staging  ->  clean  ->  warehouse
                      as loaded    one row    tables that later
                                   per pair   stages read
```

All three layers are schemas inside `data/warehouse/all_beauty.duckdb`.
`src/pipeline.py` runs the files in `sql/` in number order.

| Table in `warehouse` | One row per | Rows |
|---|---|---|
| `fact_interactions` | user and item | 693,929 |
| `dim_users` | user | 631,986 |
| `dim_items` | item | 112,590 |
| `split_cutoffs` | dataset | 1 |
| `snapshot_items` (leaky) | item | 112,590 |
| `snapshot_reviews` (leaky) | user and item | 693,929 |

Cleaning removed 7,599 of the 701,528 raw reviews. Each was an extra review of
an item by a user who had already reviewed it.

## The splits

"Known" means already seen in the training split.

| Split | From | To | Rows | Known user | Known item | Both known |
|---|---|---|---|---|---|---|
| train | 2000-11-01 | 2021-05-24 | 555,143 | 555,143 | 555,143 | 555,143 |
| val | 2021-05-24 | 2022-01-26 | 69,393 | 6,896 | 43,038 | 3,393 |
| test | 2022-01-26 | 2023-09-09 | 69,393 | 4,576 | 31,512 | 1,598 |

Two splits can share a calendar date because each cut-off falls partway through
a day. The tests compare exact times and confirm there is no overlap.

What this means for later stages:

- About 2% of test rows have both a known user and a known item. A model that
  only knows user and item IDs can't personalise for the rest.
- More than half of test rows are for items that never appear in training. A
  popularity baseline can't recommend those at all.
- We should report known and new users separately. One overall score would mostly
  describe new users.
- 1,598 rows is a small sample, so small differences between models on that group
  may be noise.

## Key decisions

| Decision | Why | Alternatives |
|---|---|---|
| DuckDB | Runs inside Python with no server, and can spill to disk when RAM runs out. | pandas is familiar but holds everything in RAM. PostgreSQL needs a server and is built for many small updates. Spark is made for clusters. |
| Three layers | When a number looks wrong, you can see which step caused it. | One large query is shorter but harder to debug. |
| Write the schema by hand | A value of the wrong type stops the build. | Auto-detection is less typing but could choose different types for another category. |
| Use `parent_asin` as the item | Groups the colours and sizes of one product, and matches the metadata. | `asin` is more precise but spreads the few interactions over more items. |
| Keep the earliest repeat review | That is when the user first interacted with the item. | Keeping the latest gives their final opinion but moves the interaction later in time. |
| Two global cut-off dates | Every training row is earlier than every validation and test row. | Leave-one-out tests more users but can train on events later than the test ones. A random split mixes past and future. |
| Keep rare users and items | Later stages can filter using training counts only. | Filtering here is smaller and faster, but full-history counts would use the future. |
| Keep every rating | Stage 2 can choose what counts as a positive. | Keeping only 4 and 5 stars now would throw away the negative signal. |
| Build to a temporary file, then rename | A failed run leaves the last good warehouse in place. | Updating in place is faster but can leave a half-built database. |

## Leakage checks

| Risk | What we did |
|---|---|
| Training on later events | Global cut-offs. A test checks that the splits don't overlap. |
| `average_rating`, `rating_number` | Include reviews from after the split, so they are only in `snapshot_items`. |
| `price` | A single value from collection time, so it is only in `snapshot_items`. |
| `Is Discontinued By Manufacturer` | Found inside `details` for 39,527 items. Moved to `snapshot_items`. |
| `Best Sellers Rank` | Not in All_Beauty. Handled the same way in case another category has it. |
| `helpful_vote` | Votes arrive after the review, so it is only in `snapshot_reviews`. |
| Rating and review text | Only exist after the interaction. Rating is a label, not a feature. Text stays in `clean.reviews`. |

Risks that remain, which the code can't prevent:

- `dim_users` and `dim_items` cover all dates. Models must build their lists of
  users and items from the training split.
- `first_seen_at` and `first_split` are for filtering and reporting. For anything
  first seen after training, they come from the future.
- Titles, features and descriptions are also from collection time. We accept this
  because they mostly describe the product itself, but we can't prove that they
  never changed.

## Tests

There were 22 tests at the end of this stage, and all of them passed on All_Beauty.

- `test_small.py` checks the logic on tiny made-up data with known answers.
- `test_warehouse.py` checks keys, missing values, row counts, splits and leakage
  in the real warehouse.
- `test_rebuild.py` rebuilds from raw and checks that every table is identical.

SHA-256 checksums from before and after the build also matched, so the raw files
were not changed.

## Musical_Instruments

We ran the same pipeline on the second dataset before stage 4.

| | All_Beauty | Musical_Instruments |
|---|---|---|
| Interactions | 693,929 | 2,975,551 |
| Users | 631,986 | 1,762,679 |
| Items | 112,590 | 213,593 |
| Users with 2 or more items | 7% | 25% |

| Split | From | Rows | Known user | Known item | Both known |
|---|---|---|---|---|---|
| train | 1999-08-26 | 2,380,440 | 2,380,440 | 2,380,440 | 2,380,440 |
| val | 2021-06-15 | 297,555 | 98,396 | 250,335 | 82,397 |
| test | 2022-06-12 | 297,556 | 76,681 | 189,274 | 50,100 |

What was different:

- **Text prices.** 38 prices were text: "—" (no price) or "from 70.61" (the lowest
  price of several variants). The strict schema stopped the build, so we found them.
  The pipeline now converts exactly those two forms, and anything else still fails.
- **`Best Sellers Rank`** appears on 105,215 items here. It was already set up to
  move to `snapshot_items`.

The warehouse tests now run on both datasets.

## Questions to test yourself

1. A user reviewed item A in 2019 and item B in 2023. Another user reviewed item B
   in 2022. How could leave-one-out leak information here, and why does a global
   cut-off prevent it?
2. `average_rating` looks like a useful ranking feature. Why is it unsafe here,
   and how would you build a safe version from `fact_interactions`?
3. Suppose we had removed every item with fewer than 5 reviews before splitting.
   What would leak, and would our test scores look better or worse than they should?
4. The clean step sorts by `timestamp` and then by several other columns. What
   could go wrong if it sorted by `timestamp` alone, and which test might catch it?
5. Only 1,598 of 69,393 test rows have both a known user and a known item. How
   should that change the way we compare a popularity baseline with a two-tower
   model?
