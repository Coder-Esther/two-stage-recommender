# Stage 2: baselines

Stage 2 sets the score that later models have to beat. All numbers here come from
running the code on the All_Beauty **validation** split. The test split has not
been scored.

## Run it

```powershell
.venv\Scripts\python.exe src\baselines.py All_Beauty
```

- `src/metrics.py` holds the scoring, shared by every later stage.
- `src/baselines.py` holds the four baselines.

## The task

For each validation user, recommend 100 items using only training data. An item
counts as found if the user went on to give it 4 or 5 stars. There are 41,848
users and 44,041 items to find.

| Baseline | How it picks items |
|---|---|
| Random | Any training items |
| Popular (all time) | Most 4-5 star training reviews |
| Recently popular | The same, over the last 30, 90, 180 or 365 days of training |
| Item-to-item | Items reviewed by the same people as the user's past items, then recently popular items to fill the list |

| Metric | What it tells you |
|---|---|
| Recall@10, Recall@100 | How much of what the user liked is in the first 10 or 100 |
| NDCG@10 | Like recall, but a higher position earns more |
| Coverage | How much of the catalogue is shown to at least one user |

Scores are averaged over users, so each user counts equally.

## Results: all users

Brackets show the 95% range.

| Model | Recall@10 | Recall@100 | NDCG@10 |
|---|---|---|---|
| Random | 0.01% | 0.11% [0.08, 0.14] | 0.00% |
| Popular (all time) | 1.38% [1.28, 1.50] | 4.57% [4.37, 4.77] | 0.70% |
| **Popular (30 days)** | **3.06% [2.90, 3.24]** | **9.78% [9.51, 10.07]** | **1.83%** |
| Popular (90 days) | 2.96% [2.81, 3.13] | 9.24% [8.96, 9.52] | 1.70% |
| Popular (180 days) | 2.10% [1.97, 2.24] | 8.40% [8.14, 8.68] | 1.03% |
| Popular (365 days) | 2.16% [2.02, 2.30] | 7.53% [7.27, 7.78] | 0.86% |
| Item-to-item | 3.00% [2.84, 3.17] | 9.79% [9.51, 10.08] | 1.80% |

The best possible recall for these baselines is 66.2%, because the other items
never appear in training.

## Results: by group

| Group | Users | Popular (30 days) Recall@100 | Item-to-item Recall@100 |
|---|---|---|---|
| Known user, known item | 2,114 | 9.53% [8.31, 10.72] | 9.77% [8.48, 10.99] |
| New user, known item | 25,868 | 15.10% [14.65, 15.54] | 15.10% (same list) |
| Known user, new item | 1,556 | 0% | 0% |
| New user, new item | 12,819 | 0% | 0% |

A user can be in two groups if they liked both known and new items.

## What we learned

- **Recent popularity is the one to beat.** The 30-day version finds about twice
  as much as all-time popularity. The Recall@100 difference is 5.2 points
  [4.96, 5.48].
- **Item-to-item did not help.** For known users and known items, Recall@100 is
  about the same: the difference is 0.25 points [-0.41, 0.90], which includes
  zero. Recall@10 is worse, by 1.15 points [0.58, 1.72]. Similar items pushed
  better popular items out of the top 10.
- **Popularity goes stale.** The list is fixed at the cut-off. It contained 11.3%
  of the liked items in the first 30 days of validation, and 7.8% to 8.4% in days
  120 to 210.
- **Popularity shows almost nothing.** Its top 100 covers about 0.11% of the
  90,365 training items. Item-to-item covers 14.3%.

## The scores to beat in stage 3

| Group | Recall@100 | Recall@10 |
|---|---|---|
| All users | 9.78% | 3.06% |
| Known user, known item | 9.53% | 3.08% |
| Any new item | 0% | 0% |

## Key decisions

| Decision | Why | Alternatives |
|---|---|---|
| Predict 4-5 star reviews | Recommending something the user disliked is not a success. | Any review gives more data but counts 1-star purchases as wins. |
| Count new items as misses | A real system faces them too. | Dropping them raises every score and hides the problem. |
| Pick the window by Recall@100, chosen before seeing scores | Retrieval has to find good items. Ranking puts them in order later. | Picking by whichever metric looks best afterwards. |
| Any past review counts as history | Links between items are already scarce. | Only liked items is cleaner but leaves even less data. |
| Cosine similarity | Stops very popular items looking similar to everything. | Raw counts favour popular items. A penalty for rarely seen pairs may cope better with so little data. |
| Compare models user by user | Both models see the same users, so the range of the difference is a fairer test. | Checking whether two separate ranges overlap is less sensitive. |
| Leave test alone until stage 5 | Checking it repeatedly would tune our choices to it. | Scoring test at every stage. |

## Leakage checks

- Models read only a `train` table that contains no other split.
- A test changes everything after the training cut-off and confirms that every
  recommendation stays the same.
- `load_truth` reads validation rows only.
- No snapshot table is used.

## Limits

- 30 days was the shortest window we tried, so an even shorter one might do better.
- We chose the window and report its score on the same validation split, so 9.78%
  is slightly optimistic. Stage 5 gives the fair number on test.
- We only see what people reviewed. An unreviewed recommendation counts as a miss,
  even if the user would have liked it.

## Checks

There are 33 tests across both stages, and all of them passed. Both popularity
scores also matched a separate calculation in SQL, and a second run gave the same
output.

## Questions to test yourself

1. Random recommendations cover 100% of the catalogue in their top 100, and
   popularity covers about 0.11%. Why is random still the worse recommender, and
   what problem could popularity's low coverage cause in a real shop?
2. Item-to-item and 30-day popularity have almost the same overall Recall@100.
   Which group shows whether item-to-item really helps, and why does the overall
   score hide it?
3. A user liked 2 items. Model A puts one of them in 1st place. Model B puts the
   same one in 10th place. Neither finds the other. How do Recall@10 and NDCG@10
   compare for the two models?
4. For known users and known items, the item-to-item difference in Recall@100 is
   0.25 points with a range of -0.41 to 0.90. Can we say item-to-item is better?
   What would you need to be more certain?
5. The 30-day list is fixed at the start of an eight-month validation period. How
   would a real system handle that, and how could you test the idea without leaking
   future data?
