# Stage 2: baselines

Stage 2 sets the score that later models have to beat. All numbers here come from
running the code on the **validation** split. The test split has not been scored.
Results are for All_Beauty unless a section says Musical_Instruments.

**Correction:** the first version of this document said item-to-item did not help.
That test was unfair, as explained under "The item-to-item mistake".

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
| Item-to-item | Items that share enough reviewers with the user's past items, then recently popular items to fill the list |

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
| Item-to-item | 3.08% [2.91, 3.24] | 9.80% [9.51, 10.07] | 1.84% |

The best possible recall for these baselines is 66.2%, because the other items
never appear in training.

## Results: by group

| Group | Users | Popular (30 days) Recall@100 | Item-to-item Recall@100 |
|---|---|---|---|
| Known user, known item | 2,114 | 9.53% [8.31, 10.72] | 9.71% [8.40, 11.00] |
| New user, known item | 25,868 | 15.10% [14.65, 15.54] | 15.10% (same list) |
| Known user, new item | 1,556 | 0% | 0% |
| New user, new item | 12,819 | 0% | 0% |

A user can be in two groups if they liked both known and new items.

## What we learned

- **Recent popularity is the one to beat.** The 30-day version finds about twice
  as much as all-time popularity. The Recall@100 difference is 5.2 points
  [4.96, 5.48].
- **Item-to-item may help a little.** For known users and known items, Recall@10 is
  0.30 points better [0.01, 0.61]. Recall@100 is too close to call: 0.18 points
  [-0.19, 0.53]. Only 912 of 3,448 known users get any suggestions from it.
- **Popularity goes stale.** The list is fixed at the cut-off. It contained 11.3%
  of the liked items in the first 30 days of validation, and 7.8% to 8.4% in days
  120 to 210.
- **Popularity shows almost nothing.** Its top 100 covers about 0.11% of the
  90,365 training items.

## The item-to-item mistake

The first version treated two items as similar even if they shared only one
reviewer. That is often a coincidence, and cosine similarity gives two rarely
reviewed items a very high score for it. Requiring more shared reviewers fixed it.

Known users and known items:

| Shared reviewers needed | All_Beauty Recall@10 | All_Beauty Recall@100 | Musical_Instruments Recall@10 | Musical_Instruments Recall@100 |
|---|---|---|---|---|
| 1 (first version) | 1.92% | 9.77% | 0.32% | 2.48% |
| 2 | **3.38%** | **9.71%** | 1.28% | 6.89% |
| 3 | 3.21% | 9.65% | 1.52% | 7.52% |
| 5 | 3.15% | 9.60% | **1.57%** | **7.61%** |
| 10 | 3.08% | 9.53% | 1.48% | 7.41% |
| Popularity, to compare | 3.08% | 9.53% | 1.16% | 7.02% |

We chose from 2, 3, 5 and 10 by Recall@100. On All_Beauty, 1 has a slightly higher
Recall@100, but the gap is far smaller than the uncertainty and its Recall@10 is
much worse.

The lesson: when a baseline looks surprisingly bad, check it before believing it.

## Musical_Instruments

Validation has 168,591 users and 223,992 items to find.

| Model | Recall@10 | Recall@100 | Known user and item, Recall@100 |
|---|---|---|---|
| Random | 0.01% | 0.05% | 0.06% |
| Popular (all time) | 0.97% | 5.83% | 5.10% |
| Popular (30 days) | 1.83% | 9.54% | 6.83% |
| **Popular (90 days)** | 2.07% [2.01, 2.14] | 9.62% [9.48, 9.76] | 7.02% [6.78, 7.25] |
| Popular (180 days) | 1.61% | 8.88% | 6.26% |
| Popular (365 days) | 1.50% | 8.90% | 6.53% |
| **Item-to-item** | 2.17% [2.10, 2.23] | 9.75% [9.61, 9.89] | 7.61% [7.37, 7.86] |

- **Personalising works here.** For known users and known items, item-to-item beats
  popularity by 0.58 points [0.42, 0.74] on Recall@100.
- The best window is 90 days here, not 30.
- The best possible recall without new items is 84.8%.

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
| Cosine similarity, with a minimum number of shared reviewers | Cosine stops very popular items looking similar to everything. The minimum removes coincidences. | Raw counts favour popular items. Cosine alone favours rare ones. |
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

There were 33 tests at the end of this stage, and all of them passed. Both popularity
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
   0.18 points with a range of -0.19 to 0.53. Can we say item-to-item is better?
   What would you need to be more certain?
5. The 30-day list is fixed at the start of an eight-month validation period. How
   would a real system handle that, and how could you test the idea without leaking
   future data?
