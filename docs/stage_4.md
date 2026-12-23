# Stage 4: ranking

**Result: the ranker puts better items at the top for known users.** Their Recall@10
rises from 1.92% to 2.35%. It does not help new users, so they keep retrieval's order.

All numbers here come from running the code on Musical_Instruments, on the
**validation** split. The test split has not been scored.

## Run it

First build the examples for validation (0) and seven past dates. Each date takes
about 2 to 3 minutes:

```powershell
foreach ($back in 0, 365, 455, 545, 635, 730, 820, 910) { .venv\Scripts\python.exe src\features.py Musical_Instruments --back $back }
```

Then train and score the ranker, which takes about 2 minutes:

```powershell
.venv\Scripts\python.exe src\ranker.py Musical_Instruments
```

- `src/features.py` builds candidates, clues and answers for one date.
- `src/ranker.py` trains the ranker and prints the scores.
- The examples and model are saved under `data/`, which stays out of Git.

## How it works

1. **Retrieval** gives each user 100 candidates: the two-tower and item-to-item mix
   from stage 3.
2. **Clues** describe each candidate, the user, and how well they match.
3. **The ranker** scores the 100 candidates, and we sort by that score.

The ranker is LightGBM, which adds up many small decision trees. It learns from
pairs: of these two candidates, which one did the user go on to like?

| Type | Clues |
|---|---|
| Item | Likes in the last 7, 30, 90 and 365 days, whether it is rising, number of reviews, average rating, age |
| User | Number of reviews, average rating given, days since last review |
| Match | Past items from the same store, item-to-item score, two-tower score, place in retrieval's list |

**Learning from the past.** To get examples with answers, we go back to seven dates
between 365 and 910 days before validation. For each one, we build everything using
only earlier data, then look at what people liked in the following year.

## Results

Brackets show the 95% range. Recall@100 can't change, because the ranker only
reorders the same 100 items.

Known users, known items (40,686 users):

| Order | Recall@10 | NDCG@10 |
|---|---|---|
| Popular (90 days) | 1.16% [1.07, 1.27] | 0.51% [0.47, 0.56] |
| Two-tower score only | 1.89% [1.77, 2.01] | 1.04% [0.97, 1.11] |
| Retrieval order | 1.92% [1.80, 2.04] | 1.06% [0.99, 1.13] |
| Ranker, item clues only | 1.49% [1.38, 1.60] | 0.76% [0.71, 0.82] |
| **Ranker** | **2.35% [2.21, 2.48]** | **1.29% [1.21, 1.37]** |

| Ranker compared with | Recall@10 | NDCG@10 |
|---|---|---|
| Retrieval order | +0.43 points [0.33, 0.53] | +0.23 points [0.17, 0.29] |
| Popular (90 days) | +1.18 points [1.06, 1.31] | +0.77 points [0.70, 0.85] |

All 168,591 users:

| Order | Recall@10 | Recall@100 | NDCG@10 |
|---|---|---|---|
| Popular (90 days) | 2.07% | 9.62% | 1.07% |
| Retrieval order | 2.19% | 10.35% | 1.16% |
| **Ranker** | **2.29%** | 10.35% | **1.22%** |

## What we learned

- **Personal clues are essential.** With item clues alone, the ranker is worse than
  retrieval's order for known users.
- **It uses many clues.** Retrieval's place counts for 21.6% of the total
  improvement, likes in the last year 15.1%, and item age 10.6%. This shows what the
  model used, not what causes people to like an item.
- **New users are still better off with popularity in the top 10:** 2.90% against
  2.80% for retrieval's order. For Recall@100, retrieval is better: 13.27% against
  12.84%.

## What went wrong first

The first ranker made things worse. Recall@10 for all users was 1.42%, against 2.19%
for retrieval's order, and it stopped after one tree.

**The cause.** On any date, all new users share the same 100 candidates. Four past
dates gave only four such lists, repeated thousands of times, so the ranker learned
about those particular products.

**How we checked.** We trained on three past dates and tested on the fourth, in turn.
Validation was not used for this.

| Trained and tested on | Change in NDCG@10 against retrieval's order |
|---|---|
| Known users | +0.047 on average, and better on every date |
| New users | Below zero on average, at every size we tried |

These changes cover only users with a correct candidate, so they are much larger than
the changes in the validation tables.

**A second problem.** The first four dates were 90 days apart, but their answers cover
about a year, so one review could be an answer on several dates. That makes a held-out
date look easier than it is, including in the table above. The dates that now choose
the number of trees share no answers.

We investigated because the validation score was poor, so validation did influence
the design.

## Key decisions

| Decision | Why | Alternatives |
|---|---|---|
| Rank known users only | Past dates give too few different lists for new users. | One ranker for everyone, which made things worse. |
| A new two-tower model for each past date | The final model already knows what happened after those dates. | Reusing it is faster but leaks the answers into the clues. |
| Fixed training steps for past two-tower models | Stopping at the best score would mean looking at that date's answers. | Early stopping may give better models but would leak. |
| Learn only from users with a correct candidate | Otherwise every order is equally wrong, so there is nothing to learn. | Keeping them is slower and adds no information. |
| Score every validation user | Dropping users with no correct candidate would make scores look better. | Scoring only users we can help. |
| LightGBM | Fast on a laptop, handles blanks, and shows which clues it used. | A neural network needs more tuning. A linear model is simpler but misses combinations. |
| Learn from order, not from yes or no | We care about what comes first in one user's list. | Predicting the chance of a like also works, but optimises something slightly different. |

## Leakage checks

- Every clue is calculated from reviews before its date.
- The code refuses a past date whose answers would overlap with validation.
- A test changes everything after a past date and confirms that the item clues and
  the shared candidate list stay the same.
- Another test compares the clues with counts worked out by hand.
- No snapshot table is used, so the 2023 average ratings and prices stay out.

## Limits

- Retrieval used one random start. We have not checked how much the gain changes with
  another.
- We have now looked at validation many times across stages 2 to 4, so these scores
  are probably slightly optimistic. Stage 5 uses the test split once to check.
- Clues are fixed at the cut-off. A real shop would update them often.
- The ranker has not been trained on All_Beauty, where only 213 known users have a
  correct item among the 100 most popular.

## Checks

There are 69 tests, and all of them passed. Training and scoring the ranker twice gave
identical output, and checksums confirm that the raw files have not changed.

## Questions to test yourself

1. Recall@100 is exactly the same before and after ranking, but Recall@10 goes up. Why?
2. We trained a new two-tower model for every past date. What would go wrong if we used
   the final one, and would the ranker look better or worse than it really is?
3. The first ranker included new users and got worse. Why did thousands of new users
   teach it so little?
4. The clue "average rating" is calculated again for each date. Why can't we use the
   `average_rating` column that came with the data?
5. For new users, popularity wins on Recall@10 but retrieval wins on Recall@100. What
   would you show a new user in a real shop, and why?
