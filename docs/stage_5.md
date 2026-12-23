# Stage 5: evaluation

## The plan, fixed before scoring the test split

This section was committed before the test split was scored, and it must not change
afterwards. The Git history shows the order.

**The final system for Musical_Instruments**

| User | What they see |
|---|---|
| Known | Two-tower and item-to-item candidates, put in order by the ranker |
| New | The 90-day popular list |

**Settings,** all chosen on validation in stages 2 to 4:

- Popular list: last 90 days.
- Item-to-item: at least 5 shared reviewers.
- Two-tower: titles, stores and IDs, last 90 days, 400 training steps.
- Ranker: the settings, clues and past dates in `src/ranker.py`.
- Every model is retrained on all data before the test split starts (12 June 2022).
- Three random starts: seeds 0, 1 and 2. Each one gets its own two-tower models and
  its own ranker. Seed 0 is used for the main tables.

**The main questions**

1. Does the final system beat popularity on Recall@10, for all users?
2. Does the ranker beat retrieval's order on Recall@10, for known users and known
   items?
3. Does retrieval beat popularity on Recall@100, for all users?

**The rule.** The answer is yes only if the whole 95% range of the difference is above
zero for **all three** seeds. Otherwise the answer is no.

**Only to explain the result, not to change it:** scores by group, by number of past
reviews and by time since training, the cost of not retraining for a year, and how
much of the catalogue is shown.

**All_Beauty** is scored with popularity (30 days), item-to-item (at least 2 shared
reviewers) and two-tower (30 days, 100 steps). We expect popularity and item-to-item
to do better than two-tower there, as they did on validation.

**What validation said** (seed 0), to compare with test later:

| Question | Difference on validation, in points |
|---|---|
| 1 | +0.274 [0.244, 0.307] |
| 2 | +0.426 [0.325, 0.531] |
| 3 | +0.731 [0.665, 0.801] |

**Known differences between the splits.** Test lasts 457 days and validation 362.
Reviews also thin out at the end of the data, probably because the latest ones had
not all been collected. So we compare models with each other on test, and do not
expect test and validation scores to match exactly.

---

# Results

Everything below was written after scoring the test split. The plan above has not
been edited.

## Run it

Build the examples for the test date. This took about 35 minutes for all three seeds,
running two at a time:

```powershell
foreach ($seed in 0, 1, 2) { foreach ($back in 0, 365, 455, 545, 635, 730, 820, 910) { .venv\Scripts\python.exe src\features.py Musical_Instruments --exam test --seed $seed --back $back } }
```

```powershell
.venv\Scripts\python.exe src\features.py Musical_Instruments --exam old
```

Then score. The first command also needs the ranker saved by stage 4:

```powershell
.venv\Scripts\python.exe src\evaluate.py Musical_Instruments --exam test
```

```powershell
.venv\Scripts\python.exe src\evaluate.py All_Beauty --exam test
```

## The main questions: yes to all three

Differences on Musical_Instruments, in points, with the 95% range:

| Question | Seed 0 | Seed 1 | Seed 2 | Answer |
|---|---|---|---|---|
| 1. Final system beats popularity (Recall@10, all users) | +0.27 [0.23, 0.30] | +0.25 [0.23, 0.29] | +0.24 [0.20, 0.27] | **Yes** |
| 2. Ranker beats retrieval's order (Recall@10, known user and item) | +0.69 [0.57, 0.82] | +0.49 [0.37, 0.61] | +0.42 [0.30, 0.53] | **Yes** |
| 3. Retrieval beats popularity (Recall@100, all users) | +0.13 [0.07, 0.20] | +0.41 [0.35, 0.48] | +0.42 [0.35, 0.49] | **Yes** |

The gains for questions 1 and 2 held up from validation. For question 3 the gain is
smaller: 0.13 to 0.42 points on test, against 0.73 on validation.

## Scores on test (seed 0)

All 160,481 users:

| | Recall@10 | Recall@100 | NDCG@10 |
|---|---|---|---|
| Popular (90 days) | 2.29% [2.22, 2.36] | 9.03% [8.89, 9.17] | 1.23% [1.19, 1.28] |
| Retrieval's order | 2.32% [2.25, 2.40] | 9.16% [9.03, 9.29] | 1.39% [1.34, 1.44] |
| Ranker for known users, retrieval for new | 2.47% [2.39, 2.54] | 9.16% [9.03, 9.29] | **1.48% [1.44, 1.53]** |
| **Final system** | **2.55% [2.47, 2.63]** | 9.14% [9.00, 9.28] | 1.40% [1.36, 1.44] |

Known users, known items (35,633 users):

| | Recall@10 | Recall@100 | NDCG@10 |
|---|---|---|---|
| Popular (90 days) | 1.07% [0.97, 1.16] | 7.29% [7.03, 7.53] | 0.52% [0.47, 0.57] |
| Retrieval's order | 1.65% [1.53, 1.77] | 7.85% [7.58, 8.10] | 0.87% [0.81, 0.94] |
| **Final system** | **2.34% [2.21, 2.49]** | 7.85% [7.58, 8.10] | **1.30% [1.22, 1.39]** |

## What explains the result

These use seed 0 and were not used to change anything.

**More history helps, compared with popularity** (Recall@10):

| Past reviews | Users | Popular | Final system | Difference in points |
|---|---|---|---|---|
| 0 | 119,192 | 2.77% | 2.77% | 0 (same list) |
| 1 | 16,690 | 1.23% | 2.00% | +0.77 [0.55, 0.97] |
| 2 to 4 | 14,056 | 0.82% | 1.94% | +1.13 [0.91, 1.34] |
| 5 to 9 | 5,925 | 0.54% | 1.84% | +1.30 [0.98, 1.61] |
| 10 or more | 4,618 | 0.36% | 1.77% | +1.41 [1.07, 1.77] |

The gap grows because popularity gets worse for active users, not because the final
system gets better. About 74% of users have no history, so their list is the same as
popularity, and the gain across all users is small.

**The gain fades with time** (Recall@10):

| Days since training | Popular | Final system | Difference in points |
|---|---|---|---|
| 0 to 89 | 2.90% | 3.31% | +0.41 [0.33, 0.49] |
| 90 to 179 | 1.74% | 2.08% | +0.34 [0.27, 0.41] |
| 180 to 269 | 2.07% | 2.33% | +0.26 [0.20, 0.32] |
| 270 to 359 | 1.90% | 2.10% | +0.20 [0.14, 0.27] |
| 360 or more | 1.72% | 1.82% | +0.10 [0.04, 0.17] |

**Retraining matters more than the model** (Recall@10, all users):

| | Trained a year earlier | Retrained | Difference in points |
|---|---|---|---|
| Popular | 1.50% | 2.29% | +0.78 [0.71, 0.86] |
| Final system | 1.65% | 2.55% | +0.90 [0.83, 0.98] |

A freshly made popular list (2.29%) beats the final system left alone for a year
(1.65%).

**Variety:** the final system shows 1.5% of the catalogue in its top 10 lists, and
popularity shows 0.007%.

## What did not go as expected

- **The new-user choice is mixed.** We chose popularity for new users because of
  Recall@10, and it does win there: 3.49% against 3.33%. But on NDCG@10 retrieval's
  order is better, 2.03% against 1.89%. Retrieval finds slightly less, but puts it
  higher up. We keep the choice made in the plan, because changing it now would be
  tuning on test.
- **One lucky run on All_Beauty.** We expected popularity to beat two-tower. It does
  on Recall@100 for all three seeds. On Recall@10 seed 2 beats popularity by 1.00
  points, while seeds 0 and 1 do not. With only one seed, we could have reached the
  wrong conclusion.
- **The rankers differ in size:** 156, 16 and 13 trees. All three beat retrieval's
  order, but the size depends on the random start.

All_Beauty on test (43,674 users):

| | Recall@10 | Recall@100 |
|---|---|---|
| Popular (30 days) | 2.39% [2.25, 2.53] | 11.39% [11.09, 11.70] |
| Item-to-item | 2.40% [2.25, 2.54] | 11.40% [11.10, 11.71] |
| Two-tower, seed 0 | 2.19% [2.06, 2.32] | 10.44% [10.16, 10.73] |
| Two-tower, seed 1 | 2.34% [2.20, 2.48] | 10.60% [10.31, 10.88] |
| Two-tower, seed 2 | 3.40% [3.22, 3.56] | 10.75% [10.45, 11.05] |

## Conclusions

1. Personalising works on Musical_Instruments, for users with at least one review.
2. On All_Beauty, where few people come back, a popular list is the sensible choice.
3. Retrain often. An old model loses more than a simple model does.
4. New items are still not solved. The final system never recommends an item that has
   no reviews.

## Key decisions

| Decision | Why | Alternatives |
|---|---|---|
| Commit the plan before scoring | Shows that the questions were not chosen to fit the answers. | Deciding afterwards makes it easy to report only good news. |
| Score test once | Repeated looks would turn test into another validation split. | Cross-validation reuses data but mixes past and future here. |
| Retrain before testing | A real shop would use its latest data. | Testing the old models is simpler, but mostly measures age. |
| Three seeds, all must agree | One run can be lucky, as All_Beauty showed. | More seeds would be better but take longer. |
| Popularity as the opponent | It is simple, cheap and hard to beat. | Random is too easy to beat. |

## Limits

- We only see reviews, not views or purchases. A good recommendation that nobody
  reviewed counts as a miss.
- These scores show what people chose without our recommendations. Only a live test
  could show whether the recommendations change what people do.
- Lists are fixed for the whole test period. A real system would refresh them.
- The 95% ranges cover luck in which users we saw, not luck in training. The three
  seeds cover training luck only roughly.

**The test split is now used up.** Any later change to the models needs new data, or a
clear note that test has already been seen.

## Checks

There are 75 tests, and all of them passed. Checksums confirm that the raw files have
not changed.

## Questions to test yourself

1. Why did we commit the plan before scoring test, instead of just promising not to
   change it?
2. Seed 2 on All_Beauty beat popularity on Recall@10. Why don't we say two-tower wins
   there?
3. The final system gains 1.41 points for users with 10 or more reviews, but only
   0.27 points across all users. Why is the overall gain so much smaller?
4. A fresh popular list beat a year-old version of our best system. If you ran the
   shop, what would you do with that information?
5. After seeing test, we found that retrieval's order gives new users a better
   NDCG@10. Why shouldn't we switch now and report the higher score?
