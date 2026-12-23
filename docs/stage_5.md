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
