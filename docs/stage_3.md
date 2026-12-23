# Stage 3: two-tower retrieval

**Result: the two-tower model did not beat 30-day popularity on All_Beauty.** All
numbers here come from running the code on the **validation** split. The test split
has not been scored.

## Run it

Train one setting (about 1 to 4 minutes on a laptop, no GPU needed):

```powershell
.venv\Scripts\python.exe src\train_two_tower.py All_Beauty --text --days 30
```

Compare the trained models with popularity:

```powershell
.venv\Scripts\python.exe src\train_two_tower.py All_Beauty --report
```

- `src/two_tower.py` holds the data preparation, model, loss and recommendations.
- `src/train_two_tower.py` trains, picks the best settings and prints the report.
- Trained models are saved in `data/models`, which stays out of Git.

The report needs at least one `--text` model and one without it, both with seed 0.
The tables below used every setting listed under "Training settings".

## How it works

- **Item tower:** turns the title words, store and item ID into 64 numbers.
- **User tower:** starts everyone at one learned "new user" point, then moves them
  using the average of up to 10 items they liked before.
- **Score:** multiply the two lists of numbers and add them up. A higher score is a
  better match.
- **Training:** for each liked review, the user should score that item above the
  other items in the batch.

## Training settings

Recall@100 for all users, recommending training items only:

| Learns from the last | IDs only | Titles, stores and IDs |
|---|---|---|
| **30 days** | **9.46%** | **9.25%** |
| 90 days | 9.22% | 9.20% |
| 365 days | 8.03% | 8.00% |
| All history | 4.81% | 4.67% |

Training starts from random numbers, so we repeated the two chosen settings:

| 30-day model | Seed 0 | Seed 1 | Seed 2 | Average |
|---|---|---|---|---|
| IDs only | 9.46% | 9.57% | 9.42% | 9.48% |
| Titles, stores and IDs | 9.25% | 9.40% | 9.55% | 9.40% |

All six are below popularity, at 9.78%. The gap between the two kinds of model is
no bigger than the change from one seed to another, so we can't say titles help or
hurt overall.

## Results

These use seed 0. Brackets show the 95% range. "Full" means new items can be
recommended too, from the whole catalogue of 112,590 items.

| Model | Recall@10 | Recall@100 | Recall@100 minus popularity |
|---|---|---|---|
| **Popular (30 days)** | **3.06%** | **9.78% [9.51, 10.07]** | |
| Two-tower, IDs only | 2.96% | 9.46% [9.18, 9.75] | -0.32 [-0.44, -0.20] |
| Two-tower | 2.74% | 9.25% [8.99, 9.52] | -0.53 [-0.67, -0.39] |
| Mix of two-tower and popular | 3.03% | 9.30% [9.01, 9.57] | -0.49 [-0.61, -0.37] |
| Two-tower, full | 2.74% | 9.09% [8.82, 9.36] | -0.70 [-0.84, -0.54] |
| Mix, full | 3.03% | 9.26% [8.98, 9.52] | -0.53 [-0.65, -0.42] |

Recall@100 by group:

| Group | Popular (30 days) | Two-tower | Two-tower, full | Mix |
|---|---|---|---|---|
| Known user, known item | 9.53% | 5.30% | 5.30% | 9.15% |
| New user, known item | 15.10% | 14.61% | 14.35% | 14.36% |
| Known user, new item | 0% | 0% | 0% | 0% |
| New user, new item | 0% | 0% | 0% | 0% |

## What we learned

- **For new users, the model mostly relearned popularity.** Without history, every
  new user gets the same list, so the best it can do is guess what is popular.
- **Personalising made known users worse:** 5.30% against 9.53%. A likely reason is
  that only 794 of the 7,502 training examples from the last 30 days include any
  history. We have not tested this.
- **Recent data matters more than more data.** All history gives 54 times as many
  examples but about half the score, as in stage 2.
- **Titles teach a little about new items.** When the 22,225 new items are ranked
  only against each other, Recall@100 is 0.84% [0.47, 1.28] for known users and
  1.05% [0.89, 1.23] for new users. Random would get 0.45%.
- **That is too weak to compete with popular items.** In the full catalogue, seed 0
  found no new items. Seeds 1 and 2 found 0.29% to 0.97% for known users and about
  0.2% for new users.

## The bug we fixed

In the first version, the wrong answers in each batch were only items that someone
had recently liked. The title model got worse as it trained, from 6.29% to 2.26%
over 2,000 steps in the 90-day setting.

The cause was that 87% of training items never appeared as an answer, so the model
was never told they were bad suggestions. In one check, 300 more training steps
raised the share of these items in its top 100 from 51% to 70%.

We added random catalogue items as wrong answers, called **mixed negative
sampling**. The same setting then reached 9.20%.

## Key decisions

| Decision | Why | Alternatives |
|---|---|---|
| Build users from their past items | Most users appear only once, so a learned user ID would have nothing to learn from. | User IDs work when users come back often. |
| Learn words from our own titles | No large download, and no text from after the cut-off. | A ready-made language model understands meaning better but may have seen later text. |
| Hide 20% of item IDs in training | Forces the model to use words and stores, which is all a new item has. | Never using IDs is simpler but loses what is known about each item. |
| Popularity correction in the loss | Popular items turn up more often as wrong answers, which would unfairly lower their scores. | Without it, the model leans towards less popular items. |
| Compare every item exactly | The catalogue is small enough for a laptop. | Approximate search is faster for millions of items but can miss some. |
| Stop when the score stops improving | Prevents memorising and saves time. | A fixed number of steps is simpler. |
| Repeat with three seeds | Shows how much of a score is luck. | One run is quicker but can mislead. |

## Leakage checks

- A user's history holds only items reviewed before the one being predicted.
- Word, store and ID lists come from training items only.
- A test changes everything after the cut-off and confirms that the training data
  stays the same.
- No snapshot table is used.

## Limits

- We picked settings and the stopping point on validation, so the two-tower scores
  are slightly optimistic. The model still lost with that advantage.
- We added random wrong answers after seeing validation scores.
- 30 days was the shortest window we tried.
- The full catalogue includes items that had not launched yet. A real shop would not
  have to rank those, so the "full" scores may be too low.
- This says two-tower did not help on **this** data. Musical_Instruments may have
  more returning users. We have not checked yet.

## What this means for stage 4

On this evidence, 30-day popularity is the best single source of candidates. Even
so, ranking can only reorder what retrieval finds. With these candidates, ranking
can't push recall above 9.78%.

## Checks

There are 43 tests across all three stages, and all of them passed. Training the
same setting twice gave identical scores.

## Questions to test yourself

1. Why does a two-tower model give every new user the same list, and what extra
   information could a real shop use to avoid that?
2. The first version was never shown most of the catalogue as wrong answers. Why did
   that hurt the model with titles much more than the one with only IDs?
3. We subtract the log of how often an item turns up in a batch. What would happen
   to popular items without this correction?
4. Training on all history gave 54 times as many examples but about half the score.
   Why can more data make a model worse?
5. The two-tower model lost to popularity. If you were in charge, would you launch
   it, drop it or do something else? What evidence would change your mind?
