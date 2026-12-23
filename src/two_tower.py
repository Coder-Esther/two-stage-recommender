"""The two-tower model and the data it learns from."""

import re
from collections import Counter, defaultdict
from itertools import zip_longest

import numpy as np
import torch
from torch import nn

# The number of threads changes the order in which numbers are added, and so the
# rounding and the trained model. Fixing it means everyone gets the same results.
torch.set_num_threads(2)

MAX_WORDS = 30  # long titles repeat themselves, so later words add little
MAX_HISTORY = 10
MIN_WORD_ITEMS = 5  # a word on fewer items is too rare to learn from
MIN_STORE_ITEMS = 2
SIZE = 64  # how many numbers describe each user and item
HIDE_ID = 0.2  # how often training hides an item's ID


def split_words(title):
    return re.findall(r"[a-z0-9]+", (title or "").lower())


class Catalogue:
    """Every item as numbers. In each column, 0 means unknown.

    Training items come first, so `known` also marks where the new items start.
    """

    def __init__(self, con, days=None):
        rows = con.execute("""
            SELECT item_id, title, store, item_id IN (SELECT item_id FROM train) AS known
            FROM warehouse.dim_items
            ORDER BY known DESC, item_id
        """).fetchall()
        self.items = [row[0] for row in rows]
        self.position = {item: i for i, item in enumerate(self.items)}
        self.known = sum(row[3] for row in rows)
        titles = [split_words(row[1]) for row in rows]
        stores = [(row[2] or "").strip().lower() for row in rows]

        # Only training items decide which words and stores exist. Using new items
        # would tell the model about products from after the cut-off.
        word_items = Counter(word for words in titles[:self.known] for word in set(words))
        store_items = Counter(store for store in stores[:self.known] if store)
        self.word_index = self._index(word_items, MIN_WORD_ITEMS)
        self.store_index = self._index(store_items, MIN_STORE_ITEMS)

        words = np.zeros((len(rows), MAX_WORDS), dtype=np.int64)
        for i, title in enumerate(titles):
            found = [self.word_index[word] for word in title if word in self.word_index][:MAX_WORDS]
            words[i, :len(found)] = found
        self.words = torch.from_numpy(words)
        self.stores = torch.tensor([self.store_index.get(store, 0) for store in stores])

        self.targets, self.histories = self._examples(con, days)
        self.counts = torch.bincount(self.targets, minlength=len(rows))
        # An item that is never a training answer would keep a random ID vector, which
        # is just noise. It shares ID 0 instead, like an item we have never seen.
        has_id = self.counts > 0
        self.ids = torch.where(has_id, has_id.cumsum(0), 0)

    @staticmethod
    def _index(counts, minimum):
        kept = sorted(name for name, count in counts.items() if count >= minimum)
        return {name: i for i, name in enumerate(kept, start=1)}

    def _examples(self, con, days):
        """One example per liked review: the item, and what the user liked before it."""
        rows = con.execute("""
            SELECT user_id, item_id, reviewed_at,
                   $days IS NULL OR reviewed_at >= moment - to_days($days::INTEGER)
            FROM train, cutoff
            WHERE rating >= 4
            ORDER BY user_id, reviewed_at, item_id
        """, {"days": days}).fetchall()
        targets, histories = [], []
        liked = defaultdict(list)
        for user, item, time, recent in rows:
            if recent:
                # "<" keeps reviews made at the same moment out of each other's history.
                earlier = [self.position[i] for i, when in liked[user] if when < time]
                targets.append(self.position[item])
                histories.append(earlier)
            liked[user].append((item, time))
        self.liked = {user: [self.position[i] for i, _ in past] for user, past in liked.items()}
        return torch.tensor(targets), pad_histories(histories)


def pad_histories(histories):
    """The latest MAX_HISTORY items of each user in a table. -1 marks an empty place."""
    table = np.full((len(histories), MAX_HISTORY), -1, dtype=np.int64)
    for row, history in enumerate(histories):
        latest = history[-MAX_HISTORY:]
        table[row, :len(latest)] = latest
    return torch.from_numpy(table)


class TwoTower(nn.Module):
    def __init__(self, catalogue, use_text):
        super().__init__()
        self.use_text = use_text
        self.item_ids = nn.Embedding(int(catalogue.ids.max()) + 1, SIZE)
        parts = 1
        if use_text:
            # The bag averages the word vectors of a title and skips the padding.
            self.words = nn.EmbeddingBag(len(catalogue.word_index) + 1, SIZE, mode="mean", padding_idx=0)
            self.stores = nn.Embedding(len(catalogue.store_index) + 1, SIZE)
            parts = 3
        self.item_layers = nn.Sequential(nn.Linear(parts * SIZE, 128), nn.ReLU(), nn.Linear(128, SIZE))
        self.new_user = nn.Parameter(torch.randn(SIZE) * 0.1)
        self.user_layers = nn.Sequential(nn.Linear(SIZE, SIZE), nn.ReLU(), nn.Linear(SIZE, SIZE))

    def item_tower(self, catalogue, positions):
        ids = catalogue.ids[positions]
        if self.training:
            # Hiding some IDs forces the model to learn from words and stores, which
            # is all it will have for a new item.
            ids = torch.where(torch.rand(len(ids)) < HIDE_ID, 0, ids)
        parts = [self.item_ids(ids)]
        if self.use_text:
            parts += [self.words(catalogue.words[positions]), self.stores(catalogue.stores[positions])]
        return self.item_layers(torch.cat(parts, dim=1))

    def user_tower(self, catalogue, histories):
        """Everyone starts as a new user, and their history moves them from there.

        Most users have no history, so this lets known users share what the model
        learned from everyone else.
        """
        users = self.new_user.expand(len(histories), SIZE)
        filled = histories >= 0
        known = filled.any(dim=1)
        if not known.any():
            return users
        filled = filled[known]
        # Run the item tower once per past item, then average them for each user.
        vectors = torch.zeros(*filled.shape, SIZE)
        vectors[filled] = self.item_tower(catalogue, histories[known][filled])
        average = vectors.sum(dim=1) / filled.sum(dim=1, keepdim=True)
        return users.index_add(0, known.nonzero().squeeze(1), self.user_layers(average))


def batch_loss(user_vectors, item_vectors, shown, expected):
    """Each user should score their own item above every other item in the batch.

    shown: item positions. The first ones are the users' own items, in order, and
    the rest are random wrong answers.
    expected: how often each item in the catalogue turns up in an average batch.
    """
    users = len(user_vectors)
    scores = user_vectors @ item_vectors.T
    # Popular items turn up in more batches, so they get used as wrong answers more
    # often. Subtracting the log of how often cancels the unfair penalty.
    scores = scores - torch.log(expected[shown])
    # The same item can appear twice. It is not a wrong answer for a user who liked it.
    same = shown[:users, None] == shown[None, :]
    same.fill_diagonal_(False)
    scores = scores.masked_fill(same, float("-inf"))
    return nn.functional.cross_entropy(scores, torch.arange(users))


def train_step(model, optimiser, catalogue, batch_size):
    """One update from liked reviews, with as many random items as wrong answers."""
    model.train()
    batch = torch.randint(len(catalogue.targets), (batch_size,))
    # Most training items have no recent like, so they never appear as an answer.
    # Without random ones, nothing stops the model scoring those items highly.
    random_items = torch.randint(catalogue.known, (batch_size,))
    shown = torch.cat([catalogue.targets[batch], random_items])
    expected = batch_size * (catalogue.counts / catalogue.counts.sum() + 1 / catalogue.known)
    loss = batch_loss(
        model.user_tower(catalogue, catalogue.histories[batch]),
        model.item_tower(catalogue, shown),
        shown,
        expected,
    )
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    return loss.item()


@torch.no_grad()
def recommend(model, catalogue, history, length, pool="known"):
    """The best `length` items for each user, leaving out the ones they have reviewed.

    pool: which items may be recommended. "known" is training items, "new" is items
    never seen in training, and "all" is both.
    """
    model.eval()
    first = catalogue.known if pool == "new" else 0
    last = catalogue.known if pool == "known" else len(catalogue.items)
    item_vectors = model.item_tower(catalogue, torch.arange(first, last))

    def best_items(users):
        vectors = model.user_tower(catalogue, pad_histories([catalogue.liked.get(u, []) for u in users]))
        scores = vectors @ item_vectors.T
        if pool != "new":  # nobody has reviewed a new item yet
            for row, user in enumerate(users):
                seen = [catalogue.position[item] for item in history[user]]
                scores[row, seen] = float("-inf")
        top = scores.topk(min(length, last - first), dim=1).indices.tolist()
        return [[catalogue.items[first + i] for i in row] for row in top]

    recommendations = {}
    known_users = [user for user, seen in history.items() if seen]
    for start in range(0, len(known_users), 512):  # small groups keep memory low
        users = known_users[start:start + 512]
        recommendations.update(zip(users, best_items(users)))
    # New users all look the same to the model, so one list serves every one of them.
    new_users = [user for user, seen in history.items() if not seen]
    if new_users:
        shared = best_items(new_users[:1])[0]
        recommendations.update((user, shared) for user in new_users)
    return recommendations


def mix(first, second, length):
    """Take turns between two lists, skipping repeats."""
    mixed = {}
    for user in first:
        turns = (item for pair in zip_longest(first[user], second[user]) for item in pair if item is not None)
        mixed[user] = list(dict.fromkeys(turns))[:length]
    return mixed
