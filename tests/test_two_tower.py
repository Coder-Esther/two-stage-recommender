"""Check the two-tower code on tiny made-up data where we know the answers."""

import pytest
import torch

import baselines
from test_baselines import FUTURE, OTHER_FUTURE, TRAIN, open_tiny
from two_tower import Catalogue, TwoTower, batch_loss, mix, recommend, split_words, train_step

@pytest.fixture
def con(tmp_path):
    with open_tiny(tmp_path / "tiny", TRAIN + FUTURE) as connection:
        yield connection


def test_split_words():
    assert split_words("Aloe-Vera Gel, 8oz") == ["aloe", "vera", "gel", "8oz"]
    assert split_words(None) == []


def test_history_holds_only_earlier_items(con):
    catalogue = Catalogue(con)
    examples = {
        (catalogue.items[target], tuple(catalogue.items[i] for i in history if i >= 0))
        for target, history in zip(catalogue.targets.tolist(), catalogue.histories.tolist())
    }
    # "friend" liked x on day 11 and y on day 12.
    assert ("y", ("x",)) in examples
    assert ("x", ()) in examples
    assert ("x", ("y",)) not in examples


def test_item_without_a_liked_review_has_no_id(con):
    catalogue = Catalogue(con)
    assert catalogue.ids[catalogue.position["disliked"]] == 0
    assert catalogue.ids[catalogue.position["old"]] > 0


def test_changing_the_future_does_not_change_the_training_data(tmp_path):
    results = []
    for name, future in (("a", FUTURE), ("b", OTHER_FUTURE)):
        with open_tiny(tmp_path / name, TRAIN + future) as con:
            catalogue = Catalogue(con)
            results.append((
                catalogue.items, catalogue.known, catalogue.word_index, catalogue.store_index, catalogue.liked,
                catalogue.targets.tolist(), catalogue.histories.tolist(), catalogue.ids.tolist(),
            ))
    assert results[0] == results[1]


def test_loss_ignores_another_user_who_liked_the_same_item():
    vectors = torch.tensor([[9.0, 0.0], [9.0, 0.0], [0.0, 9.0]])
    # Users 0 and 1 like the same item. If it counted as a wrong answer for the other
    # user, the loss would be large.
    loss = batch_loss(vectors, vectors, torch.tensor([0, 0, 1]), torch.tensor([2.0, 1.0]))
    assert loss.item() < 0.01


def test_loss_correction_matches_the_formula():
    # With equal scores, only the correction is left: popular items are lowered more.
    loss = batch_loss(torch.zeros(2, 4), torch.zeros(2, 4), torch.tensor([0, 1]), torch.tensor([3.0, 1.0]))
    chance = torch.tensor([1 / 3, 1 / 1])
    expected = -torch.log(chance / chance.sum()).mean()
    assert loss.item() == pytest.approx(expected.item())


def test_random_wrong_answers_count_in_the_loss():
    # The user prefers a random item (position 1) to their own (position 0).
    user, items = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0], [9.0, 0.0]])
    loss = batch_loss(user, items, torch.tensor([0, 1]), torch.tensor([1.0, 1.0]))
    assert loss.item() > 5


def test_new_users_get_popular_items_and_seen_items_are_removed(con):
    torch.manual_seed(0)
    catalogue = Catalogue(con)
    model = TwoTower(catalogue, use_text=True)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(200):
        train_step(model, optimiser, catalogue, 32)
    history = baselines.load_history(con, ["fresh", "known"])
    result = recommend(model, catalogue, history, 3)
    # Only first place is checked. With so few titles no word is common enough to
    # learn, so items without an ID all look the same to the model.
    assert result["fresh"][0] == "old"
    assert "x" not in result["known"]


def test_pool_controls_which_items_can_be_recommended(tmp_path):
    with open_tiny(tmp_path / "tiny", TRAIN + FUTURE, extra_items=["launched_later"]) as con:
        catalogue = Catalogue(con)
        model = TwoTower(catalogue, use_text=True)
        history = {"fresh": set()}
        assert recommend(model, catalogue, history, 99, "new")["fresh"] == ["launched_later"]
        assert "launched_later" not in recommend(model, catalogue, history, 99, "known")["fresh"]
        assert "launched_later" in recommend(model, catalogue, history, 99, "all")["fresh"]


def test_mix_takes_turns_and_skips_repeats():
    assert mix({"u": ["a", "b", "c"]}, {"u": ["b", "d", "e"]}, 4) == {"u": ["a", "b", "d", "c"]}
