"""Check that the monitor warns when it should, and stays quiet when it should."""

import datetime

from monitor import check_quality, check_service

FIRST = {"age_days": 30, "users": 5000, "recall": 0.040, "recall_high": 0.045, "new_item_share": 0.05}
HEALTH = {"trained_until": "2022-06-12"}
GOOD = {"requests": 1000, "errors": 0, "p95_milliseconds": 20.0}
TODAY = datetime.date(2022, 6, 20)


def test_first_month_is_quiet():
    assert check_quality(FIRST, FIRST) == []


def test_each_quality_problem_is_reported():
    assert check_quality({**FIRST, "age_days": 60}, FIRST) == ["models are old"]
    assert check_quality({**FIRST, "recall_high": 0.031}, FIRST) == ["recall has dropped"]
    assert check_quality({**FIRST, "new_item_share": 0.16}, FIRST) == ["many new items"]


def test_uncertain_drop_does_not_warn():
    # Recall looks lower, but the top of its range is still above the limit of 0.032.
    assert check_quality({**FIRST, "recall": 0.030, "recall_high": 0.034}, FIRST) == []


def test_small_months_are_not_judged():
    small = {**FIRST, "users": 50, "recall_high": 0.0}
    assert check_quality(small, FIRST) == ["too few users to judge quality"]


def test_service_checks():
    assert check_service(HEALTH, GOOD, TODAY) == []
    assert check_service(HEALTH, {**GOOD, "requests": 0, "p95_milliseconds": None}, TODAY) == []
    assert check_service(HEALTH, GOOD, datetime.date(2022, 8, 1)) == ["models are 50 days old"]
    assert check_service(HEALTH, {**GOOD, "errors": 20}, TODAY) == ["20 of 1000 requests failed"]
    assert "slow answers" in check_service(HEALTH, {**GOOD, "p95_milliseconds": 500.0}, TODAY)[0]
