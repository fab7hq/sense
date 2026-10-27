"""Tests for decision/train/base.py: which public pairs the decision base learns from."""
from decision.train.base import COMMERCIAL_TASKS, commercial_rows


def test_only_commercially_usable_sources_are_kept():
    rows = [
        {"text": "a", "hypothesis": "b", "labels": 0, "task_name": name}
        for name in ("mnli", "fevernli", "mixtral_small_zeroshot", "massive", "banking77", "anli", "imdb", "agnews", "wanli", "lingnli")
    ]
    kept = [r["task_name"] for r in commercial_rows(rows)]
    assert kept == ["mnli", "fevernli", "massive", "banking77"]


def test_no_model_written_source_is_listed():
    assert not any(name.startswith("mixtral") for name in COMMERCIAL_TASKS)


def test_no_non_commercial_or_unknown_licence_source_is_listed():
    excluded = {"anli", "wanli", "lingnli", "imdb", "agnews", "yelpreviews", "trueteacher", "empathetic", "emotiondair",
                "financialphrasebank", "yahootopics", "appreviews", "emocontext", "capsotu"}
    assert not COMMERCIAL_TASKS & excluded


def test_length_batches_cover_every_pair_once_and_group_similar_lengths():
    import random
    from decision.train.base import length_batches
    rows = [{"text": "w " * n, "hypothesis": "h", "labels": 0, "task_name": "mnli"} for n in range(1000)]
    batches = length_batches(rows, 32, random.Random(0))
    seen = [id(r) for b in batches for r in b]
    assert sorted(seen) == sorted(id(r) for r in rows) and all(len(b) <= 32 for b in batches)
    spread = max(max(len(r["text"]) for r in b) - min(len(r["text"]) for r in b) for b in batches)
    assert spread < 2 * 100  # random batches of 32 from 1000 lengths would span most of the range
