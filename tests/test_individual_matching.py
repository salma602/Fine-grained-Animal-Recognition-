"""Individual test logic (src/recognition/bird_matching.py) with a fake embedder: no TensorFlow, no weights."""
import numpy as np

from src.recognition.bird_matching import BirdMatcher, cosine_similarity


class FakeMatcher(BirdMatcher):
    """embed() reads the embedding from the first pixel values of the image."""

    def embed(self, image_bgr):
        return image_bgr[0, 0].astype(np.float32), image_bgr, 0.5


def _img(vec):
    return np.tile(np.array(vec, np.uint8), (4, 4, 1))


def test_cosine_similarity_basics():
    assert np.isclose(cosine_similarity(np.array([1, 0]), np.array([2, 0])), 1.0)
    assert np.isclose(cosine_similarity(np.array([1, 0]), np.array([0, 1])), 0.0)
    assert cosine_similarity(np.zeros(2), np.array([1, 0])) == 0.0


def test_candidates_are_ranked_and_best_match_is_returned():
    out = FakeMatcher().compare(
        ("anchor", _img([10, 0, 0])),
        [("far", _img([0, 10, 0])), ("close", _img([10, 1, 0])), ("mid", _img([10, 10, 0]))],
        threshold=0.5,
    )
    assert [r["name"] for r in out["results"]] == ["close", "mid", "far"]
    assert out["best_match"] == "close"
    assert [r["status"] for r in out["results"]] == ["Potential Match", "Potential Match", "No Match"]


def test_no_match_when_nothing_reaches_the_threshold():
    out = FakeMatcher().compare(
        ("anchor", _img([10, 0, 0])),
        [("a", _img([0, 10, 0])), ("b", _img([0, 0, 10]))],
        threshold=0.5,
    )
    assert out["best_match"] is None
    assert not any(r["is_match"] for r in out["results"])


def test_needs_at_least_one_candidate():
    try:
        FakeMatcher().compare(("anchor", _img([1, 0, 0])), [], threshold=0.5)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
