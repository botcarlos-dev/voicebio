import numpy as np
from voicebio.metrics import compute_eer, metrics_at


def test_perfect_separation_gives_zero_eer():
    scores = [0.9, 0.8, 0.85, 0.1, 0.2, 0.05]
    labels = [1, 1, 1, 0, 0, 0]
    eer, _ = compute_eer(scores, labels)
    assert eer == 0.0


def test_metrics_at_threshold():
    scores = [0.9, 0.4, 0.6, 0.1]
    labels = [1, 1, 0, 0]
    m = metrics_at(scores, labels, 0.5)
    assert m["FAR"] == 0.5 and m["FRR"] == 0.5 and m["accuracy"] == 0.5


def test_random_scores_eer_near_half():
    rng = np.random.default_rng(0)
    s = rng.random(4000)
    l = rng.integers(0, 2, 4000)
    eer, _ = compute_eer(s, l)
    assert 0.4 < eer < 0.6
