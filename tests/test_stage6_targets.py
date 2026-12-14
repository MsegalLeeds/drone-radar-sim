"""Stage 6 tests: bird and balloon models, features, classifier."""
import numpy as np
import pytest

from radar_sim.config import RadarConfig
from radar_sim import signal, processing, targets

cfg = RadarConfig()

def test_bird_ranges_match_amplitudes():
    range_fn, amps = targets.bird(20.0, 6.0, cfg)
    assert len(range_fn(0.0)) == len(amps) == 1 + 2 * 5

def test_balloon_ranges_match_amplitudes():
    range_fn, amps = targets.balloon(20.0, 6.0, cfg)
    assert len(range_fn(0.0)) == len(amps) == 1

def test_classifier_beats_chance():
    """A small dataset still trains a classifier far better than guessing (33%)."""
    from radar_sim.dataset import make_dataset
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    X, y = make_dataset(15, cfg, seed=1, n_chirps=2048)
    scores = cross_val_score(RandomForestClassifier(100, random_state=0), X, y, cv=3)
    assert scores.mean() > 0.6