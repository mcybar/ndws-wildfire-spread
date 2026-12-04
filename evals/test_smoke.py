"""Data-free regression checks for the metric and fire-group splitter."""
import numpy as np
import pytest

from helpers import keras_pr_auc_ref
from scripts.audit_leakage import validation_halves
from scripts.p6_final import keras_pr_auc
from src import utils


@pytest.mark.parametrize('kind', ['random', 'ties', 'perfect', 'no_positive', 'unknown'])
def test_keras_pr_auc_matches_reference(kind):
    rng = np.random.default_rng(42)
    p = rng.random((4, 16, 16)).astype(np.float32)
    y = rng.choice([-1, 0, 1], p=[0.1, 0.7, 0.2], size=p.shape).astype(np.int8)
    if kind == 'ties':
        p = np.round(p * 4) / 4
    elif kind == 'perfect':
        p = (y == 1).astype(np.float32)
    elif kind == 'no_positive':
        y[y == 1] = 0
    elif kind == 'unknown':
        y[:] = -1
    assert keras_pr_auc(p, y) == pytest.approx(keras_pr_auc_ref(p, y), abs=1e-12)


def test_splitter_preserves_groups_and_partition():
    groups = np.repeat(np.arange(20), np.arange(1, 21))
    halves = validation_halves(groups, seed=7)
    assert halves == validation_halves(groups, seed=7)
    search, confirm = (np.asarray(halves[k]) for k in ('val_search', 'val_confirm'))
    assert not set(search) & set(confirm)
    assert sorted(np.concatenate([search, confirm]).tolist()) == list(range(len(groups)))
    assert not set(groups[search]) & set(groups[confirm])
    assert abs(len(search) - len(confirm)) <= 20


def test_git_sha_without_checkout(tmp_path, monkeypatch, capfd):
    """A source archive outside Git still records usable provenance."""
    source = tmp_path/'source'/'src'/'utils.py'
    source.parent.mkdir(parents=True)
    source.touch()
    monkeypatch.setattr(utils, '__file__', str(source))
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path))
    assert utils.git_sha() == 'unknown'
    assert capfd.readouterr().err == ''


def test_git_sha_without_git(monkeypatch):
    def missing_git(*args, **kwargs):
        raise FileNotFoundError('git')
    monkeypatch.setattr(utils.subprocess, 'check_output', missing_git)
    assert utils.git_sha() == 'unknown'
