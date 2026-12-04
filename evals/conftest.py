"""Shared fixtures and portable test selections."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import N_SPLIT, ROOT, data_path, make_tiles  # noqa: E402  (also puts ROOT on sys.path)

# Integration modules consume converted labels, probability maps or checkpoints.
# Keep the static firewall and lazy-import checks runnable in a source-only clone.
DATA_FREE_P6 = {
    'test_e00_final_lists_and_lazy_import', 'test_e00_no_test_access',
    'test_e40_static_only_the_scorer_can_read_test_labels',
    'test_e40_legacy_static_check_with_the_scorer_allowed',
    'test_e40_sealed_root_refuses', 'test_e40_external_data_uses_repo_authorization',
    'test_e40_no_environment_variable_for_paths',
    'test_auxiliary_allpix_refuses_sealed_data', 'test_auxiliary_allpix_external_data_uses_repo_authorization',
    'test_e45_one_unseal_line_after_a_freeze_entry',
}
SMOKE_MODULES = {'test_e_metrics', 'test_e_warp', 'test_smoke'}
SMOKE_TESTS = {
    'test_build_forward_budget', 'test_make_tables_refuses_test_without_unseal',
    'test_unseal_gate_uses_selected_repo_root', 'test_make_tables_external_data_uses_repo_authorization',
    'test_e40_sealed_root_refuses', 'test_e40_external_data_uses_repo_authorization',
    'test_auxiliary_allpix_refuses_sealed_data', 'test_auxiliary_allpix_external_data_uses_repo_authorization',
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        mod = item.module.__name__.rsplit('.', 1)[-1]
        name = item.originalname
        integration = (
            'real_data' in item.fixturenames
            or mod == 'test_e_figures'
            or (mod.startswith('test_p6_') and mod != 'test_p6_report' and name not in DATA_FREE_P6)
        )
        if integration:
            item.add_marker(pytest.mark.real_data)
            item.add_marker(pytest.mark.slow)
        if (
            not integration
            and not item.get_closest_marker('real_data')
            and (mod in SMOKE_MODULES or name in SMOKE_TESTS)
        ):
            item.add_marker(pytest.mark.smoke)


@pytest.fixture(autouse=True)
def optional_artifacts(request):
    if request.node.get_closest_marker('real_data'):
        missing = [str(data_path(s).relative_to(ROOT)) for s in N_SPLIT if not data_path(s).exists()]
        mod = request.module.__name__.rsplit('.', 1)[-1]
        paths = []
        if mod.startswith('test_p6_'):
            paths += ['data/splits', 'runs', 'climb/runs']
        if mod == 'test_p6_conn':
            paths += ['conn/data', 'conn/runs']
        if mod in {'test_e_baselines', 'test_e_figures'}:
            paths += ['runs']
        if mod == 'test_e_audit':
            paths += ['data/splits']
        missing += [p for p in paths if not (ROOT / p).exists()]
        if missing:
            pytest.skip(f'real-data artifacts absent: {", ".join(missing)}')
    if request.module.__name__.rsplit('.', 1)[-1] == 'test_p6_report':
        import os
        paper = os.environ.get('NDWS_PAPER')
        if not paper or not (Path(paper) / 'main.tex').exists():
            pytest.skip('set NDWS_PAPER to a paper directory containing main.tex')


@pytest.fixture(scope='session')
def real_data():
    """paths of the converted splits; skips the test when any npz is missing"""
    missing = [s for s in N_SPLIT if not data_path(s).exists()]
    if missing:
        pytest.skip(f'real data absent: {[str(data_path(s)) for s in missing]}')
    return {s: data_path(s) for s in N_SPLIT}


@pytest.fixture(scope='session')
def val_xy(real_data):
    with np.load(real_data['val']) as d:
        return d['x'], d['y']


@pytest.fixture
def tiles():
    """factory for synthetic tiles: tiles(n, th=..., vs=..., prev=..., y=..., seed=...) -> (x, y)"""
    return make_tiles


@pytest.fixture(scope='session')
def root():
    return ROOT


@pytest.fixture(scope='session')
def p6val(real_data):
    """val in the frames of docs/DECISIONS.md §2 with the halves and fire groups (helpers.Val)"""
    from helpers import Val
    return Val()


@pytest.fixture(scope='session')
def p6conn(real_data):
    """the same val tiles with the spotting-filtered labels of conn/data"""
    from helpers import Val, artifact
    return Val(artifact(ROOT / 'conn' / 'data' / 'ndws_val.npz'))


@pytest.fixture(scope='session')
def p6rules(request, real_data):
    """the two logistic rules of Table 3, fit by the eval on train (coefficients kept in the pytest cache)"""
    from helpers import fit_rules
    return fit_rules(getattr(request.config, 'cache', None))
