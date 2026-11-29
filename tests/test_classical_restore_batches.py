"""Regression coverage for writes through noncontiguous state slices."""
from unittest.mock import patch

import numpy as np
import pytest

from tools.paper2_baseline_suite import classical_suite


@pytest.mark.parametrize('parents,mechanisms', [(1, 1), (3, 1), (3, 3)])
@pytest.mark.parametrize('method', ['max_tf', 'max_tf_isrj1', 'gmm_omp', 'bcs_oracle'])
def test_classical_restore_preserves_every_parent_and_state(parents, mechanisms, method):
    shape = (parents, 4, mechanisms, 2, 16)
    real = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    states = (real + 1j * (real + 1)).astype(np.complex64)
    jammer = np.zeros((parents, mechanisms, 2, 16), dtype=np.complex64)
    with (
        patch('paper2.baselines_1103.run_max_tf', lambda value: value.copy()),
        patch('paper2.baselines_1103.run_gmm_omp', lambda value: value.copy()),
        patch.object(classical_suite, 'run_max_tf_isrj1', lambda value: value.copy()),
        patch('paper2.baselines_1103.run_bcs_oracle', lambda value, jammer: (value.copy(), {})),
    ):
        actual = classical_suite.restore(method, states, jammer)
    np.testing.assert_array_equal(actual, states)
