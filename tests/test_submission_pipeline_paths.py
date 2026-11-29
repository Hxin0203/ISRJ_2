"""Check the normal post-training handoff without dispatching GPU work."""
from unittest.mock import patch
import json

import numpy as np
import pytest

from tools import submission_critical_pipeline as pipeline
from tools import submission_hybrid_evaluate as evaluation
from tools import submission_hybrid_train as training
from tools.submission_critical_eval import cells
from tools import submission_critical_summary as summary


def test_study_evaluation_reads_the_registered_training_directory():
    class FirstReadReached(Exception):
        pass

    with (
        patch.object(evaluation, 'require_visible_gpu', return_value={}),
        patch.object(evaluation, 'configure_precision'),
        patch.object(evaluation, 'read', side_effect=FirstReadReached) as read,
    ):
        with pytest.raises(FirstReadReached):
            evaluation.evaluate('stage1_only')
    read.assert_called_once_with(training.BASE / 'stage1_only/seed_17/TRAINING_COMPLETE.json')


def test_study_completion_receipts_match_the_evaluation_output_directory():
    for task in pipeline.jobs():
        if task['id'].startswith('eval_'):
            variant = task['command'][-1]
            assert pipeline.ROOT / task['receipt'] == evaluation.BASE / 'ablations' / variant / 'DONE.json'


def test_original_width_page_has_the_requested_energy_definition_and_points():
    records = cells('reference_widths')
    assert len(records) == 55
    assert {row['M'] for row in records} == {2}
    assert {row['jsr'] for row in records} == {20}
    assert {row['definition'] for row in records} == {'energy'}
    assert {row['snr'] for row in records} == set(range(-20, 1, 2))
    assert {row['width'] for row in records} == {6, 18, 36, 54, 72}


def test_summary_hashes_each_completion_receipt_once(tmp_path):
    folder = tmp_path / 'Hybrid67'
    cell = folder / 'snr_0_jsr_20'
    cell.mkdir(parents=True)
    (cell / 'DONE.json').write_text(json.dumps({'cell': {'snr': 0, 'jsr': 20}}), encoding='utf-8')
    np.savez(cell / 'parents_0000_0002.npz', parent_id=np.array([1, 2]),
             pd=np.ones((2, 3)), E_U=np.zeros((2, 3)))
    summary._CACHE.clear()
    with (
        patch.object(summary, 'sources', return_value=[('main', 'Hybrid67', folder)]),
        patch.object(summary, 'sha', return_value='receipt-hash') as digest,
    ):
        rows, coverage = summary.collect()
    summary._CACHE.clear()
    assert len(rows) == 6
    assert coverage['main/Hybrid67'] == 1
    digest.assert_called_once_with(cell / 'DONE.json')
