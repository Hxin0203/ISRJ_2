"""Adapt the sealed CVED-Net calibration receipt to the common comparison runner."""
from __future__ import annotations

import argparse
from pathlib import Path
import traceback

from tools import submission_critical_eval as suite
from tools.durable_io import atomic_json
from tools.stable_hash import sha

ORIGINAL_RESTORER = suite.restorer


def restorer(method):
    restore, binding, row_path = ORIGINAL_RESTORER(method)
    row = suite.read(row_path)
    calibrated = row['model']['checkpoint_sha256']
    if binding['checkpoint_sha256'] != calibrated:
        raise RuntimeError('sealed CVED-Net and nested calibration checkpoint differ')
    binding = dict(binding)
    binding['sealed_checkpoint_sha256'] = binding.pop('checkpoint_sha256')
    binding['calibration_checkpoint_verified'] = True
    binding['calibration_adapter_sha256'] = sha(Path(__file__))
    return restore, binding, row_path


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=('main','grid','comparison','topics','widths','comparison_widths'),required=True)
    parser.add_argument('--method',choices=('CVEDNet',),required=True)
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args()
    suite.restorer=restorer
    try:suite.evaluate(args.stage,args.method,args.shard,args.shards)
    except Exception:
        error=traceback.format_exc()
        atomic_json(suite.BASE/args.stage/args.method/f'ERROR_{args.shard}.json',{'at_utc':suite.now(),'error':error})
        if 'NoGpuAvailable' in error:raise SystemExit(75)
        raise
