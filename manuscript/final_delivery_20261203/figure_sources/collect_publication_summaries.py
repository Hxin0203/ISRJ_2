"""Read archived evaluation products and return only publication aggregates (stdout)."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from collections import defaultdict
import numpy as np

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
from paper2.evaluation_1103_v4 import coherent_metrics
archive = root / 'outputs/submission_critical_20261128/sparse_v2'
ledger = archive / 'CORE_METRICS.csv'
reference = []
width = defaultdict(list)
with ledger.open(encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        stage = row['stage']
        if stage not in {'reference_widths', 'comparison_widths'} or row['metric'] not in {'pd', 'frame_pfa_jammer', 'sjrif_db'}:
            continue
        if stage == 'reference_widths' and row['method'] == 'Hybrid67' and row['mechanism'] == 'ISRRJ':
            reference.append({k:row[k] for k in ['cell','snr_db','jsr_db','M','width_samples','mechanism','metric','mean','physical_parents','source_done_sha256']})
        if stage == 'comparison_widths':
            width[(row['method'],row['M'],row['width_samples'],row['metric'])].append(float(row['mean']))
coherence=[]
for file in sorted((archive / 'topics/Hybrid67').glob('snr_*/parents_0000_0016.npz')):
    _,snr,_,jsr=file.parent.name.split('_')
    with np.load(file,allow_pickle=False) as z:
        s=z['s'][:,1]; observed=z['observed']; restored=z['restored']; scores=z['sjrif_db'][:,1]; idx=int(np.argsort(scores,kind='stable')[len(scores)//2]);
        for label,x in [('output',restored[:,3,1]),('increment',restored[:,3,1]-restored[:,2,1])]:
            metrics=coherent_metrics(s,x); coherence.append(dict(snr=int(snr),jsr=int(jsr),mechanism='ISRRJ',parents=len(s),readout=label,**{k:float(np.mean(v)) for k,v in metrics.items()},selected_parent=int(z['parent_id'][idx]),selected_sjrif=float(scores[idx]),median_sjrif=float(np.median(scores)),source_sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
print(json.dumps(dict(core_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),reference=reference,width=[dict(method=k[0],M=int(k[1]),width_samples=int(k[2]),metric=k[3],conditions_times_mechanisms=len(v),mean=float(np.mean(v))) for k,v in sorted(width.items())],coherence=coherence),allow_nan=False))
