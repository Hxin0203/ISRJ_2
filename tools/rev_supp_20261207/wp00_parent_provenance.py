from __future__ import annotations

import numpy as np

from common import CODE, DEV, OUT, ROOT, TRAIN, csv_rows, now, read, sha, write
from frozen_import import verify_imports
from tools.hybrid_condition_benchmark import EVAL_PARENTS
from tools.submission_critical_eval import cells
from wp00_protocol_audit import CAL, COMPONENTS, EVAL


def verify():
    import_receipt=verify_imports()
    legacy=OUT/'WP00_protocol'
    partial=read(legacy/'PARTIAL.json')
    verified=read(import_receipt)
    if verified['verified_count'] != 14:
        raise ValueError('An imported endpoint is missing')
    for name,digest in partial['output_sha256'].items():
        if sha(ROOT/name)!=digest:
            raise ValueError(f'Original WP-00 artifact changed: {name}')
    scripts=[ROOT/'tools/submission_critical_eval.py', ROOT/'tools/hybrid_condition_benchmark.py',
             ROOT/'tools/mainline97_archive.py', CODE/'wp00_parent_provenance.py']
    spec=read(legacy/'PROTOCOL_SPEC.json')
    selections={}
    for key,path in [('train',TRAIN),('dev',DEV),('cal',CAL),('eval',EVAL),('master',COMPONENTS)]:
        digest=spec['data_sha256'][path.relative_to(ROOT).as_posix()]
        if sha(path)!=digest:
            raise ValueError(f'Parent source hash changed: {path.name}')
        with np.load(path,allow_pickle=False) as archive:
            selections[key]=archive['parent_id']
    geometries={'main145':('main',145,256), 'dense150':('grid',150,512), 'width55':('reference_widths',55,128),
                'width1450':('comparison_widths',1450,128), 'topic4':('topics',4,16)}
    for label,(stage,cells_expected,count) in geometries.items():
        if len(cells(stage))!=cells_expected:
            raise ValueError(f'Historical stage cell count changed: {stage}')
        selections[label]=selections['master'][:count]
    selections['controlled48']=selections['master'][:EVAL_PARENTS]
    matrix=legacy/'PARENT_OVERLAP_MATRIX_SOURCE_BOUND.csv'
    csv_rows(matrix,[{'role':one,'physical_parents':len(ids),'basis':'NPZ' if one in
        ('train','dev','cal','eval','master') else 'frozen master IDs selected by historical source',
        **{two:len(np.intersect1d(ids,other)) for two,other in selections.items()}} for one,ids in selections.items()])
    followup=legacy/'PARENT_PROVENANCE.json'
    write(followup,dict(source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in scripts},
          source_matched_parent_counts={name:len(ids) for name,ids in selections.items()},
          imported_independent_matches=14, import_audit_sha256=sha(import_receipt),
          prior_receipt_sha256=sha(legacy/'PARTIAL.json'),
          scope='Parent sets inferred by frozen master ID selection and verified historical source; raw width archive rows were not inspected locally.'))
    partial['output_sha256'].update({p.relative_to(ROOT).as_posix():sha(p) for p in (matrix,followup,import_receipt)})
    partial['source_sha256'].update({p.relative_to(ROOT).as_posix():sha(p) for p in scripts})
    partial['key_metrics']['imported_checkpoint_sha_verified']=14
    partial['acceptance_checks'].update(independent_import_sha_matches=True,parent_source_reconstructed=True)
    partial['deferred_subitems'].pop('parent_overlap_subsets',None)
    partial['deferred_subitems'].pop('independent_checkpoint_sha',None)
    if any(not value for value in partial['acceptance_checks'].values()) or partial['deferred_subitems']:
        raise ValueError('Other incomplete WP-00 checks remain in the first receipt')
    partial.update(state='COMPLETED_VERIFIED', completed_utc=now(), original_receipt='PARTIAL.json')
    write(legacy/'DONE.json',partial)
    return followup


if __name__=='__main__':
    print(verify(),flush=True)
