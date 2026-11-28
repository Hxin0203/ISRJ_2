"""Prepare registered width transformations before parallel model evaluation."""
from pathlib import Path
from tools.submission_critical_eval import BASE, DATA, ROOT, MASTER, master, cells, width_components, now
from tools.durable_io import atomic_json
from tools.stable_hash import sha
from tools.server_gpu_admission import require_server_identity


def main():
    require_server_identity()
    registration={'version':'submission-critical-20261128-v2-sparse-comparison','physical_parents':128,
                  'M':[2,4],'width_samples':[6,18,36,54,72],
                  'snr_db':list(range(-20,1,2)),
                  'comparison_snr_db':sorted(set(range(-30,21,2)) | set(range(-20,11,5))),
                  'jsr_db':[0,10,20,30,35],'priority_definition':'support power',
                  'original_reference_page':{'M':2,'jsr_energy_db':20},
                  'source_master_sha256':sha(MASTER/'components/test_0_0.npz'),
                  'source_metadata_sha256':sha(MASTER/'STRUCTURAL_METADATA.json.gz'),
                  'source_sha256':{name:sha(ROOT/name) for name in ('tools/submission_critical_eval.py','tools/submission_critical_prepare.py','paper2/vendor/generate_v2.py')},
                  'roles':'paired characterization; threshold and model selection excluded'}
    path=DATA/'REGISTRATION.json'
    if path.exists():
        import json
        prior=json.loads(path.read_text(encoding='utf-8-sig'))
        if prior!=registration:
            history=DATA/'history';history.mkdir(parents=True,exist_ok=True)
            archived=history/f'REGISTRATION_{prior.get("version","unknown")}.json'
            if not archived.exists():
                import shutil
                shutil.copy2(path,archived)
            atomic_json(path,registration)
    else:atomic_json(path,registration)
    base=master();seen=set()
    for cell in cells('widths'):
        key=cell['M'],cell['width'],cell['jsr'],cell['definition']
        if key in seen:continue
        width_components(base,cell['width'],cell['M'],cell['jsr'],cell['definition'])
        seen.add(key)
        atomic_json(DATA/'PREPARE_STATUS.json',{'at_utc':now(),'completed_structures':len(seen),'total_structures':55})
    atomic_json(DATA/'PREPARED.json',{'state':'COMPLETED_VERIFIED','structures':len(seen),'registration_sha256':sha(path),'at_utc':now()})


if __name__=='__main__':main()
