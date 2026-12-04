"""Copy the verified, aggregate-only final report. The local relay never runs inference."""
import argparse,csv,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];PUBLIC=ROOT/'reports/mainline97_replay_20261203';RUNTIME=ROOT/'outputs/mainline97_public_relay';BRANCH='codex/hybrid-seed17-pipeline-20261125';SHA='432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed'
REMOTE=r'''
from pathlib import Path
import hashlib,json,datetime,sys,os
root=Path('D:/code/Xin/ISRJ_222');sys.path.insert(0,str(root));from tools.server_gpu_admission import query_resources
base=root/'outputs/mainline_seed97_epoch512_20261203';old=root/'outputs/paper2_baseline_suite_20261126';r=lambda p:json.loads(p.read_text(encoding='utf-8-sig')); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
if MODE=='final':
 folder=base/'publication';f=folder/'COMPLETE.json';p=folder/'PAPER_TABLES.json'
 if not f.is_file():print(json.dumps({'ready':False}));sys.exit()
 assert r(f)['public_tables_sha256']==sha(p) and r(f)['state']=='COMPLETED_VERIFIED'
 print(json.dumps({'ready':True,'source_sha256':sha(p),'receipt':r(f),'tables':r(p)},allow_nan=False));sys.exit()
out={'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'resources':query_resources(),'lanes':{},'verified_core_cells':{},'independent_curves':{}}
for lane in ['core','archive','publication']:
 folder=base/lane;q=r(folder/'QUEUE_STATUS.json');out['lanes'][lane]={'state':q['state'],'protocol_sha256':sha(folder/'PROTOCOL.json'),'heartbeat':q['updated_utc'],'tasks':{k:{'state':v['state'],'attempts':v['attempts'],'device':v.get('gpu',{}).get('physical_gpu_index')} for k,v in q['tasks'].items()},'missing':q.get('missing_predecessors',[])}
for stage in ['topics','main','grid','reference_widths','comparison_widths']:
 out['verified_core_cells'][stage]=sum(r(p).get('state')=='COMPLETED_VERIFIED' for p in (base/'core'/stage/'Hybrid512').glob('*/DONE.json'))
if (base/'archive/receipts/equal2048.json').exists():
 ref=base/'archive/E3/ReCoVP-Hybrid/seed_97/ROW.json';d=r(ref);assert r(base/'archive/receipts/equal2048.json')['files']['E3/ReCoVP-Hybrid/seed_97/ROW.json']==sha(ref)
 for name,p in [('seed97_e512',ref),('seed67_e256',old/'E3/ReCoVP-Hybrid/seed_67/ROW.json'),('RSDR-Net',old/'E7/equal_pfa/rsdr_net/ROW.json'),('U-Net seed17',old/'E3/UNet/seed_17/ROW.json')]:
  row=r(p);assert row['calibration_sha256']==d['calibration_sha256'] and row['evaluation_sha256']==d['evaluation_sha256'];out['independent_curves'][name]={'row_sha256':sha(p),'calibration_sha256':row['calibration_sha256'],'evaluation_sha256':row['evaluation_sha256'],'values':[[v['target_frame_pfa'],v['eval_pd'],v['eval_frame_pfa_jammer']] for v in row['curve'] if v['target_frame_pfa'] in (.01,.02,.05,.1)]}
print(json.dumps(out,allow_nan=False))
'''
def get(mode):
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','rsdr-b','D:/code/Xin/ISRJ_222/.venv/Scripts/python.exe -'],input=(f'MODE={mode!r}\n'+REMOTE).encode(),capture_output=True,timeout=100,check=True);return json.loads(p.stdout)
def write(p,t):p.parent.mkdir(exist_ok=True,parents=True);p.write_text(t.rstrip()+'\n',encoding='utf8')

def refresh_delivered_status():
    """Keep the local progress display consistent with a verified delivery after restart."""
    path=RUNTIME/'DELIVERED.json'
    if not path.is_file():return False
    delivered=json.loads(path.read_text(encoding='utf8'))
    proof=delivered['receipt']
    if (proof['state']!='COMPLETED_VERIFIED' or proof['checkpoint_sha256']!=SHA
            or delivered['source_sha256']!=proof['public_tables_sha256']):
        raise ValueError('Inconsistent delivery receipt')
    for name in ('FINAL_512_TABLES.json','FINAL_COMPARISON.md'):
        if not (PUBLIC/name).is_file():raise FileNotFoundError(PUBLIC/name)
    if json.loads((PUBLIC/'FINAL_512_TABLES.json').read_text(encoding='utf8'))['primary']['sha256']!=SHA:
        raise ValueError('Local paper tables name a different checkpoint')
    write(RUNTIME/'STATUS.json',json.dumps(dict(state='DELIVERED',
          server_completed_utc=proof['completed_utc'],verified_remote_sha=delivered['verified_remote_sha'])))
    return True
def report(tables):
    j=tables;assert j['seed']==97 and j['registered_epoch']==512 and j['primary']['sha256']==SHA
    grid=j['grid_summary']['main'];r=['# Seed 97／512 轮主模型：本次复跑最终结果','完成时间（UTC）：'+j['created_utc']+'。以下数值来自本次新目录。训练端点、场景和门限协议固定，其他方法沿用其原权重。','## 145 格主表','| 方法 | 检测 (%) | 实测受扰帧虚警 (%) | SJRIF (dB) | E_U | D_S | E_0 |','|---|---:|---:|---:|---:|---:|---:|'];
    for name,g in grid.items():
        v=g['all'];r.append(f"| {name} | {100*v['pd']:.2f} | {100*v['frame_pfa_jammer']:.2f} | {v['sjrif_db']:.3f} | {v['E_U']:.5f} | {v['D_S']:.5f} | {v['E_0']:.5f} |")
    r+=['','## 独立 2,048 场景评价','| 模型 | 1% | 2% | 5% | 10% |','|---|---:|---:|---:|---:|'];
    for name,curve in j['independent2048'].items():r+=['| '+name+' | '+' | '.join(f"{100*v['eval_pd']:.2f} / {100*v['eval_frame_pfa_jammer']:.2f}" for v in sorted(curve,key=lambda v:v['target_frame_pfa']))+' |']
    r+=['','每格为检测率 / 实际帧虚警率（%）。校准集包含 1,024 个物理场景。','## 同卡耗时','各方法在服务器 B 同一块 GPU 上轮流计时。八脉冲完整前向中位耗时：']
    for x in j['same_device_latency']:
        if x['pulses']==8:r.append(f"- {x['model']}：{x['median_ms']:.3f} ms。")
    v=j['repeatability'];r+=['','## 复跑核验',f"主模型核对了 {v['rows']} 项工况指标均值；各指标的最大绝对差及非零差项数保存在随附 JSON 的 `repeatability` 字段中。",'按极端／普通／正 SNR 分层、两阶段形状与增益误差、专题相参读数及全部覆盖数见 [主线数据表](FINAL_512_TABLES.json)。原 256 轮重训消融继续按 seed 17 单列。'];return '\n'.join(r)+'\n'
def git(*args,env=None,data=None,check=True):return subprocess.run(['git',*args],cwd=ROOT,input=data,capture_output=True,check=check,env=env).stdout.decode('utf8','replace').strip()
def publish(files):
    assert git('remote','get-url','--push','paper2')=='https://github.com/Hxin0203/ISRJ_2.git'
    target='refs/heads/'+BRANCH;git('fetch','--no-tags','paper2',target);base=git('rev-parse','FETCH_HEAD');env={**os.environ,'GIT_INDEX_FILE':str(RUNTIME/('index_'+str(os.getpid())))};git('read-tree',base,env=env)
    for p in files:
        relative=p.relative_to(ROOT).as_posix();existing=git('ls-tree',base,'--',relative);blob=git('hash-object','-w','--stdin',data=p.read_bytes());
        if existing and existing.split()[2]!=blob:raise RuntimeError('Existing differing published results; preserve for review: '+relative)
        git('update-index','--add','--cacheinfo','100644,'+blob+','+relative,env=env)
    tree=git('write-tree',env=env)
    if tree==git('rev-parse',base+'^{tree}'):return base
    commit=git('commit-tree',tree,'-p',base,'-m','Publish verified seed 97 epoch 512 manuscript rerun tables');git('push','paper2',commit+':'+target);remote=git('ls-remote','paper2',target).split()[0];assert remote==commit;return commit

def finish(o):
    t=o['tables'];assert o['receipt']['checkpoint_sha256']==SHA and t['primary']['sha256']==SHA and t['seed']==97 and len(t['independent2048']['ReCoVP-Hybrid'])==4
    # Only the two named author-facing aggregate documents may be synchronized.
    assert set(t)=={'primary','registered_epoch','seed','created_utc','note','coverage','grid_summary','independent2048','dev','stage1_diagnostics','final_stage_diagnostics','topic_coherence','same_device_latency','repeatability','core_receipt_sha256','diagnostics_receipt_sha256'}
    files=[PUBLIC/'FINAL_512_TABLES.json',PUBLIC/'FINAL_COMPARISON.md']; texts=[json.dumps(t,indent=2,ensure_ascii=False,allow_nan=False)+'\n',report(t)]
    for p,s in zip(files,texts):
        if p.exists() and p.read_text(encoding='utf8').rstrip()!=s.rstrip():raise RuntimeError('Refusing to replace differing local final '+p.name)
        write(p,s)
    out=publish(files);write(RUNTIME/'DELIVERED.json',json.dumps(dict(verified_remote_sha=out,source_sha256=o['source_sha256'],receipt=o['receipt']),indent=2));print('Published',out,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--snapshot',action='store_true');p.add_argument('--watch',action='store_true');a=p.parse_args();RUNTIME.mkdir(exist_ok=True,parents=True)
    if a.snapshot:write(PUBLIC/'SERVER_SNAPSHOT.json',json.dumps(get('snapshot'),indent=2,ensure_ascii=False))
    elif a.watch:
        while not (RUNTIME/'DELIVERED.json').exists():
            try:
                o=get('final')
                if o['ready']:finish(o);break
                write(RUNTIME/'STATUS.json',json.dumps(dict(state='WAIT_SERVER_FINAL',last_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())))
            except Exception as exc:write(RUNTIME/'STATUS.json',json.dumps(dict(state='RETRY',error=str(exc),utc=datetime.datetime.now(datetime.timezone.utc).isoformat())))
            time.sleep(120)
        refresh_delivered_status()
