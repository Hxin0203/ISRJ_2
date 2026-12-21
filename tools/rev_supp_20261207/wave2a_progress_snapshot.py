"""Collect a read-only Wave 2A progress snapshot as a ZIP on stdout.

Run with access to the existing server workspace and Python with psutil.
The archive contains numerical summaries and hashes. It carries no model weights,
datasets, raw scores, full logs, or process command lines.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import csv
from collections import Counter, defaultdict
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import zipfile

import psutil


OUTPUT = Path("outputs/rev_supp_local_20261207")
HANDOFF = Path("handoff/codex_taes_tsp_20261207")
DONE = "COMPLETED_VERIFIED"
MODES = ("equal_weight", "direct", "repeat", "cyclic")
DETECTORS = ("CA", "GO", "SO", "OS")
MAIN_METRICS = ("pd", "frame_pfa_jammer", "E_U", "D_S", "E_0", "sjrif_db")
SOURCE_DIR = Path("tools/rev_supp_20261207")
OPERATION_SOURCES = [SOURCE_DIR/name for name in (
    "local_queue_controller.py", "start_server_wave2a.ps1", "wave2a_queue.py",
    "wave2a_plan.py", "wave2a_report.py", "wave2a_server.py", "wave2a_classical.py",
    "wave2a_probe.py", "common.py", "SOURCE_AND_FORMULA_AUDIT.md",
)]


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require(ok, context):
    if not ok:
        raise ValueError(context)


def csv_bytes(records):
    require(bool(records), "Cannot export an empty CSV")
    buffer = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for row in records for k in row))
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buffer.getvalue().encode("utf-8")


def nvidia(query):
    raw = subprocess.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"], timeout=12
    ).decode("ascii")
    return [tuple(field.strip() for field in row) for row in csv.reader(raw.splitlines())]


def completion(root, job, entry):
    path = root / entry["receipt"]
    record = read(path)
    require(sha(path) == entry["receipt_sha256"], f"Changed receipt {job['id']}")
    require(record["state"] == DONE and record["job"] == job, f"Receipt identity {job['id']}")
    return path, record


def run_identity(job):
    return dict(job=job["id"], model=job.get("model"), reference=job.get("reference"),
                steps=job.get("steps"), seed=job["seed"], epoch=job.get("epoch"))


def train_records(folder, job, entry, done_record):
    config_path = folder / "CONFIG.json"
    cfg = read(config_path)
    require(cfg["job"] == job and cfg["solver"] == "B0" and cfg["effective_record_batch"] == 32, config_path)
    require(cfg["gpu_uuid"] == entry["gpu_uuid"], f"GPU identity changed: {job['id']}")
    dirs = sorted((folder / "recovery").glob("epoch_*"))
    series, milestones = [], {}
    for epoch, path in enumerate(dirs):
        receipt = read(path / "CHECKPOINT.json")
        require(receipt["epoch"] == epoch and receipt["identity"] == cfg and
                receipt["state"] == "CHECKPOINT_VERIFIED", f"Checkpoint identity {path}")
        metrics = dict(receipt["metrics"])
        if "steps" in metrics:
            metrics["optimizer_steps"] = metrics.pop("steps")
        entry_row = dict(**run_identity({**job,"epoch":epoch}), saved_utc=receipt["created_utc"],
                         checkpoint_sha256=receipt["sha256"], **metrics)
        if epoch and epoch % 32 == 0:
            file = folder / "milestones" / f"epoch_{epoch:03d}.pt"
            require(sha(file) == receipt["sha256"] == sha(path/"checkpoint.pt"),
                    f"Milestone digest {path}")
            milestones[str(epoch)] = receipt["sha256"]
        series.append(entry_row)
    final = series[-1]
    require(sha(dirs[-1]/"checkpoint.pt") == final["checkpoint_sha256"], f"Latest recovery digest {job['id']}")
    if done_record:
        require(done_record["epochs"] == final["epoch"] == job["epochs"] and
                done_record["checkpoint_sha256"] == final["checkpoint_sha256"] and
                done_record["recovery_pairs"] == len(series) and
                done_record["milestones"] == milestones, f"Training completion digest {job['id']}")
    status = read(folder/"STATUS.json")
    elapsed = [row["seconds"] for row in series[1:]]
    return series, dict(
        **run_identity({**job, "epoch":final["epoch"]}), status=entry["status"],
        target_epochs=job["epochs"], parameters=(done_record or status).get("parameters"),
        gpu_index=entry["gpu_index"], effective_record_batch=cfg["effective_record_batch"], solver=cfg["solver"],
        recovery_points=len(series), milestones_verified=len(milestones), total_updates=sum(r["optimizer_steps"] for r in series[1:]),
        last_loss=final.get("mean_loss"), last_checkpoint_sha256=final["checkpoint_sha256"],
        last_saved_utc=final["saved_utc"], last_epoch_microbatch=final.get("microbatch_records"),
        last_five_median_s_per_epoch=statistics.median(elapsed[-5:]), training_seconds=sum(elapsed),
        config_sha256=sha(config_path), current_epoch=status.get("epoch"), current_step=status.get("step"),
        status_updated_utc=status.get("updated_utc"), completed_utc=(done_record or {}).get("completed_utc")
    ), cfg


def series_summary(records, keys, metrics):
    groups = defaultdict(list)
    for record in records:
        groups[tuple(record[k] for k in keys)].append(record)
    result = []
    for category, subset in groups.items():
        seeds = sorted(r["seed"] for r in subset)
        require(len(seeds) == len(set(seeds)), f"Repeated seed for {category}")
        summary = dict(zip(keys, category))
        summary.update(instances=len(subset), seeds="/".join(map(str,seeds)) if seeds!=[0] else "")
        for metric in metrics:
            sample = [float(r[metric]) for r in subset]
            summary[metric+"_mean"] = statistics.mean(sample)
            summary[metric+"_sample_sd"] = statistics.stdev(sample) if len(sample)>1 else None
        result.append(summary)
    return result


def main_grid_readouts(grid, tag):
    result = []
    cells = {(r["snr_db"],r["jsr_db"],r["mechanism"]) for r in grid}
    require(len(grid) == len(cells) == 145 * 4 and {r["mechanism"] for r in grid} == set(MODES),
            f"Main grid coverage {tag['job']}")
    require({int(r["physical_parents"]) for r in grid} == {256}, f"Main grid parents {tag['job']}")
    for mode in MODES:
        same_mode = [row for row in grid if row["mechanism"]==mode]
        groups = {"all":same_mode, "weak_snr_-22_jsr_35":[
            r for r in same_mode if float(r["snr_db"])==-22 and float(r["jsr_db"])==35]}
        groups.update({g:[r for r in same_mode if r["snr_regime"]==g]
                       for g in ("extreme","ordinary","positive")})
        require([len(x) for x in groups.values()]==[145,1,25,65,55],f"SNR regimes {tag['job']}")
        for group, subset in groups.items():
            result.append(dict(**tag, mechanism=mode, snr_group=group, conditions=len(subset),
                               physical_parents_per_cell=256, **{
                                   metric:statistics.mean(float(r[metric]) for r in subset)
                                   for metric in MAIN_METRICS}))
    return result


def roc_readouts(records, tag):
    by_detector=defaultdict(dict)
    for r in records:
        points=by_detector[r["cfar"]]
        fa=float(r["realized_frame_fa"])
        points[fa]=max(float(r["pd"]),points.get(fa,0.0))
    require(set(by_detector)==set(DETECTORS), f"ROC detectors {tag['job']}")
    result=[]
    for detector, points in by_detector.items():
        x=sorted(points)
        require(x[0]==0 and x[-1]>=.99, f"ROC support {tag['job']} {detector}")
        def interp(fa):
            i=bisect_left(x,fa)
            if x[i]==fa:
                return points[fa]
            lo,hi=x[i-1],x[i]
            return points[lo]+(points[hi]-points[lo])*(fa-lo)/(hi-lo)
        knots=[p for p in x if p<.10]+[.10]
        area=sum((hi-lo)*(interp(lo)+interp(hi))*0.5 for lo,hi in zip(knots,knots[1:]))
        result.append(dict(**tag,cfar=detector,pAUC_0_0p10=area,
                           roc_PD_at_1pct=interp(.01),roc_PD_at_2pct=interp(.02),
                           roc_PD_at_5pct=interp(.05),roc_PD_at_10pct=interp(.10)))
    return result


def bind_sources(root, hashes, bound):
    for name, digest in hashes.items():
        require(name not in bound or bound[name] == digest, f"Conflicting receipt digests: {name}")
        if name not in bound:
            require(sha(root/name) == digest, f"Frozen source mismatch: {name}")
        bound[name] = digest


def result_files(root, record):
    result = {}
    for name, digest in record["output_sha256"].items():
        file = root/name
        require(sha(file) == digest, f"Evaluation artifact changed: {name}")
        result[file.name] = file
    return result


def snapshot(root):
    started=utc()
    base=root/OUTPUT
    wave=base/"wave2a"
    registry=read(wave/"REGISTRY.json")
    queue_bytes=(wave/"QUEUE_STATE.json").read_bytes()
    states=json.loads(queue_bytes.decode("utf-8-sig"))
    live=read(base/"QUEUE_STATUS.json")
    jobs={r["id"]:r for r in registry["jobs"]}
    require(set(jobs)==set(states), "Queue and registry disagree")
    states_counter=Counter(r["status"] for r in states.values())
    gpu_rows=nvidia("--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total")
    gpu_processes={int(pid):uuid for pid,uuid in nvidia("--query-compute-apps=pid,gpu_uuid")}
    active={}
    for k, info in live.get("active",{}).items():
        pid=info["pid"]
        healthy=psutil.pid_exists(pid) and k in psutil.Process(pid).cmdline()
        require(healthy and states[k]["status"]=="RUNNING" and gpu_processes.get(pid)==states[k]["gpu_uuid"],
                f"Active process mismatch {k}")
        active[k]=dict(gpu_index=states[k]["gpu_index"],process_and_gpu_verified=True,attempt=info["attempt"])
    require(set(active)=={k for k,r in states.items() if r["status"]=="RUNNING"},"Queue and processes disagree")
    watchdog=any("-RunWatchdog" in (p.info["cmdline"] or []) for p in psutil.process_iter(["cmdline"]))
    memory=psutil.virtual_memory()
    # Status is derived from the observed registry, including its completed receipts.
    packages={}
    resources=dict(controller_process_alive=psutil.pid_exists(live["pid"]),watchdog_process_alive=watchdog,
                   watchdog_log_age_seconds=round(time.time()-(base/"WATCHDOG_LOG.md").stat().st_mtime,1),
                   physical_ram_used_pct=round(100*(memory.total-memory.available)/memory.total,2),
                   gpus=[dict(index=int(i),uuid=u,utilization_pct=float(v),vram_mib=int(m),capacity_mib=int(t))
                         for i,u,v,m,t in gpu_rows])
    catalog=[]
    epochs,train, main_rows,by_seed,ops,roc,latency,damage=[],[],[],[],[],[],[],[]
    source_bindings,receipt_bindings,input_sets={}, {}, {}
    selections=None
    for k,job in jobs.items():
        entry=states[k]
        state=entry["status"]
        package=packages.setdefault(job["wp"],dict(counts=Counter(),completed_by_kind=Counter(),expected_by_kind=Counter()))
        package["counts"][state]+=1
        package["expected_by_kind"][job["kind"]]+=1
        path=record=None
        log=dict(**run_identity(job),wp=job["wp"],kind=job["kind"],status=state,attempt=entry.get("attempt",0),
                 gpu_index=entry.get("gpu_index"),depends_on=";".join(job["depends_on"]))
        if state==DONE:
            path,record=completion(root,job,entry)
            receipt_bindings[k]=dict(path=path.relative_to(root).as_posix(),sha256=entry["receipt_sha256"])
            package["completed_by_kind"][job["kind"]]+=1
            log.update(completed_utc=record.get("completed_utc"),receipt_sha256=entry["receipt_sha256"],
                       checkpoint_sha256=record.get("checkpoint_sha256"),saved_epoch=record.get("epochs"))
        catalog.append(log)
        if job["wp"]!="WP-13":
            continue
        folder=wave/"jobs"/k
        if job["kind"]=="train":
            run_epochs,summary,cfg=train_records(folder,job,entry,record)
            epochs.extend(run_epochs)
            train.append(summary)
            log.update(saved_epoch=summary["epoch"],checkpoint_sha256=summary["last_checkpoint_sha256"],
                       target_epoch=job["epochs"],latest_checkpoint_verified=True)
            bind_sources(root,cfg["source_sha256"],source_bindings)
            input_sets[k]=cfg["frozen_train"]
        elif state==DONE:
            files=result_files(root,record)
            receipt_bindings[k]["outputs"]=record["output_sha256"]
            input_sets[k]=record["input_sha256"]
            if job["kind"]=="select":
                selections={name:{k:v for k,v in item.items() if k in ("origin","dev_constraint_passed","confirmation_rule","oracle_support")}
                            for name,item in record["selected"].items()}
                continue
            require(record["main_conditions"]==145 and record["main_physical_parents"]==256 and
                    record["calibration_physical_parents"]==1024 and record["evaluation_physical_parents"]==2048
                    and set(record["detectors"])==set(DETECTORS), f"Eval protocol {k}")
            for name, hashvalue in record["input_sha256"].items():
                if name.endswith(".pt"):
                    require(sha(root/name)==hashvalue==record["checkpoint_sha256"],f"Eval endpoint changed {k}")
            bind_sources(root,record["source_sha256"],source_bindings)
            tag=run_identity(job)
            cells=rows(files["MAIN145.csv"])
            by_seed.extend(main_grid_readouts(cells,tag))
            main_rows.extend(dict(**tag,**r) for r in cells)
            independent=dict(calibration_parents=1024,evaluation_parents=2048)
            points=rows(files["INDEPENDENT_OPERATING_POINTS.csv"])
            require(len(points)==80, f"Operating point coverage {k}")
            ops.extend(dict(**tag,**independent,**r) for r in points)
            roc.extend(roc_readouts(rows(files["INDEPENDENT_ROC.csv"]),tag))
            latency.extend(dict(**tag,**r) for r in rows(files["LATENCY.csv"]))
            damage.extend(dict(**tag,**r) for r in rows(files["INDEPENDENT_TARGET_DAMAGE.csv"]))

    published={}
    for path in base.glob("WP*/PAPER2_SYNC.json"):
        data=read(path)
        published[path.parent.name]=dict(state=data["state"],commit=data.get("commit"))
    gates=read(root/HANDOFF/"TASKS_STATE.json")["gates"]
    require((wave/"QUEUE_STATE.json").read_bytes()==queue_bytes, "Queue updated during capture. Repeat the snapshot.")
    operation={p.as_posix():sha(root/p) for p in OPERATION_SOURCES}
    summary=dict(captured_utc=started, verified_utc=utc(), state=live["state"], counts=dict(states_counter),
                 packages=packages, active=active, resources=resources, controller_heartbeat_utc=live["heartbeat_utc"],
                 verified_job_receipts=len(receipt_bindings), user_pause=(wave/"USER_PAUSE.json").exists(),
                 gate_2a=gates["GATE_2A"]["status"], packages_published=published)
    meta=dict(state="VERIFIED_PROGRESS_SNAPSHOT", registry_sha256=sha(wave/"REGISTRY.json"),
              queue_state_sha256=hashlib.sha256(queue_bytes).hexdigest(), decision_sha256=registry["decision_sha256"],
              verified_job_receipts=receipt_bindings, wp13_inputs=input_sets,
              wp13_frozen_source_sha256=source_bindings, live_pipeline_source_sha256=operation,
              classical_dev_screen=selections)
    main_groups=("model","reference","steps","epoch","mechanism","snr_group","conditions")
    independent_groups=("model","reference","steps","epoch","cfar","mechanism","target_fa")
    artifacts={
        "JOB_STATUS.csv":catalog, "WP13_TRAINING_RUNS.csv":train, "WP13_TRAINING_EPOCHS.csv":epochs,
        "WP13_MAIN145_BY_SEED.csv":main_rows, "WP13_MAIN_READOUTS_BY_SEED.csv":by_seed,
        "WP13_MAIN_SEED_AGGREGATES.csv":series_summary(by_seed,main_groups,MAIN_METRICS),
        "WP13_INDEPENDENT_OPERATING_POINTS.csv":ops,
        "WP13_INDEPENDENT_SEED_AGGREGATES.csv":series_summary(ops,independent_groups,("pd","actual_fa")),
        "WP13_ROC_LOW_FA.csv":roc, "WP13_LATENCY.csv":latency, "WP13_INDEPENDENT_TARGET_DAMAGE.csv":damage,
    }
    return summary,meta,artifacts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args=parser.parse_args()
    summary,meta,artifacts=snapshot(args.root.resolve())
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        for name,val in (("SERVER_SNAPSHOT.json",summary),("SOURCE_BINDINGS.json",meta)):
            archive.writestr(name,json.dumps(val,indent=2,ensure_ascii=False)+"\n")
        for name,records in artifacts.items():
            archive.writestr(name,csv_bytes(records))
    sys.stdout.buffer.write(stream.getvalue())


if __name__=="__main__":
    main()
