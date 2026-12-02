"""Read-only publication snapshot of saved experiment results, with no model inference."""
from __future__ import annotations

import argparse
import csv
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

import psutil

from paper2.io import ROOT, read
from tools.durable_io import atomic_json
from tools.stable_hash import sha

PRIMARY = ROOT / "outputs/submission_critical_20261128"
SPARSE = PRIMARY / "sparse_v2"
DEV = ROOT / "outputs/hybrid_endpoint_dev512_20261202"
SELECTED = ROOT / "outputs/hybrid512_selected_suite_20261201"
CONT = ROOT / "evidence/outputs/recovp_hybrid_continue512_memory_aware_20261130/STATUS.json"
SEEDS = (17, 29, 41, 53, 67, 79, 97, 109)
VARIANTS = ("stage1_only", "refiner_only", "alpha_one", "no_damage", "no_pc", "no_tail",
            "no_aux", "leave_ISDRJ", "leave_ISRRJ", "leave_ISCRJ")
METHODS = ("Hybrid67", "UNet17", "UNetTail17", "Max-TF", "GMM-OMP", "CVEDNet")
METRICS = ("pd", "frame_pfa_jammer", "pd_eq_0.05", "fa_eq_0.05", "sjrif_db", "E_U", "D_S", "E_0")
MECHANISMS = ("ISDRJ", "ISRRJ", "ISCRJ")
SNRS = set(range(-30, 21, 2)) | set(range(-20, 11, 5))
JSRS = (0, 10, 20, 30, 35)
KEYS = {(snr, jsr, mechanism, metric) for snr in SNRS for jsr in JSRS
        for mechanism in MECHANISMS for metric in METRICS}


def clock():
    return datetime.now(timezone.utc).isoformat()


def receipt(path):
    return read(path) if path.is_file() else None


def queue(path, time_key, relevant=None):
    raw = read(path)
    tasks = {name: task["state"] for name, task in raw["tasks"].items()
             if task["state"] != "ARCHIVED_USER_SCOPE" and (relevant is None or relevant(name))}
    pid = raw["controller_pid"]
    return dict(state=raw["state"], timestamp=raw[time_key], pid=pid, pid_alive=psutil.pid_exists(pid),
                task_counts=dict(Counter(tasks.values())), last_error=raw.get("last_error"),
                pending={name: value for name, value in tasks.items() if value != "COMPLETED_VERIFIED"})


def training():
    records = {}
    for seed in SEEDS:
        run = ROOT / f"outputs/recovp_hybrid_512_seed{seed}"
        folder = run / f"seed_{seed}"
        latest = sorted((folder / "recovery").glob("epoch_*.pt"))[-1]
        side = read(latest.with_suffix(".json"))
        if side["checkpoint_sha256"] != sha(latest):
            raise RuntimeError(f"New checkpoint SHA mismatch for seed {seed}")
        done_path = folder / "TRAINING_COMPLETE.json"
        done = receipt(done_path)
        row = dict(saved_epoch=side["epoch"], checkpoint_sha256=side["checkpoint_sha256"],
                   saved_utc=datetime.fromtimestamp(latest.stat().st_mtime, timezone.utc).isoformat(),
                   train512_complete=bool(done), dev_pair_complete=False)
        status = read(run / "STATUS.json")
        row["status"] = {key: status.get(key) for key in
                         ("stage", "epoch", "step_in_epoch", "updated_utc", "last_update_utc")}
        if done:
            digest = sha(done_path)
            if (done["epochs"] != 512 or done["recovery_sha256"]["512"] != row["checkpoint_sha256"]
                    or sha(ROOT / f"evidence/outputs/recovp_hybrid_512_seed{seed}/TRAINING_COMPLETE.json") != digest):
                raise RuntimeError(f"Completion receipt mismatch for seed {seed}")
            row["train_receipt_sha256"] = digest
            old = ROOT / f"outputs/recovp_hybrid_seed{seed}/seed_{seed}"
            row["last5_train_loss"] = {}
            for peak, directory in [(256, old), (512, folder)]:
                history = [read(directory / f"training_epoch_{epoch:03d}.json")
                           for epoch in range(peak-4, peak+1)]
                row["last5_train_loss"][str(peak)] = {
                    key:fmean(x[key] for x in history) for key in ("total","final_total","damage")}
        dev_folder = DEV / f"seed_{seed}"
        dev = receipt(dev_folder / "DONE.json")
        row["dev_parents"] = (receipt(dev_folder / "STATUS.json") or {}).get("parents", 0)
        if dev:
            if dev["protocol_sha256"] != sha(DEV / "PROTOCOL.json") or dev["result_sha256"] != sha(dev_folder / "RESULT.json"):
                raise RuntimeError(f"DEV result mismatch for seed {seed}")
            result = read(dev_folder / "RESULT.json")
            row.update(dev_pair_complete=True, dev_parents=dev["physical_parents"],
                       dev_metrics=result["metrics"],dev_result_sha256=dev["result_sha256"])
        records[str(seed)] = row
    return records


def condition_summary():
    records = defaultdict(dict)
    grid = defaultdict(dict)
    csv_path = SPARSE / "CORE_METRICS.csv"
    for _ in range(4):
        before = csv_path.stat()
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            records.clear()
            grid.clear()
            for r in csv.DictReader(stream):
                metric = r["metric"]
                if r["stage"] not in ("main", "grid") or metric not in METRICS:
                    continue
                key = (int(r["snr_db"]),int(r["jsr_db"]),r["mechanism"],metric)
                if r["stage"] == "main" and r["method"] in METHODS:
                    target, parents = records[r["method"]], 256
                elif r["stage"] == "grid" and r["method"] == "Hybrid67":
                    target, parents = grid["Hybrid67"], 512
                else:
                    continue
                if int(r["physical_parents"]) != parents or key in target:
                    raise RuntimeError(f"Unexpected condition identity: {r['method']} {key}")
                target[key] = float(r["mean"])
        source_hash = sha(csv_path)
        after = csv_path.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            break
    else:
        raise RuntimeError("CSV changed during snapshot")
    for method in METHODS:
        if set(records[method]) != KEYS:
            raise RuntimeError(f"Sparse coverage incomplete for {method}")
    if sum(k[-1] == "pd" for k in grid["Hybrid67"]) != 450:
        raise RuntimeError("Dense grid coverage incomplete")

    def collapse(method, data):
        buckets = defaultdict(list)
        for (snr, jsr, mechanism, metric), value in data.items():
            group = "extreme" if snr < -20 else ("ordinary" if snr <= 0 else "positive")
            for label in ("all", group):
                buckets[label, "all", metric].append(value)
                buckets[label, mechanism, metric].append(value)
        result = {}
        for (group, mechanism, metric), values in buckets.items():
            result.setdefault(group,{}).setdefault(mechanism,{})[metric] = fmean(values)
        return result

    spotlight = [(snr, jsr) for snr, jsr in ((-30,35),(-20,35),(-10,20),(0,35))]
    return dict(csv_sha256=source_hash, cells_per_method=len(SNRS)*len(JSRS),
                snr_points_by_group={label:sum(predicate(x) for x in SNRS) for label,predicate in (
                    ("extreme",lambda x: x < -20),("ordinary",lambda x: -20<=x<=0),
                    ("positive",lambda x: x>0))},
                main={method:collapse(method,data) for method,data in records.items()},
                grid=collapse("Hybrid67",grid["Hybrid67"]),
                spotlight={f"{snr}/{jsr}": {m: {j: {k: d[snr,jsr,j,k] for k in METRICS}
                    for j in MECHANISMS} for m,d in records.items()} for snr,jsr in spotlight})


def ablations():
    details = {}
    for variant in VARIANTS:
        train = PRIMARY / f"training/{variant}/seed_17"
        evaluation = SPARSE / "ablations" / variant
        last = read(train / "LATEST.json")
        evaluation_done = receipt(evaluation / "DONE.json")
        progress = receipt(evaluation / "STATUS.json")
        effects = receipt(evaluation / "PAIRED_EFFECTS.json")
        path = Path(last["checkpoint"])
        if sha(path) != last["checkpoint_sha256"]:
            raise RuntimeError(f"Ablation training checkpoint mismatch: {variant}")
        details[variant] = dict(epoch=last["epoch"], train_complete=(train/"TRAINING_COMPLETE.json").is_file(),
                                evaluation_complete=bool(evaluation_done),
                                cells=evaluation_done["cells"] if evaluation_done else (progress or {}).get("completed_cells",0))
        if evaluation_done and effects:
            details[variant]["effects_sha256"] = sha(evaluation / "PAIRED_EFFECTS.json")
            details[variant]["effects"] = effects
    return details


def main(path):
    from tools.server_gpu_admission import query_resources, require_server_identity
    from tools.run_recovp_hybrid_continue512_memory_aware import matching_workers
    require_server_identity()
    start = clock()
    seed_records = training()
    for seed in SEEDS:
        seed_records[str(seed)]["live_workers"] = len(matching_workers(seed))
    raw = read(CONT)
    selection = receipt(SELECTED / "SELECTION.json")
    summary = dict(checked_from_utc=start, epochs=seed_records, resources=query_resources(),
                   submission=queue(PRIMARY/"QUEUE_STATUS.json", "heartbeat_utc"),
                   dev=queue(DEV/"QUEUE_STATUS.json","updated_utc"),
                   selection=queue(SELECTED/"QUEUE_STATUS.json","updated_utc"),
                   continuation={k:raw.get(k) for k in ("stage","state","updated_utc","controller_pid")},
                   selected_seed=(selection or {}).get("selected_seed"),
                   selected_complete=(SELECTED/"COMPLETE.json").is_file(),
                   comparisons=condition_summary(), ablations=ablations(), checked_until_utc=clock())
    atomic_json(path,summary)
    print(f"{summary['checked_from_utc']} to {summary['checked_until_utc']}: {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    main(parser.parse_args().output)
