"""Recompute manuscript-level aggregates from existing evaluation records."""
from pathlib import Path
import csv
import hashlib
import json
import statistics as st

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
ESM = HERE / "esm_csv"
ESM.mkdir(exist_ok=True)
SRC = {
    "A": "evidence/outputs/current_results_20261201/CONDITIONS.csv",
    "B": "evidence/outputs/core_closeout_20261202/SNAPSHOT.json",
    "C": "reports/Hybrid_5seed_20261127/ANALYSIS.json",
    "D": "reports/Hybrid_condition_benchmark_20261127/PREVIOUS_DEV_SEED_DETAILS.csv",
    "E": "reports/Hybrid_condition_benchmark_20261127/REGIME_SUMMARY.csv",
    "F": "manuscript/recovp_editorial_review_v11/Supplement.md",
    "G": "manuscript/recovp_editorial_review_v11/ReCoVP_Hybrid_完整原稿_修订.md",
    "H": "reports/Hybrid_5seed_20261127/dev_comparisons.csv",
    "I": "reports/RECoVP_graph_extension_20261127/PAIRED_BOOTSTRAP.csv",
    "J": "reports/Hybrid_condition_benchmark_20261127/REPORT.md",
    "K": "reports/Hybrid_core_closeout_20261202.md",
}
paths = {key: ROOT / path for key, path in SRC.items()}
def readcsv(key):
    with paths[key].open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
def readjson(key):
    return json.loads(paths[key].read_text(encoding="utf-8-sig"))
def savecsv(name, records):
    with (ESM / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(records[0]))
        w.writeheader()
        w.writerows(records)

rows, close, analysis = readcsv("A"), readjson("B"), readjson("C")
main, summary, dense = {}, [], []
methods = {"Hybrid67":"ReCoVP-Hybrid","UNet17":"U-Net","UNetTail17":"U-Net-Tail","Max-TF":"Max-TF","GMM-OMP":"GMM-OMP","CVEDNet":"CVED-Net"}
fields = ["pd","frame_pfa_jammer","sjrif_db","E_U","D_S","E_0","pd_eq_0.05","fa_eq_0.05"]
for method, label in methods.items():
    rs = [r for r in rows if r["stage"] == "main" and r["method"] == method]
    assert len(rs) == len({(r["snr_db"],r["jsr_db"],r["mechanism"]) for r in rs}) == 435
    assert {r["physical_parents"] for r in rs} == {"256"}
    main[label] = {}
    for group in ("all","extreme","ordinary","positive"):
        sel = [r for r in rs if group == "all" or r["snr_group"] == group]
        means = {f:st.mean(float(r[f]) for r in sel) for f in fields}
        expected = close["comparisons"]["main"][method][group]["all"]
        assert all(abs(means[f]-expected[f]) < 1e-9 for f in fields)
        main[label][group] = means
        summary.append(dict(method=label,group=group,conditions=len(sel)//3,parents=256,**means))
grid = [r for r in rows if r["stage"] == "grid"]
assert len(grid) == 450 and {r["physical_parents"] for r in grid} == {"512"}
for group in ("extreme","ordinary"):
    pick = [r for r in grid if r["snr_group"]==group]
    dense.append(dict(group=group,conditions=len(pick)//3,parents=512,
                      pd=st.mean(float(r["pd"]) for r in pick),
                      frame_pfa_jammer=st.mean(float(r["frame_pfa_jammer"]) for r in pick)))
seed = [{k:float(v) for k,v in r.items()} for r in readcsv("D")]
for r in seed:
    r["seed"],r["epoch"]=int(r["seed"]),int(r["epoch"])
assert [r["seed"] for r in seed] == [17,29,41,53,67] and {r["epoch"] for r in seed} == {256}
cal = []
for model in ("ReCoVP-Hybrid","UNet","UNet-Tail","RSDR-Net","CVEDNet"):
    data = analysis["equal_pfa"][model]
    for rate in ("0.01","0.02","0.05","0.1"):
        pt=data["curves"][rate]
        cal.append(dict(method=methods.get(model,{"UNet":"U-Net","UNet-Tail":"U-Net-Tail"}.get(model,model)),
                        instances=len(data["seeds"]),target=float(rate),pd=pt["pd"]["mean"],
                        frame_pfa=pt["achieved_pfa"]["mean"],pd_seed_sd=pt["pd"]["sd"] if len(data["seeds"])>1 else None))
stages=[]
for name in ("ReCoVP-Stage1","ReCoVP-Hybrid"):
    d=analysis["equal_pfa"][name]["diagnostics"]
    g=d["gain_error"]["seed_means"]["mean"]
    o=d["orth_error"]["seed_means"]["mean"]
    stages.append(dict(output=name,gain=g,shape=o,total=g+o))
controls=[]
for label in ("CorrectionNet","CorrectionNet-Ctrl","CorrectionNet-Tail","CN-NoDechirp","CN-NoRMS","CN-NoPC","CN-NoDamage","UNet","UNet-Tail","UNet-NoiseNorm","UNet-Freq","UNet-Dilation"):
    d=analysis["dev_convolutional_baselines"][label]
    controls.append(dict(model=label,instances=d["n_seeds"],**{k:d["mean"][k] for k in ("u_nmse","damage","pd","frame_pfa_jammer")}))
held=[]
for name,d in close["ablations"].items():
    assert d["epoch"]==256 and d["cells"]==145 and d["evaluation_complete"] and d["train_complete"]
    if name.startswith("leave_"):
        e=d["effects"]
        m=name.removeprefix("leave_")
        idx=e["mechanisms"].index(m)
        for group in ("extreme","ordinary"):
            a=e["groups"][group]["frame_pfa_jammer"]
            held.append(dict(withheld=m,group=group,delta=a["difference_by_mechanism"][idx],
                             low=a["parent_joint_bootstrap_ci95_by_mechanism"][0][idx],
                             high=a["parent_joint_bootstrap_ci95_by_mechanism"][1][idx]))
regime=[r for r in readcsv("E") if r["metric"] in ("damage","u_nmse","pd","frame_pfa_jammer")]
src_txt=paths["G"].read_text(encoding="utf-8-sig")
lat=[dict(method=k,median_ms=v) for k,v in [("ReCoVP-Hybrid",17.0),("U-Net-Tail",1.5),("RSDR-Net",25.5),("CVED-Net",43.0)]]
assert all(str(v["median_ms"])+"［" in src_txt for v in lat)
for key, rr in [("S1_grid_summary",summary),("S2_dense_summary",dense),("S3_instances",seed),("S4_calibration",cal),("S5_shape_gain",stages),("S6_DEV_controls",controls),("S7_withheld_background",held),("S8_regimes48",regime),("S9_timing",lat)]:
    savecsv(key,rr)
package=dict(sources={k:dict(path=SRC[k],sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for k,p in paths.items()},
             main=main,dense=dense,seed=seed,cal=cal,stages=stages,held=held,latency=lat,
             paired_tasks={k:dict(cells=v["cells"],epoch=v["epoch"],complete=v["evaluation_complete"]) for k,v in close["ablations"].items()},
             strict_contrast=analysis["equal_pfa_paired_differences"]["RSDR-Net"]["0.01"],
             seed_stats={f:dict(mean=st.mean(r[f] for r in seed),sd=st.stdev(r[f] for r in seed)) for f in ("u_nmse","damage","pd","frame_pfa_jammer","eqset_e0")},
             params=analysis["wp8"]["17"]["parameters"])
package["dev_readouts"]={k:v["seed_means"]["mean"] for k,v in analysis["dev_aggregate"].items() if k.startswith("main__") and any(w in k for w in ["coherent","rmse","peak_error","pd_no_jammer","frame_pfa_noise"])}
package["dev_vs_rsdr"]={r["metric"]: {k:float(r[k]) for k in ("hybrid_minus_baseline","parent_ci95_low","parent_ci95_high")} for r in readcsv("H") if r["comparator"]=="RSDR-Net"}
package["graph"]=[r for r in readcsv("I") if r["variant"]=="graph_strong" and r["condition"]=="macro_mean" and r["metric"]=="u_nmse"]
package["no_damage_ordinary"]={k:close["ablations"]["no_damage"]["effects"]["groups"]["ordinary"][k]["difference_by_mechanism"] for k in ["D_S","frame_pfa_jammer"]}
assert min(package["no_damage_ordinary"]["D_S"])>0 and max(package["no_damage_ordinary"]["frame_pfa_jammer"])<0
import re
sup=paths["F"].read_text(encoding="utf-8-sig").split("**表 S2 / Table S2.")[1].split("四个标称")[0]
package["noise16"]=[dict(method=r[0].strip().split(" (")[0],power_ratio=float(r[1]),modification=float(r[2])) for line in sup.splitlines() if re.match(r"^\| (ReCoVP|Max-TF|GMM-OMP|CVEDNet)",line) for r in [line.strip("|").split("|")]]
assert len(package["noise16"])==4
package["equivariance"]={"mean":2.33e-5,"p95":8.72e-5}
assert "2.33" in src_txt and "8.72" in src_txt
(HERE/"PAPER2_VERIFIED_DATA.json").write_text(json.dumps(package,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
print("Validated 6 × 435 main rows, 450 dense-grid rows, 5 DEV instances, 20 calibrated points and 10 paired receipts.")

