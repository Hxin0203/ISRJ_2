"""Verify the published text, statistical contrasts and figure data against the frozen edition."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path
import fitz
from PIL import Image
from paper_tables import ROOT, V14, paper_tables, read_table


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eqs(s):
    return re.findall(r"\$\$(.*?)\$\$", s, flags=re.S)


def all_citations(body):
    plain=re.sub(r"\$\$.*?\$\$|\$[^$\n]+\$", "", body, flags=re.S)
    return list(dict.fromkeys(int(k) for ids in re.findall(r"\[(\d+(?:,\s*\d+)*)\]", plain)
                              for k in ids.split(",")))


def validate_body(text,zh):
    key="## 参考文献" if zh else "## References"
    body,bib=text.split(key)
    refs=re.findall(r"^\[(\d+)\] (.+)$",bib,re.M)
    ns=list(range(1,25))
    assert [int(i) for i,_ in refs]==ns and all_citations(body)==ns
    assert [int(i) for i in re.findall(r"\\tag\{(\d+)\}",body)]==ns
    assert [int(i) for i in re.findall(r'<a id="E(\d+)">',body)]==ns
    assert len(eqs(body))==24
    assert [int(i) for i in re.findall(r"^## (\d+) ",body,re.M)]==list(range(1,6))
    assert len(re.findall(r"^### 4\.\d+ ",body,re.M))==6
    raw_abstract=body.split("## 摘要" if zh else "## Abstract")[1].split("**")[0].strip()
    assert not re.search(r"\d|%|百分之",raw_abstract)
    intro=body.split("## 1 ",1)[1].split("## 2 ",1)[0]
    assert not re.search(r"[0-9%]",re.sub(r"\[[0-9, ]+\]","",intro))
    methods=body.split("## 2 ",1)[1].split("## 4 ",1)[0]
    assert not re.search(r"\b(?:1800|4096|436|512|256|97|MHz|epoch|seed|dB|600)\b|1,800|4,096|30 MHz|\\times10\^\{-",methods,re.I)
    assert "\u3000" not in text and "RSDR" not in text and "CVEDNet" not in text
    if not zh:
        assert "—" not in text
    order=re.findall(r"!\[[^]]+\]\(([^)]+)\)",body)
    assert [int(re.search(r"/Fig(\d+)",i)[1]) for i in order]==list(range(1,10))
    assert all((ROOT/i).is_file() and (ROOT/i).with_suffix(".pdf").is_file() for i in order)
    for n,tab in paper_tables(zh).items():
        assert tab in body,(n,zh)
    assert len(re.findall(r"^\*\*(?:表|Table) \d+\.",body,re.M))==7
    words=len(re.findall(r"\b[\w]+(?:[-’'][\w]+)*\b",raw_abstract))
    if not zh:
        assert 200<=words<=250
    return {"main_sections":5,"experimental_subsections":6,"equations":24,"tables":7,
            "figures":9,"references":24,"first_citation_order":all_citations(body),
            ("abstract_han_characters" if zh else "abstract_words"):len(re.findall(r"[\u3400-\u9fff]",raw_abstract)) if zh else words}


def validate_numbers(texts):
    t=json.loads((V14/"tables/EDITORIAL_AGGREGATES.json").read_text(encoding="utf8"))
    report=ROOT.parents[1]/"reports/mainline97_replay_20261203/FINAL_512_TABLES.json"
    assert sha(report)=="f5528e01eb61c01476ac8321795a272716a002bea8d34fff257b0ad745d23db3"
    archive=json.loads(report.read_text(encoding="utf8"))
    main={(r["method"],r["stratum"]):r for r in read_table("MAIN_STRATA")}
    m="Hybrid seed97 epoch512"
    fa={(r["method"],int(r["snr"]),int(r["jsr"])):float(r["fa"]) for r in read_table("FIGURE_FRAME_FA")}
    points=[(snr,jsr) for model,snr,jsr in fa if model==m]
    assert len(points)==145
    def triple(j):
        pairs=[(fa[m,*key],fa[j,*key]) for key in points]
        return [sum(x<y for x,y in pairs),sum(x==y for x,y in pairs),sum(x>y for x,y in pairs)]
    wins={j:triple(j) for j in ("UNet17","UNetTail17")}
    assert list(wins.values())==[[92,21,32],[112,16,17]]
    ci=read_table("INDEPENDENT_PAIRED_CI")
    with (ROOT/"source_data/figure9_paired.csv").open(encoding="utf-8-sig",newline="") as f:
        subset=list(csv.DictReader(f))
    assert subset==[r for r in ci if r["comparator"] in ("U-Net","U-Net-Tail")] and len(subset)==16
    for row in subset:
        mid,lo,hi=[float(row[k]) for k in ("difference_pp","ci95_low_pp","ci95_high_pp")]
        assert lo<=mid<=hi
        assert abs(float(row["primary_pct"])-float(row["comparator_pct"])-mid)<1e-12
        if row["metric"]=="detection":
            assert lo>0
        elif row["target"]=="0.02":
            assert lo<0<hi
    checks={}
    def evidence(name,fields):
        values=[str(s) for s in fields]
        for lang,text in texts.items():
            text=text.replace("−","-").replace(",","").replace("\\%","%")
            for s in values:
                assert s.replace(",","").replace("−","-") in text,(name,s,lang)
        checks[name]=values
    def vals(row,fields,factor=1,digits=2):
        return [f"{factor*float(row[c]):.{digits}f}" for c in fields]
    mci={(r["comparator"],r["metric"]):r for r in read_table("MAIN_PAIRED") if r["group"]=="all"}
    evidence("Main paired detection and false alarms",sum([vals(mci[j,k],["model_minus_comparator_mean","ci95_low","ci95_high"],100) for j,k in
             [("UNet17","pd"),("UNet17","frame_pfa_jammer"),("UNetTail17","frame_pfa_jammer")]],[])[0:3]+
             sum([vals(mci[j,"frame_pfa_jammer"],["ci95_low","ci95_high"],100) for j in ("UNet17","UNetTail17")],[]))
    evidence("Full-grid peak frame false alarms", [f"{100*max(fa[j,*p] for p in points):.2f}" for j in (m,"UNet17","UNetTail17")])
    evidence("Independent two-percent contrasts",sum([vals(r,["difference_pp","ci95_low_pp","ci95_high_pp"]) for r in subset if r["target"]=="0.02"],[]))
    evidence("Low and ordinary SNR, dense grid",sum([vals(r,["pd","frame_pfa_jammer"],100) for r in read_table("DENSE_STRATA") if r["method"]==m and r["stratum"] in ("ordinary","extreme")],[]))
    evidence("Width endpoints",sum([vals(r,["pd","frame_pfa_jammer"],100)+vals(r,["sjrif_db"]) for r in read_table("WIDTH_ENERGY") if r["snr"]=="-20" and r["width_samples"] in ("6","72")],[]))
    topics={(int(r["snr"]),int(r["jsr"]),r["readout"]):r for r in read_table("TOPIC_COHERENCE")}
    evidence("Four phase conditions",sum([vals(topics[s,j,k],["phase_rmse_deg"]) for s,j in ((0,20),(0,35),(-20,20),(-30,35)) for k in ("input","output")],[]))
    evidence("Operational and paired-increment peak-frequency error",sum([vals(topics[s,j,k],["peak_error_hz"]) for s,j,k in [(0,35,"input"),(0,35,"output"),(-30,35,"output"),(-30,35,"reference"),(-30,35,"increment")]],[]))
    ab=[r for r in read_table("HISTORICAL_ABLATION_CI") if r["interference_family"]=="ISRRJ" and r["variant"]=="refiner_only" and r["metric"]=="jammed_frame_false_alarm_rate" and r["snr_stratum"] in ("extreme","ordinary")]
    evidence("Matched-retraining ISRRJ ordinary and extreme", sum([vals(r,["variant_minus_full_delta","parent_joint_bootstrap_ci95_low","parent_joint_bootstrap_ci95_high"],100) for r in ab],[]))
    d=[archive[k] for k in ("stage1_diagnostics","final_stage_diagnostics")]
    pair=lambda k:[a[k] for a in d]
    shape=pair("orth_error")
    gain=pair("gain_error")
    total=[a+b for a,b in zip(shape,gain)]
    evidence("Stage decomposition, 2048 parents",[f"{a:.5f}" for a in shape+gain+total]+[f"{100*(1-a[1]/a[0]):.1f}%" for a in (shape,total)])
    wp=t["wp8"]
    for field in ("noise_nmse","u_nmse"):
        vs=[wp[f"stage1_K{k}_learned__{field}"] for k in (4,8,12,16)]
        assert vs==sorted(vs,reverse=(field=="u_nmse"))
    evidence("K sensitivity",[f"{wp[f'stage1_K{k}_noreg__noise_nmse']*100:.2f}%" for k in (4,16)]+[f"{wp[f'stage1_K{k}_learned__u_nmse']:.5f}" for k in (4,16)])
    evidence("Four pulse gates",[f"{t['gate_mean'][k]:.5f}" for k in ("y00","y10","y01","y11")])
    evidence("Numerical equivariance",[f"{t['equivariance']['complex']['mean']*1e7:.2f}"+r"\times10^{-7}",f"{t['equivariance']['complex']['p95']*1e6:.2f}"+r"\times10^{-6}"])
    dist=t["stage_distribution"]
    evidence("DEV stage differences",[f"{100*dist[k]['fraction_negative']:.2f}%" for k in ("u_nmse","damage")]+[f"{dist['damage'][j]:.5f}" for j in ("mean","median")])
    evidence("Epoch comparison for eight seeds",sum([vals(r,["mean","ci95_low","ci95_high"],100,3) for r in read_table("DEV_PAIRED") if r["endpoint_difference"]=="512-256" and r["metric"] in ("pd","frame_pfa_jammer")],[]))
    tm={(r["model"],r["pulses"]):float(r["median_ms"]) for r in read_table("LATENCY")}
    evidence("Frozen latency",[f"{tm[m,'8']:.2f}" for m in ("ReCoVP-Hybrid","UNet-Tail")]+[f"{tm['CVEDNet','64']/tm['ReCoVP-Hybrid','64']:.2f}"])
    evidence("Regularizer at zero evidence and independent-span approximations",
             [f"{1e-4+math.exp(30*math.tanh(2*math.log(9)/30)):.2f}",f"{16/1800*100:.2f}",f"{16/1800*(1+math.log(1800/16))*100:.2f}"])
    return {"matched_comparison_counts_lower_equal_higher":wins,"exact_figure9_rows":len(subset),
            "independent_detection_intervals_above_zero":8,"main_and_paired_tables_checked_from_csv":5,"selected_prose_crosschecks":checks}


def main():
    manifest=(V14/"quality/PUBLICATION_FILES.sha256").read_text(encoding="utf8").splitlines()
    for row in manifest:
        h,path=row.split("  ",1)
        assert sha(V14/path)==h,path
    endpoint=json.loads((ROOT.parent/"PRIMARY_ENDPOINT.json").read_text(encoding="utf8"))
    assert (endpoint["seed"],endpoint["epoch"],endpoint["checkpoint_sha256"])==(97,512,"432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed")
    summary={"frozen_v14_files_verified":len(manifest),"checkpoint_sha256":endpoint["checkpoint_sha256"],"manuscripts":{}}
    texts={}
    for lang,which in (("zh","中文版"),("en","英文版")):
        md=ROOT/("ReCoVP_Hybrid_精简稿_v15_"+which+".md")
        text=md.read_text(encoding="utf8")
        texts[lang]=text
        info=validate_body(text,lang=="zh")
        with fitz.open(md.with_suffix(".pdf")) as doc:
            info["proof_pages"]=len(doc)
            info["minimum_extracted_characters_on_page"]=min(len(p.get_text().strip()) for p in doc)
            assert info["minimum_extracted_characters_on_page"]>240
            for page in doc:
                for w in page.get_text("words"):
                    assert (page.rect+(-2,-2,2,2)).contains(fitz.Rect(w[:4])), (md.name,page.number,w)
        assert json.loads((ROOT/"quality"/f"proof_{lang}.json").read_text(encoding="utf8"))["layout_warnings"]==[]
        summary["manuscripts"][lang]=info
    assert eqs(texts["zh"])==eqs(texts["en"])
    assert re.findall(r"^\[\d+\] (.+)$",texts["zh"],re.M)==re.findall(r"^\[\d+\] (.+)$",texts["en"],re.M)
    for path in sorted((ROOT/"figures").glob("*.png")):
        with Image.open(path) as im:
            assert all(abs(k-600)<0.01 for k in im.info["dpi"])
        if re.fullmatch(r"Fig[3-8]\.png",path.name):
            for suffix in (".png",".pdf"):
                assert sha(path.with_suffix(suffix))==sha((V14/"figures"/path.name).with_suffix(suffix))
    summary["numbers"]=validate_numbers(texts)
    for row in read_table("HISTORICAL_ABLATION_CI"):
        assert row["training_seed"]=="17" and row["epoch"]=="256"
    p=ROOT/"quality/edition_check.json"
    p.write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf8",newline="\n")
    print([(k,v["proof_pages"],v.get("abstract_words",v.get("abstract_han_characters"))) for k,v in summary["manuscripts"].items()])
    print("Input manifest verified",len(manifest),"figure contrasts",summary["numbers"]["exact_figure9_rows"])


if __name__=="__main__":
    main()
