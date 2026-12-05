"""Render the observation design and the two measured operating-point contrasts."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
SOURCE = ROOT / "source_data" / "figure9_paired.csv"
COLORS = ("#195477", "#A94C21")
MODELS = ("U-Net", "U-Net-Tail")


def save(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label in fig.findobj(Text):
        if not label.get_visible() or not label.get_text().strip():
            continue
        bounds = label.get_window_extent(renderer)
        if not fig.bbox.padded(1).contains(bounds.x0, bounds.y0) or not fig.bbox.padded(1).contains(bounds.x1, bounds.y1):
            raise ValueError(f"{name} label extends outside the figure: {label.get_text()}")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, facecolor="white")
    plt.close(fig)


def font_style(zh):
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"] if zh else ["DejaVu Sans"],
                         "font.size": 9, "pdf.fonttype": 42, "mathtext.fontset": "stix",
                         "axes.unicode_minus": False, "axes.linewidth": .65})


def observations(zh):
    font_style(zh)
    fig, ax = plt.subplots(figsize=(7.05, 2.64))
    fig.subplots_adjust(left=.015,right=.985,bottom=.04,top=.98)
    ax.set(xlim=(0,10),ylim=(0,4)); ax.axis("off")
    ax.text(5,3.65,"每类干扰均使用同一父场景的四种观测" if zh else "Four observations of the same parent in each interference family",
            ha="center",va="center",weight="bold",color="#243841",fontsize=11)
    for x,t in [(4,"无目标" if zh else "Target absent"),(7.85,"有目标" if zh else "Target present")]:
        ax.text(x,2.94,t,ha="center",va="center",fontsize=10)
    for y,t in [(2.18,"无干扰" if zh else "Unjammed"),(1.14,"受扰" if zh else "Jammed")]:
        ax.text(.28,y,t,va="center",color="#344b58")
    for x,y,sub,term in [(4,2.18,"00",r"E"),(7.85,2.18,"10",r"S+E"),(4,1.14,"01",r"J+E"),(7.85,1.14,"11",r"S+J+E")]:
        ax.add_patch(FancyBboxPatch((x-1.63,y-.34),3.26,.68,boxstyle="round,pad=.05,rounding_size=.05",
                                    facecolor="#edf3f5" if x==4 else "#e6eff1",edgecolor="#829ba4",lw=.8))
        ax.text(x,y,"$Y_{"+sub+"}="+term+"$",ha="center",va="center",fontsize=15,color="#253843")
    ax.text(5,.34,"直接转发 (ISDRJ)     重复转发 (ISRRJ)     循环转发 (ISCRJ)" if zh else
            "Direct (ISDRJ)           Repetitive (ISRRJ)           Cyclic (ISCRJ)",ha="center",va="center",color="#4f626b")
    save(fig, "Fig1_observations_" + ("zh" if zh else "en"))


def paired(zh, rows):
    font_style(zh)
    fig,axes=plt.subplots(1,2,figsize=(7.65,3.45),sharey=True)
    fig.subplots_adjust(left=.119,right=.981,bottom=.245,top=.86,wspace=.23)
    targets=(.01,.02,.05,.10)
    for ax, metric, heading in zip(axes, ("detection","jammed_frame_false_alarm"),
            ("(a) 检测率" if zh else "(a) Detection", "(b) 实测受扰帧虚警率" if zh else "(b) Frame false alarms")):
        ax.set_title(heading,loc="left",pad=6,fontsize=10,weight="bold")
        ax.axvline(0,color="#62717a",lw=.8,ls=(0,(3,2)),zorder=1)
        ax.set_axisbelow(True); ax.grid(axis="x",color="#e0e5e8",lw=.55)
        for offset,model,marker,color in zip((-.13,.13),MODELS,("o","s"),COLORS):
            for y,target in enumerate(targets):
                r=next(r for r in rows if r["metric"]==metric and r["comparator"]==model and float(r["target"])==target)
                mid,lo,hi=(float(r[k]) for k in ("difference_pp","ci95_low_pp","ci95_high_pp"))
                ax.errorbar(mid,y+offset,xerr=[[mid-lo],[hi-mid]],fmt=marker,color=color,
                            mfc=color if model==MODELS[0] else "white",mec=color,ms=4.8,lw=1.2,capsize=2.2)
        if metric=="detection":ax.set(xlim=(-.7,15.7),xticks=(0,3,6,9,12,15))
        else:ax.set(xlim=(-.73,1.93),xticks=(-.5,0,.5,1,1.5))
        ax.set(yticks=range(len(targets)),yticklabels=[f"{t:.0%}" for t in targets],ylim=(3.48,-.48))
        ax.spines[["right","top"]].set_visible(False)
        ax.set_xlabel("配对差 (百分点)" if zh else "Paired difference (percentage points)",fontsize=9)
    axes[0].set_ylabel("校准目标" if zh else "Calibration target")
    handles=[Line2D([],[],marker=m,ls="-",lw=1.2,color=c,mfc=c if i==0 else "white",ms=5,
                    label="Hybrid − "+mname) for i,(mname,m,c) in enumerate(zip(MODELS,("o","s"),COLORS))]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.51,.005),frameon=False,ncol=2)
    save(fig,"Fig9_independent_ci_"+("zh" if zh else "en"))


if __name__=="__main__":
    with SOURCE.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    assert len(rows)==16 and {r["comparator"] for r in rows}==set(MODELS)
    OUT.mkdir(exist_ok=True)
    for zh in (True,False):
        observations(zh)
        paired(zh,rows)
