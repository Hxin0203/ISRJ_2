"""Render the dated report figures from the two archived server summaries."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
    if any(f.name == font for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = font
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10, "axes.titlelocation": "left"})
j = json.loads((ROOT / "snapshot.json").read_text("utf-8"))
old = {"stage1_only":256, "refiner_only":256, "alpha_one":154, "no_damage":34,
       "no_pc":193, "no_tail":134, "no_aux":36, "leave_ISDRJ":30,
       "leave_ISRRJ":88, "leave_ISCRJ":100}
blue, orange, green = "#236b8e", "#bb6433", "#397d65"

def save(fig, name):
    fig.savefig(ROOT / name, dpi=185, bbox_inches="tight", facecolor="white")
    plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
names = list(old)
now = np.array([j["training"][n]["epoch"] for n in names])
before = np.array(list(old.values()))
ax.barh(names, before, color="#b7c9d2", label="00:40 UTC 已保存")
ax.barh(names, now-before, left=before, color=blue, label="至 02:44 UTC 新增")
for i,n in enumerate(now):
    ax.text(n+2,i,str(n),va="center",fontsize=9)
ax.axvline(256,color="#777777",lw=.8,ls=":")
ax.invert_yaxis()
ax.set(xlim=(0,278),xlabel="已保存训练轮次（计划每项 256 轮）",title="十项独立重训的实际进度")
ax.legend(loc="lower right",frameon=False)
save(fig,"01_training.png")

groups = ["extreme","ordinary","positive"]
labels = ["极端 SNR","普通 SNR","正 SNR"]
models = ["Hybrid17","stage1_only","refiner_only"]
display = ["完整 Hybrid","仅第一阶段","仅精修器"]
frame = pd.DataFrame(j["conditions"],columns=["model","snr_db","jsr_db","metric","value"])
frame["group"] = np.select([frame.snr_db < -20,frame.snr_db <= 0],groups[:2],groups[2])
table = frame.pivot(index=["snr_db","jsr_db","model","group"],columns="metric",values="value")
assert len(table)==435 and np.isfinite(table.to_numpy()).all()
table.to_csv(ROOT/"逐工况恢复结果.csv",encoding="utf-8-sig",float_format="%.10g")
avg=frame.groupby(["model","group","metric"]).value.mean()
fig,axes=plt.subplots(1,2,figsize=(9.3,3.8),layout="constrained")
for ax,metric,title in zip(axes,["E_U","D_S"],["整段恢复误差  $E_U$","目标增量损伤  $D_S$"]):
    for i,(m,caption,color) in enumerate(zip(models,display,[blue,orange,green])):
        vals=[avg[m,g,metric] for g in groups]
        offset=(i-1)*.15
        ax.scatter(np.arange(3)+offset,vals,s=64,marker=["o","s","^"][i],label=caption,color=color,zorder=4)
    ax.set(yscale="log",xticks=range(3),xticklabels=labels,xlim=(-.40,2.40),title=title)
    ax.grid(axis="y",which="major",alpha=.24)
    ax.set_ylabel("条件均值 · 对数标尺")
axes[0].legend(frameon=False,fontsize=9,loc="upper left",bbox_to_anchor=(0,-.22),ncol=2)
save(fig,"02_reconstruction.png")

def diff(m,g,k):
    return np.mean(j["results"][m]["groups"][g][k]["difference_by_mechanism"])
for g in groups:
    for m in models[1:]:
        for k in ["E_U","D_S"]:
            assert np.isclose(avg[m,g,k]-avg["Hybrid17",g,k],diff(m,g,k))

fig,axes=plt.subplots(1,2,figsize=(9.3,3.45),layout="constrained")
for ax,k,title in zip(axes,["pd_eq_0.05","fa_eq_0.05"],["检测概率差","实测帧虚警率差"]):
    for i,(m,caption,col) in enumerate(zip(models[1:],display[1:],[orange,green])):
        vals=[100*diff(m,g,k) for g in groups]
        ax.barh(np.arange(3)+(i-.5)*.30,vals,height=.25,color=col,label=caption)
    ax.axvline(0,color="#555555",lw=1)
    ax.set(yticks=range(3),yticklabels=labels,title=title,xlabel="重训变体 − 完整 Hybrid（百分点）")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.18)
axes[0].legend(frameon=False,fontsize=9,loc="upper left",bbox_to_anchor=(0,-.22),ncol=2)
save(fig,"03_calibrated.png")

rows = json.loads((ROOT/"main_summary.json").read_text("utf-8"))
main = pd.DataFrame(rows,columns=["model","group","metric","value","entries"])
fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout="constrained")
order=["Hybrid67","UNet17","UNetTail17","Max-TF","CVEDNet"]
for ax,g,title in zip(axes,groups[:2],labels[:2]):
    for i,(metric,caption,color) in enumerate(zip(["E_U","D_S"],["整段恢复误差","目标增量损伤"],[blue,orange])):
        part=main[(main.group==g)&(main.metric==metric)].set_index("model").loc[order]
        assert (part.entries == {"extreme":75,"ordinary":195}[g]).all()
        ax.scatter(part.value,np.arange(len(order))+(i-.5)*.25,marker=["o","s"][i],label=caption,color=color,s=46)
    ax.set(yticks=np.arange(len(order)),yticklabels=order,xscale="log",title=title,xlabel="分组均值（对数标尺）")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.20)
axes[1].legend(frameon=False,fontsize=8,loc="upper left",bbox_to_anchor=(0,-.20),ncol=2)
save(fig,"04_main.png")