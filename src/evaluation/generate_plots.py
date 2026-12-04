"""Generate presentation-ready evaluation figures from saved metrics."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


PALETTE = ("#0071C5", "#0B4778", "#688CB0", "#8796A5", "#479ADA", "#52B8F2")
SHORT = {
    "YOLO11s Balanced": "11s Balanced", "YOLO11s + TinyCNN": "11s + TinyCNN",
    "YOLO11s + ResNet18": "11s + ResNet18", "YOLO11s Hard Negative": "YOLO11s Fine-Tuned",
    "YOLO11s More Ordinary": "11s More Ordinary",
}
SRC = Path(__file__).resolve().parents[1]


def label(name):
    return SHORT.get(name, name)


def style(dark):
    background, ink, grid = ("#081B30", "#E1F0FC", "#304D69") if dark else ("#FFFFFF", "#12334D", "#D7E4EF")
    plt.rcParams.update({
        "figure.facecolor": background, "axes.facecolor": background, "savefig.facecolor": background,
        "text.color": ink, "axes.labelcolor": ink, "axes.titlecolor": ink, "axes.edgecolor": grid,
        "xtick.color": ink, "ytick.color": ink, "grid.color": grid, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 13, "axes.titlesize": 19, "axes.titleweight": "bold",
        "legend.frameon": False, "figure.constrained_layout.use": True, "svg.fonttype": "none",
        "pdf.fonttype": 42, "axes.axisbelow": True,
    })


def save(fig, folder, name):
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(folder/f"{name}.{suffix}", dpi=300)
    plt.close(fig)


def note(ax, text):
    ax.set_axis_off()
    ax.text(.5,.53,text,ha="center",va="center",transform=ax.transAxes,wrap=True,fontsize=15)


def bar(folder, key, title, xlabel, models, colors, final, number_format, maximum=None):
    fig,ax=plt.subplots(figsize=(11,6))
    values=[row[key] for row in models.values()]
    bars=ax.barh(list(map(label,models)),values,color=[colors[name] for name in models])
    ax.bar_label(bars,labels=[number_format.format(v) for v in values],padding=6,fontsize=12)
    ax.set_xlim(0,maximum if maximum is not None else max(values)*1.23)
    ax.invert_yaxis()
    ax.grid(axis="x")
    if key == "ordinary_fpr":
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title=title,xlabel=xlabel)
    for tick,name in zip(ax.get_yticklabels(),models):
        if name==final:
            tick.set_weight("bold")
    save(fig,folder,key)


def charts(folder, doc, pipeline):
    models={name: row for name, row in doc["models"].items() if name != "YOLO11n"}
    names=list(models)
    final=doc["settings"]["final_model"]
    colors={name:PALETTE[i%len(PALETTE)] for i,name in enumerate(names)}
    colors[final]="#0086E6"
    fig,ax=plt.subplots(figsize=(13,6.6))
    x=np.arange(len(names))
    for delta,key,hatch in zip((-.24,0,.24),("precision","recall","f1"),("","///","...")):
        values=[models[name][key] for name in names]
        bars=ax.bar(x+delta,values,.24,label=key.upper() if key=="f1" else key.title(),
                    color=[colors[name] for name in names],hatch=hatch,edgecolor="#A9CCE8",linewidth=.45)
        ax.bar_label(bars,labels=[f"{v:.2f}" for v in values],fontsize=9,padding=3)
    ax.legend(ncols=3,loc="upper center",fontsize=11)
    ax.set_xticks(x,list(map(label,names)),rotation=14,ha="right")
    ax.set(ylim=(0,1.12),ylabel="Score",title="Model Architecture Comparison")
    ax.grid(axis="y")
    save(fig,folder,"architecture")
    bar(folder,"fps","Inference Speed Comparison","Image throughput (FPS, batch 1)",models,colors,final,"{:.1f}")
    bar(folder,"size_mb","Model Size Comparison","Checkpoint size (MB)",models,colors,final,"{:.1f}")
    bar(folder,"ordinary_fpr","False Positive Rate Comparison","Ordinary vehicles alerted as emergency",
        models,colors,final,"{:.2%}",max(m["ordinary_fpr"] for m in models.values())*1.35)
    fig,ax=plt.subplots(figsize=(11,6.3))
    offsets=[(7,8),(-105,-17),(6,-13),(8,8),(5,-18),(7,8)]
    for i,(name,model) in enumerate(models.items()):
        ax.scatter(model["fps"],model["f1"],s=175 if name==final else 105,marker="D" if name==final else "o",
                   c=colors[name],edgecolor="#D2E9F9",zorder=4)
        ax.annotate(label(name),(model["fps"],model["f1"]),xytext=offsets[i%len(offsets)],
                    textcoords="offset points",fontsize=10)
    ax.set(xlim=(0,max(m["fps"] for m in models.values())*1.30),ylim=(0,1),
           xlabel="Image throughput (FPS, batch 1)",ylabel="Emergency vehicle F1",
           title="Accuracy vs. Throughput")
    ax.grid()
    save(fig,folder,"accuracy-throughput")

    fig,ax=plt.subplots(figsize=(11,6.5))
    for name in names:
        model=models[name]
        ax.plot(model["pr_recall"],model["pr_precision"],label=label(name),color=colors[name],
                linewidth=3.1 if name==final else 2,linestyle="--" if "+" in name else "-")
    ax.set(xlim=(0,1),ylim=(0,1.05),xlabel="Recall",ylabel="Interpolated precision",
           title="Precision–Recall Curve  |  Emergency vehicle · IoU 0.50")
    ax.grid()
    ax.legend(loc="lower left",ncols=2,fontsize=10)
    save(fig,folder,"precision-recall")

    fig,axes=plt.subplots(2,3,figsize=(14,9))
    first=None
    for ax,name in zip(axes.flat,names):
        matrix=np.array(models[name]["matrix"],float)
        normalized=matrix/np.maximum(matrix.sum(axis=1,keepdims=True),1)
        first=ax.imshow(normalized,vmin=0,vmax=1,cmap="Blues")
        for (i,j),v in np.ndenumerate(matrix):
            ax.text(j,i,f"{int(v):,}",ha="center",va="center",
                    color="white" if normalized[i,j]>.52 else "#12334D",fontsize=11)
        labels=models[name]["matrix_labels"]
        ax.set_xticks(range(len(labels)),labels,rotation=16,ha="right",fontsize=9)
        ax.set_yticks(range(len(labels)),labels,fontsize=9)
        ax.set_title(label(name),fontsize=14)
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    fig.supxlabel("Predicted class")
    fig.supylabel("Ground-truth class")
    fig.suptitle("Confusion Matrices  |  Box counts and row-normalized shading",fontsize=20)
    fig.colorbar(first,ax=axes.ravel().tolist(),shrink=.72,pad=.02,label="Fraction of ground-truth row")
    save(fig,folder,"confusion-matrices")

    fig,ax=plt.subplots(figsize=(10.5,5.3))
    latencies=[e["ttal_ms"] for e in pipeline["ttal"]["events"] if e["status"]=="measured"]
    ax.set_title("Time-to-Alert Latency Distribution")
    if latencies:
        ax.hist(latencies,bins="auto",color="#0086E6")
        ax.set(xlabel="Time from first visible flash to alert (ms)",ylabel="Events")
    else:
        note(ax,"Not available\nNo independently reviewed flash onsets with matched timing traces.")
    save(fig,folder,"ttal-distribution")

    fig,axes=plt.subplots(len(pipeline["videos"]),1,figsize=(12,8),squeeze=False)
    for ax,row in zip(axes.flat,pipeline["videos"]):
        times=row["timestamps"]
        pred=np.asarray(row["predictions"],int)
        truth=np.asarray([float(row["truth"][str(i)]) if str(i) in row["truth"] else np.nan
                          for i in range(len(times))])
        ax.step(times,pred,where="post",color="#0086E6",label="Pipeline")
        ax.step(times,truth,where="post",color="#E4A946",label="Reviewed ground truth")
        onsets=np.flatnonzero((pred==1) & (np.r_[0,pred[:-1]]==0))
        for index in onsets:
            ax.axvline(times[index],color="#0086E6",alpha=.32,linewidth=1)
        ax.set(yticks=[0,1],yticklabels=["Clear","Alert"],ylim=(-.25,1.28))
        ax.set_title(Path(row["clip"]).stem.replace("-"," ").title(),loc="left",fontsize=13)
        if not row["truth"]:
            ax.text(.99,.88,"Ground truth unavailable",transform=ax.transAxes,ha="right",fontsize=10)
    axes.flat[-1].set_xlabel("Video presentation time (s)")
    axes.flat[0].legend(loc="upper center",ncols=2,fontsize=10)
    fig.suptitle("Emergency Detection Timeline",fontsize=20)
    save(fig,folder,"emergency-timeline")

    fig,axes=plt.subplots(2,2,figsize=(11,6))
    frame=pipeline["frame_metrics"] or {}
    fps=(pipeline["benchmark"] or {}).get("fps")
    ttal=(pipeline["ttal"]["milliseconds"] or {}).get("p95")
    values=[("Time-to-alert · P95",ttal,"{:.0f} ms"),("Pipeline throughput",fps,"{:.2f} FPS"),
            ("Active-vehicle F1 · frames",frame.get("f1"),"{:.3f}"),("False positive rate · frames",frame.get("fpr"),"{:.2%}")]
    for ax,(title,value,fmt) in zip(axes.flat,values):
        ax.set_title(title,fontsize=15)
        note(ax, "Not available" if value is None else fmt.format(value))
    fig.suptitle("Pipeline Performance Summary",fontsize=21)
    save(fig,folder,"pipeline-summary")


def training(folder, model_doc):
    cfg=model_doc["settings"]
    shown=[name for name in model_doc["models"] if name != "YOLO11n"]
    colors={name:PALETTE[i%len(PALETTE)] for i,name in enumerate(shown)}
    colors[cfg["final_model"]]="#0086E6"
    runs={name:(SRC/weights).parents[1]/"results.csv"
          for name,weights in cfg["models"] if name == "YOLO11s Balanced"}
    series={}
    for name,path in runs.items():
        if path.is_file():
            with path.open() as stream:
                series[name]=[{k.strip():v for k,v in row.items()} for row in csv.DictReader(stream)]
    if not series:
        return
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    groups=[("train/box_loss","Training box loss"),("train/cls_loss","Training class loss"),
            ("val/box_loss","Validation box loss"),("metrics/mAP50-95(B)","Validation mAP50–95"),
            ("metrics/precision(B)","Validation precision"),("metrics/recall(B)","Validation recall")]
    for ax,(key,title) in zip(axes.flat,groups):
        for name,rows in series.items():
            if rows and key in rows[0]:
                ax.plot([int(r["epoch"]) for r in rows],[float(r[key]) for r in rows],
                        label=label(name),color=colors[name],linewidth=2)
        ax.set(title=title,xlabel="Epoch")
        ax.grid()
    handles,names=axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles,names,loc="outside upper center",ncols=4,fontsize=10)
    save(fig,folder,"training-curves")


def generate(run):
    model_doc=json.loads((run/"models.json").read_text())
    pipeline=json.loads((run/"pipeline.json").read_text())
    for name in ("light","dark"):
        folder=run/"plots"/name
        folder.mkdir(parents=True,exist_ok=True)
        style(name=="dark")
        charts(folder,model_doc,pipeline)
        training(folder,model_doc)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    generate(parser.parse_args().out)
