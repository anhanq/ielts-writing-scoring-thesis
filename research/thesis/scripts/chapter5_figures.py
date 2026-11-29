"""Rebuild the eight Chapter 5 graphics from the frozen thesis data."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, FuncNorm
from matplotlib.patches import Rectangle, Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "thesis/generated"
OUT = ROOT / "thesis/figures/chapter5"
ST = ROOT / "experiments/student_training"
MASS = ROOT / "experiments/mass_generation"
EVAL = ST / "locked_student_evaluation_v1"
BLUE, ORANGE, TEAL, PURPLE = "#265985", "#B7501B", "#18776C", "#79518A"
INK, GREY = "#253240", "#596776"
BANDS = np.arange(2., 9.1, .5)
plt.rcParams.update({"font.size":10, "axes.labelsize":10, "axes.titlesize":11,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#9DA8B0","axes.labelcolor":INK,"text.color":INK,
                     "xtick.color":INK,"ytick.color":INK,"axes.axisbelow":True,
                     "grid.color":"#DBE2E6","grid.linewidth":.6,"legend.frameon":False,
                     "savefig.facecolor":"white", "font.family":"DejaVu Sans"})

def read(path):
    return json.loads(path.read_text())

def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def tex_rows(name):
    return [line.rstrip(" \\").split(" & ") for line in (G / (name+"_rows.tex")).read_text().splitlines()]

def save(fig, name):
    fig.savefig(OUT / (name+".png"),dpi=240,bbox_inches="tight",pad_inches=.08)
    plt.close(fig)

def distribution(arms, test):
    fig, ax = plt.subplots(figsize=(8,3.65), layout="constrained")
    samples = [arms["A"],arms["B"],arms["C"],test]
    hists = [Counter(r.get("overall",r.get("reference")) for r in group) for group in samples]
    assert hists[0]==hists[1]
    table = tex_rows("rounding")
    assert all(hists[1][float(b)]==int(bup) and hists[2][float(b)]==int(cup)
               for b,bup,_,cup,_ in table)
    for i,(c,group,hist,label) in enumerate(zip([BLUE,"#A9C9DB",ORANGE,TEAL],samples,hists,
            ["A · Kaggle (541)","B · Matched synthetic (541)","C · Full synthetic (1,245)","Cambridge test (52)"])):
        assert sum(hist[b] for b in BANDS)==len(group)
        ax.bar(BANDS+(i-1.5)*.098,[100*hist[b]/len(group) for b in BANDS],width=.093,
               color=c,label=label,edgecolor=INK if i==1 else "none",linewidth=.35)
    ax.set(xticks=BANDS,xticklabels=[f"{v:g}" for v in BANDS],xlabel="Task 2 overall band",ylabel="Essays within set (%)")
    ax.grid(axis="y"); ax.legend(ncol=2,loc="upper left",fontsize=9)
    save(fig,"05-06-band-distributions")

def predictions(test, scores):
    fig, axs=plt.subplots(2,3,figsize=(8,5.7),sharex=True,sharey=True,layout="constrained")
    ref=np.array([r["reference"] for r in test])
    models=[("modernbert","ModernBERT",BLUE),("gliclass","GLiClass",TEAL)]
    for row,(key,title,color) in enumerate(models):
        for col,arm in enumerate("ABC"):
            ax=axs[row,col]; run=f"{key}_{arm}"
            pred=np.array([r["predictions"][run] for r in test])
            mae=np.abs(pred-ref).mean()
            assert abs(mae-scores[run]["mae"])<1e-7 and min(pred)>=2.75 and max(pred)<=9.15
            ax.plot([2,9.2],[2,9.2],color=GREY,lw=1,ls="--",zorder=1)
            ax.scatter(ref,pred,s=18,color=color,alpha=.62,edgecolors="white",linewidths=.25)
            ax.set(xlim=(2.75,9.15),ylim=(2.75,9.15),xticks=[3,4,5,6,7,8,9],yticks=[3,4,5,6,7,8,9],aspect="equal")
            ax.set_title(f"{title} · {arm}",loc="left")
            ax.text(.05,.94,f"MAE {mae:.3f}",transform=ax.transAxes,va="top",fontsize=9)
            ax.grid(alpha=.68)
    fig.supxlabel("Published Cambridge band",fontsize=11)
    fig.supylabel("Predicted band (unrounded)",fontsize=11)
    save(fig,"05-07-cambridge-predictions")

def contrasts():
    fig,ax=plt.subplots(figsize=(7.6,3.1),layout="constrained")
    rows=tex_rows("student_contrast")
    for i,(label,*cells) in enumerate(rows):
        for j,(cell,clr,shape) in enumerate(zip(cells,[BLUE,TEAL],["o","s"])):
            v,lo,hi=map(float,re.findall(r"[+-]\d+\.\d+",cell)); y=2-i+(.14 if j==0 else -.14)
            ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt=shape,color=clr,capsize=4,lw=1.8,ms=6)
            ax.text(.323,y,f"{v:+.3f}  [{lo:+.3f}, {hi:+.3f}]",va="center",fontsize=9,color=clr)
    ax.axvline(0,color=GREY,ls="--",lw=1)
    ax.set(xlim=(-.30,.66),ylim=(-.45,2.65),yticks=[2,1,0],yticklabels=[r[0].replace(" minus "," − ") for r in rows],xticks=np.arange(-.3,.31,.1))
    ax.spines["bottom"].set_bounds(-.3,.3)
    ax.set_xlabel("Difference in Cambridge MAE (band)",loc="left")
    ax.text(.323,2.48,"Difference  [95% CI]",size=9,weight="bold")
    fig.legend(handles=[Line2D([],[],marker=m,color=c,label=l) for l,c,m in [("ModernBERT",BLUE,"o"),("GLiClass",TEAL,"s")]],loc="outside upper left",ncol=2)
    save(fig,"05-08-paired-mae")

def generation(mass_rows):
    pairs=defaultdict(dict); matrix=np.zeros((15,15),dtype=int)
    for b in range(1,8):
        cohort=f"batch_{b:03d}"
        folder=MASS / ("v2" if b==1 else "v3") / cohort
        if b==7: folder=folder/"waves/wave_001"
        for job in read(folder/"plan_PRIVATE.json")["jobs"]:
            rid=job["review_id"]
            if rid not in mass_rows: continue
            r=mass_rows[rid]; t=float(job.get("target",job.get("target_band")))
            assert r["cohort"]==cohort and t in BANDS and r["overall"] in BANDS
            matrix[int(2*t-4),int(2*r["overall"]-4)]+=1
            if b==1: pairs[job["pair_id"]][job["arm"]]=(abs(r["mean_raw"]-t),r["numerical_label_source"])
    assert matrix.sum()==880 and len(pairs)==40
    for i,(_,_,kept,achieved) in enumerate(tex_rows("mass_band")):
        assert (matrix[i,:].sum(),matrix[:,i].sum())==(int(kept),int(achieved))
    return pairs,matrix

def dumbbell(pairs):
    ordered=sorted(pairs)
    values=np.array([[pairs[k][s][0] for s in "BC"] for k in ordered])
    assert np.allclose(values.mean(axis=0),[1.2625,.8]) and np.sum(values[:,1]<values[:,0])==32
    source_colors={"examiner":ORANGE,"gemini_provisional":BLUE}
    fig,axs=plt.subplots(1,2,sharex=True,figsize=(8.0,5.35),layout="constrained")
    for part,ax in enumerate(axs):
        ids=ordered[20*part:20*part+20]
        for y,k in enumerate(ids):
            points=pairs[k]
            ax.plot([points["B"][0],points["C"][0]],[y-.1,y+.1],color="#84929B",lw=1)
            for arm,dy,marker in [("B",-.1,"o"),("C",.1,"D")]:
                x,source=points[arm]
                ax.scatter(x,y+dy,s=28,marker=marker,facecolor="white" if arm=="B" else source_colors[source],
                           edgecolor=source_colors[source],lw=1.2,zorder=3)
        ax.set(yticks=range(20),yticklabels=ids,ylim=(19.7,-.7),xlim=(-.13,values.max()+.2))
        ax.tick_params(axis="y",labelsize=8,length=0);ax.grid(axis="x")
    handles=[Line2D([],[],marker=m,ls="",mfc=f,mec=INK,label=t) for m,f,t in [("o","white","Band-only"),("D",INK,"Controlled")]]
    handles+= [Patch(color=c,label=t) for c,t in [(BLUE,"Gemini label"),(ORANGE,"Study-rater label")]]
    fig.legend(handles=handles,loc="outside upper center",ncol=4,fontsize=9)
    fig.supxlabel("Absolute distance from requested band (raw four-criterion mean)",fontsize=10)
    save(fig,"05-03-paired-generations")

def heatmap(matrix):
    fig,ax=plt.subplots(figsize=(7.45,6.0),layout="constrained")
    cmap=LinearSegmentedColormap.from_list("density",["#FBFBF9","#D1E5E7","#71B0B6","#21717D","#123E51"])
    norm=FuncNorm((np.log1p,np.expm1),vmin=0,vmax=matrix.max())
    im=ax.imshow(matrix,cmap=cmap,norm=norm,origin="lower")
    for i,j in zip(*matrix.nonzero()):
        v=matrix[i,j]
        ax.text(j,i,str(v),ha="center",va="center",size=8.3,color="white" if norm(v)>.63 else INK)
    for n in range(15):
        ax.add_patch(Rectangle((n-.49,n-.49),.98,.98,fill=False,edgecolor="#716954",linewidth=.95))
    ax.set(xticks=range(15),yticks=range(15),xticklabels=[f"{v:g}" for v in BANDS],yticklabels=[f"{v:g}" for v in BANDS],
           xlabel="Achieved band (rounded Task 2 overall)",ylabel="Requested band")
    cb=fig.colorbar(im,ax=ax,shrink=.77,pad=.035,ticks=[v for v in (0,1,3,7,15,31,63) if v<=matrix.max()])
    cb.set_label("Retained essays")
    save(fig,"05-04-target-heatmap")

def tn14():
    d=read(ROOT/"experiments/score_spectrum_qualification/v1/medium_analysis_run_01/metrics.json")
    rows=d["paired_records_PRIVATE"]
    assert len(rows)==len({r["review_id"] for r in rows})==66
    fig,axs=plt.subplots(1,2,figsize=(8,3.85),sharex=True,sharey=True,layout="constrained")
    for ax,key,title,color in zip(axs,["DESCRIPTOR_DERIVED","EMPIRICAL_PROFILE"],["Descriptor cards","Profile only"],[TEAL,BLUE]):
        subset=[r for r in rows if r["branch"]==key]
        assert subset
        ax.plot([2,9],[2,9],color=GREY,ls="--",lw=1)
        for t in sorted({r["target_stratum"] for r in subset}):
            yy=np.array(sorted(r["examiner_mean"] for r in subset if r["target_stratum"]==t))
            for y,n in Counter(yy).items():
                offsets=(np.arange(n)-(n-1)/2)*.115
                ax.scatter(t+offsets,[y]*n,s=16,color=color,alpha=.78,edgecolors="white",linewidths=.4,zorder=3)
            ax.scatter(t,yy.mean(),marker="_",color="#9D370C",s=230,linewidths=2.6,zorder=4)
            record=next(s for s in d["target_strata"] if s["branch"]==key and s["target"]==t)
            assert np.isclose(yy.mean(),record["examiner_mean"])
        ax.set_title(f"{title} (n = {len(subset)})",loc="left")
        ax.set(xticks=list(range(2,10)),yticks=list(range(2,10)),xlim=(1.65,9.35),ylim=(1.7,9.4))
        ax.grid(alpha=.55)
    fig.legend(handles=[Line2D([],[],color="none",marker="o",mfc=GREY,mec="none",label="One audited essay"),
                        Line2D([],[],color="#9D370C",lw=2.6,label="Stratum mean"),
                        Line2D([],[],color=GREY,ls="--",label="Exact target")],loc="outside upper center",ncol=3,fontsize=9)
    fig.supxlabel("Requested band",fontsize=10);fig.supylabel("Study-rater score (raw criterion mean)",fontsize=10)
    save(fig,"05-02-tn14-audit")

def scorers():
    path=ROOT/"experiments/scorer_validation/claude_gemini_existing24/v1/claude_gui/review_20261123/comparison_PRIVATE.csv"
    with path.open() as f: rows=list(csv.DictReader(f))
    assert len({r["review_id"] for r in rows})==24
    fig,axs=plt.subplots(1,2,figsize=(8,3.9),sharex=True,sharey=True,layout="constrained")
    for ax,key,title,color,mae in zip(axs,["gemini_high","claude_gui_high"],["Gemini API High","Claude GUI High"],[TEAL,BLUE],[.271,.380]):
        data=[(float(r["examiner_"+t]),float(r[key+"_"+t])) for r in rows for t in ["TR","CC","LR","GRA"]]
        counts=Counter(data)
        actual=np.mean([abs(x-y) for x,y in data])
        assert len(data)==96 and abs(actual-mae)<.0005
        ax.plot([1,9],[1,9],color=GREY,ls="--",lw=1)
        for (x,y),n in counts.items():
            ax.scatter(x,y,s=28+16*n,facecolor=color,edgecolor="white",lw=.4,zorder=3)
            if n>=3: ax.text(x,y,str(n),ha="center",va="center",fontsize=7,color="white",zorder=4)
        ax.set_title(f"{title}   ·   MAE {actual:.3f}",loc="left")
        ax.set(xlim=(1.65,9.45),ylim=(1.65,9.45),xticks=range(2,10),yticks=range(2,10),aspect="equal")
        assert all(min(pair)>=2 for pair in data)
        ax.grid(alpha=.6)
    fig.supxlabel("Study-rater criterion score",fontsize=10);fig.supylabel("Model criterion score",fontsize=10)
    save(fig,"05-05-calibration")

def writing_style(arms):
    with (ROOT/"data/ielts_writing_seed/corpus/frozen/v3/unified_seed_essays.csv").open() as f:
        seed=[{"overall":float(r["band_exact"]),"essay":r["essay"]} for r in csv.DictReader(f) if r["authorship_type"]=="learner_essay" and r["band_exact"]]
    source=[arms["A"],arms["B"],seed]; expected=tex_rows("style")
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    labs=[]
    for i,(lo,hi) in enumerate([(3,5.5),(6,6.5),(7,7.5),(8,9)]):
        labs.append(f"{lo:.1f}–{hi:.1f}")
        for j,(ds,c) in enumerate(zip(source,[BLUE,ORANGE,TEAL])):
            vals=[]
            for r in ds:
                if lo<=r["overall"]<=hi:
                    words=re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*",r["essay"].lower())
                    spans=[s for s in re.split(r"[.!?]+",r["essay"]) if re.search(r"[A-Za-z]",s)]
                    vals.append(len(words)/max(1,len(spans)))
            row=expected[3*i+j]
            assert len(vals)==int(row[2]) and f"{np.median(vals):.1f}"==row[4]
            x=i+.22*(j-1)
            if len(vals)==1:
                ax.scatter(x,vals[0],color=c,marker="D",s=32,zorder=3)
                ax.annotate("n = 1",(x,vals[0]),xytext=(2,10),textcoords="offset points",ha="center",fontsize=8)
            else:
                ax.boxplot(vals,positions=[x],widths=.18,patch_artist=True,manage_ticks=False,
                           boxprops={"facecolor":c,"edgecolor":c,"alpha":.8},medianprops={"color":"white","lw":1.6},
                           whiskerprops={"color":c},capprops={"color":c},
                           flierprops={"marker":".","markersize":3,"markeredgecolor":c,"alpha":.62})
    ax.set(xticks=range(4),xticklabels=labs,xlabel="Achieved band stratum",ylabel="Words per sentence span, per essay",xlim=(-.55,3.58))
    ax.set_yscale("log"); ax.set_yticks([4,8,12,20,30,50,100,200], labels=["4","8","12","20","30","50","100","200"])
    ax.set_ylabel("Words per sentence span, per essay (log scale)")
    ax.grid(axis="y");ax.legend(handles=[Patch(color=c,label=n) for c,n in zip([BLUE,ORANGE,TEAL],["Kaggle A","Matched synthetic B","Seed learners"])],ncol=3,loc="upper left")
    save(fig,"05-09-sentence-length")

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    arms={}
    for k,name in zip("ABC",["modernbert_kaggle_v3","synthetic_matched_v1","synthetic_release_v2"]):
        p=ST/name/"train.jsonl"
        assert hashlib.sha256(p.read_bytes()).hexdigest()==read(p.parent/"manifest.json")["files"]["train.jsonl"]
        arms[k]=lines(p)
    metrics=read(EVAL/"metrics.json")
    p=EVAL/"paired_predictions_PRIVATE.jsonl"
    assert hashlib.sha256(p.read_bytes()).hexdigest()==metrics["paired_predictions_sha256"]
    test=[r for r in lines(p) if r["split"]=="cambridge"]
    gold=lines(ST/"cambridge_test_v1/overall_labels_PRIVATE.jsonl")
    assert {r["id"]:r["reference"] for r in test}=={r["id"]:r["overall"] for r in gold}
    assert len(test)==52 and [len(x) for x in arms.values()]==[541,541,1245]
    pairs,matrix=generation({r["id"]:r for r in arms["C"] if r["cohort"]!="historical"})
    distribution(arms,test); predictions(test,metrics["cambridge"]["scores"]);contrasts()
    dumbbell(pairs);heatmap(matrix);tn14();scorers();writing_style(arms)

if __name__=="__main__":
    main()
