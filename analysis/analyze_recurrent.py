"""Analyze the recurrent pilot with the network seed as the paired unit."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


def load(path):
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=None,
                                       encoding="utf-8"))


def estimate(x):
    n = len(x)
    mean = float(np.mean(x))
    half = float(t.ppf(.975, n-1)*np.std(x, ddof=1)/np.sqrt(n)) if n>1 else 0
    return dict(n=n, mean=mean, low=mean-half, high=mean+half)


def analyze(data, excitatory=800, initial_degree=120):
    groups = {}
    for mode in ("local", "pooled"):
        for stage in ("baseline", "recovered"):
            block = data[(data["mode"]==mode)&(data["stage"]==stage)]
            groups[mode, stage] = np.sort(block, order="seed")
    seeds = groups["local", "baseline"]["seed"]
    for block in groups.values():
        np.testing.assert_array_equal(seeds, block["seed"])
        assert len(np.unique(block["seed"])) == len(seeds)
        assert np.all(np.isfinite(block["density_ratio"]))
        np.testing.assert_allclose((block["degree"]-initial_degree)*excitatory,
                                   block["formed"]-block["lost"], atol=2e-3)
    for k in data.dtype.names:
        if k != "mode":
            np.testing.assert_array_equal(groups["local", "baseline"][k],
                                          groups["pooled", "baseline"][k])

    def features(block):
        return {
            "within_A_pp": 100*block["within_A"],
            "within_B_pp": 100*block["within_B"],
            "across_pp": 50*(block["A_to_B"]+block["B_to_A"]),
            "density_ratio": block["density_ratio"],
            "branch_score_pp": 100*block["separation"],
            "branch_shuffle_pp": 100*block["shuffle_sep"],
            "branch_excess_pp": 100*(block["separation"]-block["shuffle_sep"]),
            "background_excess_pp": 100*(block["bg_sep"]-block["bg_shuffle_sep"]),
            "branch_probe": block["probe_select"],
            "branch_probe_shuffle": block["shuffle_probe"],
            "branch_probe_excess": block["probe_select"]-block["shuffle_probe"],
            "background_probe_excess": block["bg_probe"]-block["bg_shuffle_probe"],
            "recall_hz": block["recall_hz"],
            "shuffle_recall_hz": block["shuffle_recall_hz"],
            "recall_placement_hz": block["recall_hz"]-block["shuffle_recall_hz"],
            **{name:block[name] for name in (
                "A_hz","B_hz","G_hz","I_hz","ca_mae","ca_mean","degree","formed",
                "lost","blocked","contacts_A","contacts_B","valid")},
        }

    measures = {key:features(block) for key, block in groups.items()}
    est = {}
    for mode in ("local", "pooled"):
        pre, post = measures[mode, "baseline"], measures[mode, "recovered"]
        for key in pre:
            est[mode, "baseline", key] = pre[key]
            est[mode, "recovered", key] = post[key]
            est[mode, "change", key] = post[key] - pre[key]
    for key in measures["local", "baseline"]:
        for stage in ("recovered", "change"):
            est["local_minus_pooled", stage, key] = est["local", stage, key]-est["pooled", stage, key]
    return seeds, est


def plot_summary(output, seeds, est, trace, config):
    ink, gray = "#203449", "#51677b"
    teal, purple, light = "#008671", "#76509a", "#a9bccb"
    colors = {"local":teal, "pooled":purple, "local_minus_pooled":ink}
    plt.rcParams.update({"font.size":9.5,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#b3c2c9","axes.labelcolor":ink,"text.color":ink,
                         "xtick.color":gray,"ytick.color":gray,"axes.titleweight":"bold"})
    fig, axes=plt.subplots(2, 3, figsize=(13.8, 8))
    fig.subplots_adjust(left=.085,right=.977,top=.81,bottom=.118,wspace=.50,hspace=.61)
    fig.text(.06,.942,"Does branch specialization survive recurrent training?",fontsize=20,weight="bold")
    config_parts = dict(field.split("=", 1) for field in config.split())
    protocol = ("alternating pulses" if config_parts.get("protocol","train")=="train"
                else "scheduled cycles without cue drive")
    fig.text(.06,.895,f"{config_parts['excitatory']} excitatory  ·  {config_parts['inhibitory']} inhibitory  ·  "
             f"{config_parts['cohort']} neurons per cue  ·  {len(seeds)} matched seeds",
             fontsize=11,color=gray)
    variant = "Somatic and equal dendritic cue drive" if float(
        config_parts.get("dendritic_cue_drive", 0)) else "Somatic cue drive"
    fig.text(.06,.859,f"{config_parts['pulses']} {protocol}  ·  {variant}  ·  "
             f"{config_parts['recovery_s']} s extra recovery",fontsize=10,color=gray)

    def format_axis(ax,title,ylabel):
        ax.set_title(title,loc="left",pad=12)
        ax.set_ylabel(ylabel)
        ax.axhline(0,color="#a4b4bf",lw=.8,ls="--",zorder=0)
        ax.grid(axis="y",color="#e5edf1",lw=.6)
        ax.set_axisbelow(True)

    def plot_point(ax, x, y, color, label=None):
        e=estimate(y)
        ax.scatter(x+np.linspace(-.08,.08,len(y)),y,color=color,s=9,alpha=.27,lw=0)
        ax.errorbar(x,e["mean"],yerr=e["high"]-e["mean"],fmt="o",ms=5,capsize=3,
                    color=color,label=label,zorder=3)

    a,b,c,d,e,f=axes.flat
    format_axis(a,"A   Recurrent contacts","Density change (contacts per 100 pairs)")
    for i, key in enumerate(("within_A_pp","within_B_pp","across_pp")):
        for j, mode in enumerate(("local","pooled")):
            plot_point(a,i+(-.17 if j==0 else .17),est[mode,"change",key],colors[mode],
                       mode.capitalize() if i==0 else None)
    a.set_xticks(range(3),["A → A","B → B","A ↔ B"])
    a.legend(frameon=False,fontsize=8,ncol=2,loc="best")

    format_axis(b,"B   Branch contact segregation","Excess over branch shuffle (pp)")
    for i,stage in enumerate(("baseline","recovered")):
        for j,mode in enumerate(("local","pooled")):
            plot_point(b,i+(-.17 if j==0 else .17),est[mode,stage,"branch_excess_pp"],colors[mode])
    b.set_xticks([0,1],["Baseline","Recovered"])

    format_axis(c,"C   Frozen branch responses","Excess response over shuffle (× 1,000)")
    for i,stage in enumerate(("baseline","recovered")):
        for j,mode in enumerate(("local","pooled")):
            plot_point(c,i+(-.17 if j==0 else .17),
                       1000*est[mode,stage,"branch_probe_excess"],colors[mode])
    c.set_xticks([0,1],["Baseline","Recovered"])

    format_axis(d,"D   Partial-cue recruitment","Change from baseline (Hz)")
    for i,mode in enumerate(("local","pooled")):
        for j,key in enumerate(("recall_hz","shuffle_recall_hz")):
            plot_point(d,i+(-.17 if j==0 else .17),est[mode,"change",key],
                       colors[mode] if j==0 else light)
    d.set_xticks([0,1],["Local","Pooled"])
    for color,label in ((teal,"Original placement"),(light,"Shuffled")):
        d.scatter([],[],color=color,s=18,label=label)
    d.legend(frameon=False,fontsize=7.8,loc="best")

    run=trace[(trace["seed"]==seeds[0])&(trace["mode"]=="local")]
    active=run[run["cue"]>=0]
    end=int(active[-1]["time"]) if len(active) else int(run[-1]["time"])-20
    shown=run[(run["time"]>=end-int(config_parts.get("pulse_s",2))-5)&(run["time"]<=end+60)]
    x=shown["time"]-end
    cue="B" if len(active) and active[-1]["cue"]==1 else "A"
    for ax in (e,f):
        if len(active):
            ax.axvspan(-int(config_parts.get("pulse_s",2)),0,color="#f7e3b1",lw=0)
        ax.set_xlabel("Seconds from final pulse offset" if len(active) else "Seconds from late baseline checkpoint")
    e.set_title("E   Rate recovery in one run",loc="left",pad=12)
    e.plot(x,shown[cue+"_hz"],color="#ac5620",lw=1.6,label=f"Cued {cue}" if len(active) else f"Group {cue}")
    e.plot(x,shown["G_hz"],color=gray,lw=1.2,label="Background")
    e.axhline(8,color="#a4b4bf",lw=.8,ls="--")
    e.set_ylabel("Excitatory rate at sample (Hz)")
    e.legend(frameon=False,fontsize=8,loc="upper right")

    f.set_title("F   Branch calcium recovery",loc="left",pad=12)
    for mode in ("local","pooled"):
        y=trace[(trace["seed"]==seeds[0])&(trace["mode"]==mode)]
        y=y[(y["time"]>=end-int(config_parts.get("pulse_s",2))-5)&(y["time"]<=end+60)]
        f.plot(y["time"]-end,y["ca_mae"],color=colors[mode],lw=1.5,label=mode.capitalize())
    f.set_ylabel("Mean absolute error from target")
    f.legend(frameon=False,fontsize=8,loc="upper right")
    fig.text(.06,.036,"Dots are network seeds. Bars show pointwise 95% confidence intervals. "
             "Shuffling preserves every source–target contact count and branch occupancy.",color=gray,fontsize=9)
    fig.savefig(output/"pilot.png",dpi=165)
    plt.close(fig)


def main(folder):
    config = (folder/"config.txt").read_text()
    metadata = dict(field.split("=", 1) for field in config.split())
    data=load(folder/"runs.csv")
    seeds, est=analyze(data, int(metadata["excitatory"]), 2*int(metadata["contacts_per_branch"]))
    with (folder/"summary.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=("mode","stage","measure","n","mean","low","high"))
        writer.writeheader()
        for (mode,stage,key),values in est.items():
            writer.writerow(dict(mode=mode,stage=stage,measure=key,**estimate(values)))
    for mode, stage in (("local","change"),("pooled","change"),("local_minus_pooled","change")):
        print(mode,stage)
        for key in ("within_A_pp","within_B_pp","density_ratio","branch_excess_pp",
                    "branch_probe_excess","recall_hz"):
            e=estimate(est[mode,stage,key])
            print(f"  {key:22} {e['mean']:+.5f} [{e['low']:+.5f}, {e['high']:+.5f}]")
    plot_summary(folder,seeds,est,load(folder/"trace.csv"),config)


if __name__=="__main__":
    main(Path(sys.argv[1] if len(sys.argv)>1 else "results/recurrent"))
