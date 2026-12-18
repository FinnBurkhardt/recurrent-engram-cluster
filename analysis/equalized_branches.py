"""Measure the effect of balancing contacts in frozen A/B branch probes."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

MODES = ("local", "pooled")
STAGES = ("baseline", "recovered")
PLACEMENTS = {
    "original": "",
    "equalized": "equalized_",
    "shuffled": "shuffle_",
    "equalized_shuffle": "equalized_shuffle_",
}
THRESHOLDS = (0., .001, .005)


def interval(values):
    values = np.asarray(values)
    mean = values.mean()
    half = t.ppf(.975, len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)) if len(values)>1 else np.nan
    return dict(n=len(values), mean=mean, low=mean-half, high=mean+half)


def load_probes(folder):
    config = dict(field.split("=", 1) for field in (folder/"config.txt").read_text().split())
    size, n, first = (int(config[key]) for key in ("excitatory", "seeds", "first_seed"))
    table = np.genfromtxt(folder/"branch_probes.csv", delimiter=",", names=True,
                         encoding="utf-8", dtype=None)
    data = {}
    counts = {}
    np.testing.assert_equal(len(table), 4*n*size)
    for mode in MODES:
        for stage in STAGES:
            block = np.sort(table[(table["mode"]==mode)&(table["stage"]==stage)], order=("seed","neuron"))
            np.testing.assert_array_equal(block["seed"], np.repeat(np.arange(first,first+n),size))
            np.testing.assert_array_equal(block["neuron"], np.tile(np.arange(size),n))
            counts[mode,stage] = (block["n_branch_1"]-block["n_branch_2"]).reshape(n,size)
            for placement, prefix in PLACEMENTS.items():
                a = block[prefix+"d_A"].reshape(n,size)
                b = block[prefix+"d_B"].reshape(n,size)
                if not (np.isfinite(a).all() and np.isfinite(b).all()):
                    raise ValueError("Nonfinite recorded branch response")
                data[mode,stage,placement] = (a,b)
        # Initial branch counts match exactly, so the two interventions are identities.
        np.testing.assert_array_equal(counts[mode,"baseline"],0)
        np.testing.assert_array_equal(data[mode,"baseline","original"],data[mode,"baseline","equalized"])
        np.testing.assert_array_equal(data[mode,"baseline","shuffled"],data[mode,"baseline","equalized_shuffle"])
    return config, data, counts


def measure(data, counts):
    scores = {}
    for (mode,stage,placement),(a,b) in data.items():
        def save(key, value, threshold=-1):
            scores[mode,stage,placement,threshold,key] = value.mean(axis=1)
        save("abs_average_preference", abs((a+b)/2))
        save("abs_cue_modulation", abs((a-b)/2))
        delta = counts[mode,stage]
        if placement in ("equalized", "equalized_shuffle"):
            delta = np.sign(delta)*(abs(delta)%2)
        save("abs_contact_imbalance",abs(delta))
        save("original_contacts_moved_to_balance",abs(counts[mode,stage])//2)
        even_degree = (abs(counts[mode,stage])%2)==0
        even_count = even_degree.sum(axis=1)
        save("even_degree_fraction",even_degree)
        for threshold in THRESHOLDS:
            both_strong = (abs(a)>threshold)&(abs(b)>threshold)
            same = both_strong&(np.signbit(a)==np.signbit(b))
            opposite = both_strong&~same
            save("opposite_winners",opposite,threshold)
            save("same_winner",same,threshold)
            for name, mask in (("opposite_winners",opposite),("same_winner",same)):
                scores[mode,stage,placement,threshold,name+"_even_degree"] = np.divide(
                    (mask&even_degree).sum(axis=1),even_count,
                    where=even_count>0,out=np.full(len(even_count),np.nan))
            if placement in ("original","shuffled"):
                eligible = same&(delta!=0)
                hit = eligible&(np.sign(a)==np.sign(delta))
                denominator = eligible.sum(axis=1)
                rate = np.divide(hit.sum(axis=1),denominator,
                                 where=denominator>0,out=np.full(len(denominator),np.nan))
                scores[mode,stage,placement,threshold,"heavier_branch_wins_given_same_and_unequal"] = rate
    for mode in MODES:
        for stage in STAGES:
            for threshold,key in {(k[3],k[4]) for k in scores}:
                for control,balanced in (("original","equalized"),("shuffled","equalized_shuffle")):
                    before = (mode,stage,control,threshold,key)
                    after = (mode,stage,balanced,threshold,key)
                    if before in scores and after in scores:
                        scores[mode,stage,f"{balanced}_minus_{control}",threshold,key] = scores[after]-scores[before]
    for stage in STAGES:
        for placement,threshold,key in {(k[2],k[3],k[4]) for k in scores}:
            scores["local_minus_pooled",stage,placement,threshold,key] = (
                scores["local",stage,placement,threshold,key] -
                scores["pooled",stage,placement,threshold,key])
    return scores


def write_summary(folder, scores):
    fields = ("mode","stage","placement","threshold","measure","n","mean","low","high")
    with (folder/"equalization_summary.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for (mode,stage,placement,threshold,key),values in sorted(scores.items()):
            finite = values[np.isfinite(values)]
            if len(finite):
                writer.writerow(dict(mode=mode,stage=stage,placement=placement,threshold=threshold,
                                     measure=key,**interval(finite)))


def plot(folder,config,scores):
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","text.color":"#173044","axes.labelcolor":"#173044"})
    colors = ("#00836d","#79559f")
    placements = ("original","equalized","shuffled","equalized_shuffle")
    labels = ["Original","Equalized","Shuffle","Equalized\nshuffle"]
    fig,ax = plt.subplots(2,2,figsize=(11.5,8.4))
    fig.subplots_adjust(left=.095,right=.965,top=.81,bottom=.13,wspace=.31,hspace=.6)
    fig.text(.06,.946,"Does the branch with more contacts win both cues?",fontsize=19,weight="bold")
    fig.text(.06,.899,f"{config['excitatory']} excitatory neurons  ·  {config['cohort']} neurons per engram  ·  "
             f"{config['pulses']} pulses  ·  {config['seeds']} paired seeds  ·  recovered networks",
             fontsize=10,color="#506b7e")
    fields=[("A   Branch contact imbalance","Mean absolute contact-count difference","abs_contact_imbalance",-1,1),
            ("B   Average preference across cues","Mean magnitude (× 1,000)","abs_average_preference",-1,1000),
            ("C   Opposite winners","Share of excitatory neurons (%)","opposite_winners",.001,100),
            ("D   Same branch wins both cues","Share of excitatory neurons (%)","same_winner",.001,100)]
    for axis,(title,ylabel,key,threshold,scale) in zip(ax.ravel(),fields):
        axis.set_title(title,loc="left",pad=12);axis.set_ylabel(ylabel)
        axis.grid(axis="y",alpha=.2);axis.set_axisbelow(True)
        for i, placement in enumerate(placements):
            for j,(mode,color) in enumerate(zip(MODES,colors)):
                r=interval(scores[mode,"recovered",placement,threshold,key])
                xpos=i+(j-.5)*.24
                error = scale*(r["high"]-r["mean"]) if r["n"]>1 else None
                axis.errorbar(xpos,scale*r["mean"],yerr=error,fmt="o",color=color,capsize=3,
                              ms=5,label=mode.capitalize() if i==0 else None)
        axis.set_xticks(range(len(labels)),labels)
        axis.set_ylim(bottom=0)
    ax[0,0].legend(frameon=False,loc="upper right",fontsize=9)
    fig.text(.06,.055,"Shuffle preserves original branch counts. Both equalized controls preserve each source–target contact count.",
             fontsize=9,color="#506b7e")
    uncertainty = ("Error bars show pointwise 95% confidence intervals across network seeds."
                   if int(config["seeds"])>1 else "One network seed.")
    fig.text(.06,.028,f"Winner threshold 0.001. {uncertainty}",fontsize=9,color="#506b7e")
    fig.savefig(folder/"equalized_branches.png",dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition",type=Path)
    args=parser.parse_args()
    config,data,counts=load_probes(args.condition)
    scores=measure(data,counts)
    write_summary(args.condition,scores)
    plot(args.condition,config,scores)


if __name__=="__main__":
    main()
