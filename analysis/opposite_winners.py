"""Summarize opposite branch winners for each condition using paired network seeds."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from analyze_recurrent import estimate

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("collected",type=Path)
parser.add_argument("--threshold",type=float,action="append",
                    help="Minimum absolute branch difference for each cue (repeatable)")
args=parser.parse_args()
thresholds=args.threshold if args.threshold is not None else [0.,.001,.005]
if any(not np.isfinite(x) or x<0 for x in thresholds):
    parser.error("Thresholds must be finite and nonnegative")
rows=[]
plan=json.loads((args.collected/"plan.json").read_text())
for condition in plan["conditions"]:
    name=condition["name"]
    data=np.genfromtxt(args.collected/name/"branch_probes.csv",delimiter=",",names=True,
                       dtype=None,encoding="utf-8")
    n,e=condition["n"],condition["excitatory"]
    assert len(data)==4*n*e
    for stage in ("baseline","recovered"):
        for threshold in thresholds:
            scores={}
            for mode in ("local","pooled"):
                block=np.sort(data[(data["stage"]==stage)&(data["mode"]==mode)],order=["seed","neuron"])
                np.testing.assert_array_equal(block["seed"],np.repeat(
                    np.arange(condition["first_seed"],condition["first_seed"]+n),e))
                np.testing.assert_array_equal(block["neuron"],np.tile(np.arange(e),n))
                for placement,prefix in (("original",""),("shuffled","shuffle_")):
                    a,b=block[prefix+"d_A"],block[prefix+"d_B"]
                    assert np.isfinite(a).all() and np.isfinite(b).all()
                    opposite=((a>threshold)&(b<-threshold))|((b>threshold)&(a<-threshold))
                    scores[mode,placement]=opposite.reshape(n,e).mean(axis=1)
            lo,ls=scores["local","original"],scores["local","shuffled"]
            po,ps=scores["pooled","original"],scores["pooled","shuffled"]
            measures={f"{m}_{p}":x for (m,p),x in scores.items()}
            measures.update(local_shuffle_effect=lo-ls,pooled_shuffle_effect=po-ps,
                            local_minus_pooled_original=lo-po,local_minus_pooled_shuffled=ls-ps,
                            difference_of_shuffle_effects=(lo-ls)-(po-ps))
            for measure,values in measures.items():
                rows.append(dict(condition=name,stage=stage,threshold=threshold,
                                 measure=measure,**estimate(values)))
output=args.collected/"opposite_winners.csv"
with output.open("w",newline="") as stream:
    writer=csv.DictWriter(stream,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(output)
