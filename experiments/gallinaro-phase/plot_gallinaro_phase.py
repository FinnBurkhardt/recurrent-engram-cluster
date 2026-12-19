"""Summarize paired seeds and plot the final checkpoint of Experiment 4."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('run', type=Path)
parser.add_argument('--partial', action='store_true')
args = parser.parse_args()
rows = []
for path in sorted(args.run.glob('[0-9]*/condition.csv')):
    with path.open() as f:
        settings = next(csv.DictReader(f))
    seeds, pairs = (int(settings[k]) for k in ('seeds', 'pairs'))
    x = np.genfromtxt(path.with_name('shared.csv'), delimiter=',', names=True).reshape(2,seeds,pairs+1,5)
    n = np.genfromtxt(path.with_name('network.csv'), delimiter=',', names=True).reshape(2,seeds,pairs+1)
    polarity = np.where(x['opposite'] != 0, np.sign(x['dA']), 0)
    eligible = polarity[:,:,1:-1] != 0
    retained = eligible & (polarity[:,:,1:-1] == polarity[:,:,2:])
    for pair in range(pairs+1):
        row = dict(settings, pair=pair)
        metrics = {
            'opposite_excess_pp': 100*(x['opposite']-x['nullOpposite']).mean((0,3))[:,pair],
            'structural_excess': (x['structural']-x['nullStructural']).mean((0,3))[:,pair],
            'recall_A': (n['cueAA']-n['cueAB']).mean(0)[:,pair],
            'recall_B': (n['cueBB']-n['cueBA']).mean(0)[:,pair],
        }
        for g in 'AB':
            members = (g,'S')
            metrics['within_'+g] = sum(n[a+b] for a in members for b in members).mean(0)[:,pair]/380
        for metric in ('rateA','rateB','rateS','rateG','freeAxonA','freeAxonOther','freeSiteA','freeSiteOther'):
            metrics[metric] = n[metric].mean(0)[:,pair]
        for metric, values in metrics.items():
            row[metric] = values.mean()
            row[metric+'_se'] = values.std(ddof=1)/np.sqrt(seeds) if seeds>1 else np.nan
        denominator = eligible[:,:,pair-2].sum() if pair>=2 else 0
        row['orientation_retention'] = retained[:,:,pair-2].sum()/denominator if denominator else np.nan
        rows.append(row)
tasks = {r['task'] for r in rows}
if not tasks or (not args.partial and tasks != {str(i) for i in range(128)}):
    parser.error(f'Found {len(tasks)} of 128 tasks. Use --partial for a pilot.')
if len({(r['seeds'],r['pairs']) for r in rows}) != 1:
    parser.error('Tasks have different seed counts or training durations.')
with (args.run/'summary.csv').open('w',newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

final = [r for r in rows if r['pair']==int(r['pairs'])]
thresholds = sorted({float(r['threshold']) for r in final})
taus = sorted({float(r['tau']) for r in final})
metrics = [('opposite_excess_pp','Opposite winners above shuffle (pp)'),
           ('structural_excess','Contact segregation above shuffle'),
           ('min_recall','Weaker cue recall (Hz)')]
fig, axes = plt.subplots(2,3,figsize=(14,8),layout='constrained')
for j,(key,title) in enumerate(metrics):
    def value(r):
        return min(r['recall_A'],r['recall_B']) if key=='min_recall' else r[key]
    bound = max(.001,max(abs(value(r)) for r in final))
    for mode in (0,1):
        ax = axes[mode,j]
        grid = np.full((len(thresholds),len(taus)),np.nan)
        for r in final:
            if int(r['switched'])==mode:
                grid[thresholds.index(float(r['threshold'])),taus.index(float(r['tau']))] = value(r)
        im = ax.imshow(grid,origin='lower',aspect='auto',cmap='RdBu',vmin=-bound,vmax=bound)
        ax.set(title=('Constant' if mode==0 else 'Switched')+' · '+title,
               xlabel='Calcium timescale (s)',ylabel='Pruning threshold',
               xticks=range(len(taus)),xticklabels=taus,
               yticks=range(len(thresholds)),yticklabels=thresholds)
    fig.colorbar(im,ax=axes[:,j],shrink=.8)
fig.savefig(args.run/'phase.pdf')
