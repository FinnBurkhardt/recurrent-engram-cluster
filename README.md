# Recurrent dendritic engram experiments

This repository runs the rate-based A/B engram model with local and pooled dendritic calcium and a branch shuffle at fixed neuron-to-neuron connectivity. The initial parameter choice follows the eight-pulse pilot. [Model and pilot results](PILOT.md)

## Push to GitHub

Create an empty private GitHub repository named `recurrent-engram-cluster`. Leave GitHub's README, .gitignore and license initialization boxes unchecked. From this local checkout, replace `YOUR-ACCOUNT` with the GitHub account or organization that owns the new repository.

```bash
git remote add origin git@github.com:YOUR-ACCOUNT/recurrent-engram-cluster.git
git push -u origin main
```

The SSH form uses a GitHub-authorized key on the machine making the connection. For a private repository, the Hambach account also needs read access to GitHub. Once the push succeeds, log in to Hambach and clone the repository.

```bash
ssh hambach
git clone git@github.com:YOUR-ACCOUNT/recurrent-engram-cluster.git
cd recurrent-engram-cluster
```

For later updates, run `git push` from the workstation after committing your changes, then `git pull --ff-only` from the Hambach checkout. If you have an active batch run, leave its checkout at the submitted commit until that run finishes or use a separate checkout for the update. [GitHub push guide](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github) · [GitHub SSH setup](https://docs.github.com/en/authentication/connecting-to-github-with-ssh)

## Experiment plan

The first campaign uses the best-supported recurrent setting from the pilot. Each cue gives 12 s of somatic drive and equal input to both dendritic branches, followed by 58 s of relaxation. Eight pulses alternate A and B. After the last relaxation, another 100 s elapses with rewiring active. The threshold width is 0.006, the calcium time constant is 3 s, and the bouton/spine gains are 7 and 5.

| Factor | Values |
|---|---|
| Excitatory and inhibitory population sizes | 800/200, 1,600/400, 3,200/800 |
| Size of each of the two cue cohorts | 5%, 10%, 20% of the excitatory population |
| Initial contact budget | 60 E→E contacts per branch at every scale |
| Additional controls at 800/200 and 10% per cue | 4, 12, 16 and 32 pulses, and an unstimulated arm with the eight-pulse schedule |
| Seeds per condition | 64, each paired across local and pooled calcium |

There are 14 conditions, 896 paired network runs and 224 shards of four seeds each. Runs with the same topology reuse seed numbers so duration and stimulation can be compared from matched initial graphs. Cue size and population size vary independently while initial recurrent in-degree stays fixed. Cohort size may change cue-evoked activity as well as recurrent contact availability. Use the activity traces to interpret the resulting differences.

The main endpoint is the recovered local-minus-pooled difference in A/B branch segregation above each graph's shuffle. Secondary readouts include frozen branch responses, within-to-cross engram connectivity, partial-cue recruitment and activity recovery. In the unstimulated arm baseline and recovered probes retain ordinary cue drive so recall and branch responses remain comparable.

## Verify the workflow on a workstation

The compute workflow uses Python 3 and a C++17 compiler with OpenMP. GCC is the default. NumPy, SciPy and Matplotlib are needed for analysis only.

```bash
make test
python3 cluster/sweep.py prepare runs/smoke-local --config configs/smoke.json
python3 cluster/sweep.py build runs/smoke-local
for shard in 0 1 2 3 4 5; do
    python3 cluster/sweep.py task runs/smoke-local "$shard"
done
python3 cluster/sweep.py collect runs/smoke-local
python3 analysis/analyze_recurrent.py runs/smoke-local/collected/e800_cue10
```

The smoke plan runs the 800- and 3,200-excitatory models and an unstimulated arm with a short schedule. It verifies outputs and provides a check of the pipeline.

## Submit on a Slurm cluster

On Hambach, first check your site commands, allocation and compiler/Python environment. These scripts use `sbatch` and `srun`. Pass your site-specific account and partition flags as needed. If you load software modules in the batch jobs, set `ENGRAM_MODULES` to the space-separated module names available on the cluster.

```bash
python3 cluster/sweep.py prepare runs/smoke-hambach --config configs/smoke.json
cluster/submit.sh runs/smoke-hambach
squeue --me
python3 cluster/sweep.py status runs/smoke-hambach
```

The submit script reports the build and array job IDs. Its dependency holds the array until the build succeeds. After all six smoke shards complete, collect them. Once that succeeds, prepare and submit the full plan.

```bash
python3 cluster/sweep.py collect runs/smoke-hambach
python3 cluster/sweep.py prepare runs/campaign-01
cluster/submit.sh runs/campaign-01
```

The default array requests four CPU threads, 4 GiB, and 45 minutes per shard, with up to 12 concurrent tasks. Use `ENGRAM_CPUS`, `ENGRAM_MEMORY`, `ENGRAM_TIME`, and `ENGRAM_MAX_IN_FLIGHT` to set site-appropriate limits. Build defaults are one CPU, 4 GiB and 20 minutes. If a submission needs an account and partition, pass the values from your allocation, for example `cluster/submit.sh runs/campaign-01 --account=YOUR-ACCOUNT --partition=YOUR-PARTITION`.

After completion, use `python3 cluster/sweep.py collect runs/campaign-01`. Each directory under `runs/campaign-01/collected/` contains a paired summary input, a time series and the model configuration. Copy that directory to your workstation for analysis if desired. Build logs and shard logs are under `runs/campaign-01/logs/`.

Each prepared plan records the Git revision, source hashes and seed assignments. Completed shards contain a completion record with file checksums. Restarting a shard verifies and reuses a complete result, and collection rejects incomplete or duplicated seed summaries. Binaries, run outputs and Python caches are ignored by Git.

## Signed branch preferences

New runs write `branch_probes.csv` in each collected condition. Each row gives the signed branch 1 minus branch 2 output for A and B in one excitatory neuron, before and after the first fixed-connectivity branch shuffle. Outputs are averaged over the frozen probes. Both baseline and recovered checkpoints are included.

Prepare a fresh run directory for the signed-probe campaign. After collection, run the analysis on a machine with NumPy, SciPy and Matplotlib installed.

```bash
python3 analysis/opposite_winners.py runs/campaign-signed/collected
```

The output `opposite_winners.csv` gives fractions and pointwise 95% confidence intervals across network seeds. Both cue differences must exceed the specified absolute threshold and have opposite signs. The denominator includes all excitatory neurons, including ties and weak responses. Default thresholds are 0, 0.001 and 0.005 in normalized branch-output units. Use repeatable `--threshold` arguments to specify alternatives. The table includes all four controller and placement combinations, the paired differences, and the difference between the two shuffle effects.

## Branch contact equalization

New probe files also record each neuron's original branch contact counts, plus the signed A/B responses from two balanced versions of the same network. The first moves the minimum number of randomly chosen contacts from the fuller branch to the other. The second uses the same randomized input order as the existing shuffle and divides it between branches as evenly as possible. An odd total leaves a one-contact difference, with the extra contact on the originally fuller branch. Both controls verify every source–target contact count and run the same frozen probes as the original and the existing shuffle.

Run `python3 analysis/equalized_branches.py PATH_TO_CONDITION` on a newly generated condition directory containing `config.txt` and `branch_probes.csv`. This writes a figure and `equalization_summary.csv` with paired network-seed estimates for winner fractions, average branch preference across cues, cue modulation, and how often the fuller branch wins both cues. In the CSV, a threshold of −1 marks a continuous measure with no winner threshold.

## Sequential learning with overlapping engrams

`configs/sequential.json` runs four structural rules with both local and
pooled calcium. The M labels describe the local runs. Each pooled run uses the
same mechanism settings and initial network as its local counterpart.

| Rule | Stabilization | Shared spine capacity |
| --- | --- | --- |
| M1 | Off | Uncapped |
| M2 | On | Uncapped |
| M3 | Off | 120 spines per neuron |
| M4 | On | 120 spines per neuron |

M2 and M4 track an exponentially filtered product of presynaptic rate and
local calcium elevations on each contact. Both elevations are relative to
the resting value of 1, divided by 0.25 and clipped to [0, 1]. New contacts
start with zero stability. When homeostasis removes an occupied spine, the
contact is sampled with weight `exp(-stabilization * stability)`. Removing
a presynaptic bouton can still remove a stabilized contact. In the pooled
control the stabilization rule also uses pooled calcium. The pilot values
are `stabilization=8` and `stability_tau_s=30`, in model seconds.

M3 and M4 proportionally scale down the two branches' spine capacity whenever
their sum exceeds `spine_budget`. The cap applies to occupied and vacant
spines combined. It allows unequal branch capacities and permits the total
to fall below the cap. The default of 120 is the initial total.

Each equally sized engram has 80 neurons in the supplied pilot.
Overlap denotes the percentage of each engram shared by A and B. The plan
sweeps 0%, 10%, 25%, 50%, and 75% and includes time-matched A-only controls
for all four rules at 25%, plus an M1 no-training control at 25%. All
conditions at this topology use the same seeds.

- `baseline` follows a 40 s activity settling period with frozen wiring.
- `before_B` follows four A pulses and the between-block recovery.
- `after_B` follows four B pulses and the initial post-B recovery.
- `recovered` follows the extra recovery.
- Each pulse occupies the beginning of a 70 s period. The extra recovery
  durations in the pilot are 100 s between blocks, 20 s before `after_B`,
  and a further 100 s before `recovered`. Recovery retains plasticity.
  All measurements use copied networks with frozen wiring.

Full probes directly stimulate the entire cued engram. Partial probes
directly stimulate half of the cue-exclusive group, rounded down.
`recall_A_hz` and `recall_B_hz` measure the response difference between
the held-out cue-exclusive group and a matching part of the other exclusive
group, relative to a no-cue probe. A/B contact densities and A/B rate columns
also use exclusive cells. `branch_probes.csv` tracks individual neurons
across checkpoints. Group codes are A-exclusive (0), B-exclusive (1),
background (2), and shared (3). All four branch placements are available
at each checkpoint, including the two balanced placements.

The branch perturbation compares two partial-cue probes with matching
noise. In shared neurons with an absolute full-cue branch difference above
0.001, one probe clamps the cue-preferred branch's somatic contribution to
its resting value, and the other clamps the opposite branch's contribution.
Positive `preferred_silencing_cost_*_hz` means recall selectivity dropped
further when silencing preferred branches. A value of zero at 0% overlap
corresponds to no targeted branches.

Prepare and submit from the repository root on the cluster.

```bash
python3 cluster/sweep.py prepare runs/sequential-pilot --config configs/sequential.json
bash cluster/submit.sh runs/sequential-pilot
```

Once all shards finish, collect and summarize.

```bash
python3 cluster/sweep.py collect runs/sequential-pilot
python3 analysis/sequential.py runs/sequential-pilot/collected > sequential-by-seed.csv
```

The summary tracks newly acquired opposite branch preferences and their
persistence through recovery for each placement, cell group and seed.
It also records the change in A recall after B learning, with paired
A-only corrections where the campaign includes a matched control. Use
seeds as the unit of replication for comparisons.

## Sequential plateau campaign

Use `configs/sequential_plateau.json` for the 800E/200I transfer experiment.
Each model uses the same protocol and initial seeds as the others. The plan
crosses five model variants (M4, M5, M6 and two M7 competition strengths) with
0%, 10%, 25%, 50% and 75% overlap. Each variant has a time-matched A-only arm
at 25%. Local and pooled plasticity run on each seed.

M5 replaces the calcium term in contact stabilization with the branch's
sigmoid plateau activation. M6 adds an inactive-contact penalty during
plateau activation. M7 also subtracts a fraction of the other branch's
plateau activation above rest from branch input, using both branches'
voltages from the previous integration step. The pooled control averages
the two plateau gates for plasticity and uses the same branch dynamics.
The depression gain is 2. M7 tests competition gains of 0.08 and 0.16.
The activation threshold and cue drive retain the recurrent pilot values.
The new competition gains are experimental parameters.

The signed probes include per-branch counts from A-only and B-only
presynaptic neurons for the original, equalized and equalized-shuffled
graphs. The sequential analysis scores structural segregation only for
neurons with contacts from both exclusive ensembles. Compare the
equalized arrangement with its shuffle within the same seed and cell
group. Use the same comparison for the opposite-winner fraction after
recovery. Preferred-branch silencing costs and A-only-adjusted recall
loss are recorded alongside these outcomes.

## Pulse duration and spine homeostasis sweep

`configs/timescale_phase.json` crosses six pulse durations, five spine
gains, two branch competition strengths and two training orders at 25%
overlap. Every condition has 96 s of total stimulation, half for each
engram, and 672 s of scheduled pulse periods. Pulse periods scale with
duration at a fixed duty cycle. Both orders have the same midpoint gap,
post-training recovery, and checkpoints. The midpoint checkpoint in an
alternating run follows exposure to both cues. A 1 s pulse uses the same
window for its first and last winner, so its reversal statistic is zero
by definition. For longer pulses, reversals compare the sign of the mean
plateau-gate difference in the first and last second. The denominator
includes shared neurons with an absolute gate difference above 0.001
in both windows.

After collection, make the per-seed summary with `analysis/sequential.py`.
Pass the collected directory, summary CSV and output PDF path to
`analysis/timescale_phase.py`. Use `--mode pooled` for pooled calcium.
Each map displays the mean across seeds.
