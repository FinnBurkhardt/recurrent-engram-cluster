# Pilot model and reference setting

The local pilot modeled 800 excitatory neurons and 200 inhibitory neurons. Each excitatory neuron had two equivalent branches and one soma. A and B were disjoint cohorts of 80 neurons. Each branch began with 60 recurrent contacts. The remaining excitatory neurons supplied recurrent background input. Excitatory somas also received independent Ornstein–Uhlenbeck noise.

Only E→E contacts remodeled. Boutons used a low-pass trace of the presynaptic somatic rate. Spines used either the calcium of their own branch or the mean calcium of both branches. A completed contact required a vacant bouton and spine. Matching allowed repeated contacts between the same two neurons and excluded self-contacts. Inhibitory connectivity stayed fixed.

We selected width 0.006, calcium time constant 3 s, bouton gain 7 and spine gain 5. Alternating 12 s cues delivered a somatic increment of 0.06 and equal branch increments of 0.12 to cued cells in normalized units. A 58 s relaxation followed each cue. The primary condition ended after four A and four B pulses, with another 100 s at baseline.

Across 38 network seeds at this setting, the local controller's recovered branch segregation score exceeded the pooled controller's score by 0.32 percentage points after accounting for a fixed-connectivity branch shuffle (95% CI 0.05 to 0.59). Within-ensemble densities were 1.49 times cross-ensemble densities in the local arm. A paired test at width 0.0025 found no clear improvement in recovered specialization. The eight-pulse reference retains the better-supported setting. Longer training in the pilot depleted cue contacts and weakened recurrent enrichment.

The cluster experiment keeps the same model and adds compile-time population and cohort sizes, a matched unstimulated arm, and seed sharding. Each recovered branch shuffle keeps every source–target contact count and each branch's total occupancy. Network seeds are the independent units for uncertainty.

[Gallinaro et al. (2022)](https://doi.org/10.1371/journal.pcbi.1009836)
