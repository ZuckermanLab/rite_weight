# rite_weight: Randomized Iterative Trajectory Reweighting
Software Developers: Lisa Otten, Sagar Kania\
Theory Collaborators: Robert J. Webber, Gideon Simpson, David Aristoff, and Daniel M. Zuckerman

# References
- Paper: "Randomized iterative trajectory reweighting for steady-state distributions without discretization error" by Kania et al., PNAS 2026.  https://www.pnas.org/doi/abs/10.1073/pnas.2529246123
- Preprint on smoothing: "Regularized RiteWeight for Sparse Trajectory Data: A Smoothed Stationary Reweighting Framework" by Otten et al., https://chemrxiv.org/doi/full/10.26434/chemrxiv.15001337/v1
- "bRiteWeight: Randomized iterative reweighting for biased trajectory data" by Aristoff and Zuckerman, https://chemrxiv.org/doi/full/10.26434/chemrxiv.15001675/v1
- Blog post on limitations: "Counting is not enough: A weakness of MSMs inherited by RiteWeight" by Zuckerman, https://statisticalbiophysicsblog.org/?p=566
- Theory of the committor and MFPT calculation: "Markov state models revisited: Principles and algorithms for unbiased observables" by Aristoff, Webber, and Zuckerman, https://arxiv.org/abs/2607.19452
  
# Background
**rite_weight** (RW) is a lightweight Python package for computing steady-state weights from short molecular dynamics (MD) trajectory segments.  RW is not recommended for reweighting one or a small number of MD trajectories: see blog post noted above.

RW uses a simple yet powerful approach: at each iteration, the method randomly clusters a reduced feature space (e.g., PCA, tICA, VAMP) and constructs a Markov state model (MSM).
It then reweights the trajectory based on the stationary distribution derived from the MSM transition matrix. 
The process is repeated with new random clusters until convergence.
This randomized clustering approach allows RW to efficiently estimate long-timescale kinetics and thermodynamics from short simulations 
— without requiring long trajectories or predefined discrete states. 
The software can be applied to both equilibrium reweighting as well as nonequilibrium reweighting and calculation of transition rates.

---
# Installation:

Install from github and update the existing conda env manually as:

git clone https://github.com/ZuckermanLab/rite_weight.git

cd </path/to/rite_weight>

conda activate <your-env-name>

pip install .

--- 
# Example:

For a self-contained walkthrough with a known right answer, see
`example/double_well/double_well_tutorial.ipynb`. The underlying data (100
short trajectories in a synthetic 1D double-well potential) is already generated and committed under
`example/double_well/data/`. It runs an
equilibrium reweighting, a source -> sink rate calculation and a committor calculation, and checks
each result against an exact theoretical answer. `example/double_well/generate_data.py` is only
needed if you want to see how the data was made or regenerate it with
different parameters; the physical parameters and theory formulas live in
`example/double_well/theory.py`.

--- 
# Recent Updates:

Version 0.1: initial release, added a smoothing feature that allows for a more consistent analysis of sparse trajectory data.

Version 0.2: added nonequilibrium steady state calculations and features for kinetic estimation, such as residence time and mean first-passage time (MFPT), plotting features, bootstrap error estimation features, numerous QoL additions.

Version 0.2.1: added committor calculation. MFPT no longer includes the recycling step (MFPT = lag_time / flux - lag_time), and rate = 1 / MFPT (see references).

--- 
# Work in Progress:

Stay tuned for updates.

---
# What changes in rate mode

| | equilibrium (`rite_weight_iter`) | rate (`rite_weight_rate_iter`) |
|---|---|---|
| Voronoi discretization | all segments | intermediate region only |
| source / sink | not distinguished | two coarse-grained macrostates appended as the last two matrix indices |
| boundary condition | none | recycling: every segment leaving the sink is redirected to the source |
| stationary distribution | equilibrium steady state | non-equilibrium steady state |
| recorded output | weights | weights **+** flux into the sink, and MFPT |

`lag_time` is the interval spanned by one transition pair. It is only used to
convert flux into a rate or MFPT, never to slice or order any input.

---
# Committor

The committor is calculated from the weights of an equilibrium run and a rate run:

```
q_source(i) = [w_rate(i) / w_rate(source)] / [w_eq(i) / w_eq(source)]
q_sink(i)   = 1 - q_source(i)
```

`w(i)` is the summed weight of all segments starting in cluster `i`. `q_source` is the probability of reaching
the source before the sink, `q_sink` the probability of reaching the sink before the source.

```python
import numpy as np
from rite_weight import rite_weight
from rite_weight.committor_utils import committor_from_weights

model = rite_weight.rite_weight_model(config)

# equilibrium run
model.rite_weight_iter(clusters=10, total_iterations=1000, weightout_fq=1, output_file='eq')
weights_eq = np.load('eq_avg_last.npy')

# rate run, started from the equilibrium weights
model.rite_weight_rate_iter(weights_eq, clusters=10, total_iterations=1000, weightout_fq=1,
                            output_file='rate')
weights_rate = np.load('rate_avg_last.npy')

# assign segments to clusters, here bins along the first feature
trans_from = np.load(config['trans_from_Rfeat_path'])
labels_from = np.load(config['trans_from_state_path'])
cluster_ids = np.digitize(trans_from[:, 0], np.linspace(-0.5, 0.5, 11)) - 1

committor = committor_from_weights(weights_eq, weights_rate, labels_from,
                                   source_label=0, sink_label=1, cluster_ids=cluster_ids)
committor['q_sink']
```

`cluster_ids` holds one integer per segment and can come from any clustering. `committor_per_segment` takes the
same weights and labels and returns `q_source` for every segment.

Requirements:

- `config` contains the source and sink definition (see the tutorial).
- The rate run starts from the equilibrium weights, with `smooth_macrostates=False` (default).
- Both runs are converged.
- The dynamics satisfy detailed balance. Source, sink and clusters are defined by positions, not velocities.
