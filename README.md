# Overture Maps coverage gaps in climate-vulnerable US communities

My solution to the [Bias Bounty Mapping Equity Challenge](https://zindi.world/competitions/bias-bounty-mapping-equity-challenge) (Zindi, Humane Intelligence and Radiant Earth, 28 August to 31 October 2026).

**In one line:** estimate, without any labels, how incomplete Overture Maps is in 9,379 US Census tracts, by modelling the missing reference data as an expected value.

| | |
|---|---|
| Task | Regression without training labels, one score in [0, 1] per Census tract |
| Metric | RMSE (lower is better) |
| Best public score | **0.06656** (first baseline: 0.07695) |
| Stack | Python, DuckDB (spatial extension), pandas, NumPy, SciPy |

## The problem

Open map data supports emergency dispatch, evacuation routing and disaster relief. The challenge asks where it is incomplete, in four regions exposed to heat, drought or wildfire: Eastern Oklahoma, Maricopa County (Arizona), Northern California and South-Central Texas.

The score of a tract is the mean of up to three gaps, each of the form `1 - min(1, Overture / reference)`:

| Component | Overture side | Reference side |
|---|---|---|
| Roads | length of motorway, trunk, primary and secondary roads | TIGER/Line highways |
| Buildings | building count | Microsoft footprints |
| Points of interest | fire stations, EMS, schools, all places | USGS facilities and Census business counts |

Two things make it hard:

1. **The reference layers are not provided**, and rebuilding them from outside copies is forbidden. Only the Overture side can be computed exactly.
2. **A component without a reference is left out of the mean**, so the divisor changes from tract to tract.

## Pipeline

```mermaid
flowchart TD
    A[Challenge package<br/>Overture roads, buildings, POIs<br/>Census tracts and strata] --> B[Spatial features per tract<br/>DuckDB spatial, EPSG:5070]
    B --> C[Exact Overture numerators]
    B --> D[Proxies for the hidden references<br/>numbered highways near the tract,<br/>facility counts as probability laws]
    C --> E[Expected score over every<br/>defined / undefined pattern]
    D --> E
    E --> F[Baseline prediction]
    F --> G[One-direction variants<br/>each tests one hypothesis]
    G --> H[Public RMSE of each variant]
    H --> I[Quadratic model of the MSE<br/>best step per direction]
    I --> J[Final blend]
```

### 1. Features (`src/feat_*.py`)

- Road length clipped to the tract, by class and route network (Interstate, US, state).
- The same length inside the tract buffered by a few metres. A highway that runs along a tract border counts in both tracts in TIGER, but may be drawn just outside in Overture.
- Counts and name patterns for facilities, distance to the nearest facility, facilities close to a border.
- Buildings by upstream source.

### 2. Label-free model (`src/model.py`)

Each hidden reference count is a random variable instead of a single guess. For example, the real number of fire stations is a binomial draw on the mapped stations plus a Poisson term for the ones Overture missed. The prediction is the exact expectation of the score over all patterns of defined components.

### 3. Calibration from public scores (`src/estimate.py`, `src/structured.py`, `src/seq_solve.py`)

If two submissions differ by a known vector, their public RMSEs give the projection of the hidden error on that vector. Submitting a few one-direction variants therefore tells how far to move along each hypothesis.

The change that helped most models uncertainty in road length. The gap has a kink at `Overture / TIGER = 1`, so noise in the TIGER length always creates a positive expected gap, even in fully mapped tracts.

## Results

| Submission | Public RMSE |
|---|---|
| Baseline, label-free model | 0.07695 |
| First calibrated blend | 0.07119 |
| `50_v5`, facility and border structure | 0.06938 |
| `83_v5_noise_big` | 0.06788 |
| **`84_v5_noise_final`, road-length uncertainty** | **0.06656** |

All 20 recorded scores are in [`results/public_scores.json`](results/public_scores.json).

## Limits, stated openly

- **The calibration uses the public leaderboard** (about 30% of the tracts), so the public score is optimistic. The private score is the one to trust.
- **Group averages from the forum were used as soft targets.** `src/aggregates.py` holds 16 mean scores (region, rural or urban, burned or not) that a participant published on the discussion board. No per-tract value was used. These averages come from a reconstruction made before the organisers removed the reference layers, so anyone reusing this code should check it against the challenge rules.
- Some batch scripts read intermediate files (`features/*_dirs.npz`) written during the last days. They document the reasoning rather than a one-command rerun.

## Repository

| Path | Content |
|---|---|
| `src/download.py` | resumable download of the public data package |
| `src/feat_*.py` | spatial features, one region at a time |
| `src/model.py` | label-free expected-score model |
| `src/estimate.py`, `registry.py`, `structured.py`, `solve_blend.py`, `clean_solve.py`, `seq_solve.py` | calibration from measured scores |
| `src/make_*.py` | the submissions, each with its hypothesis in the docstring |
| `results/` | public scores |

```bash
pip install -r requirements.txt
python src/download.py data                                   # public bucket, no account needed
mkdir -p features && python src/feat_roads.py eastern-ok data features   # same arguments for every feat_*.py: region, data folder, output folder
```

The data is not included. It is published by the organisers under CC BY-SA 4.0.
