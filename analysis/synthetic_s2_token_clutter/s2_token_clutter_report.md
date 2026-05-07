# Synthetic Scenario-2 Token Trajectory Visualization

This figure is illustrative synthetic data. It does not use a pretrained model, checkpoint, or activation dump.
The trajectories are constructed to match the intended Scenario-2 description.

## Visual Design

Each panel shows 24 token trajectories (4 sequences × 6 positions) across depth.
Colors identify sequences. Small hollow circles mark initial positions; filled circles show final endpoints.
The panels are designed to show the following qualitative behavior:

- Case 2.1: all token trajectories converge to one shared region
- Case 2.2: tokens land on a ring around the origin — critical / marginal stability
- Case 2.3: all tokens diverge into distinct directions
- Case 2.4: all tokens diverge maximally — pairs scatter to the full periphery

## Metric

The table reports endpoint geometry rather than model-derived performance.
`Endpoint median pairwise` is the median Euclidean distance between final token endpoints:

```text
endpoint_median_pairwise(case) = median_token_pairs ||z_i(T) - z_j(T)||_2
```

`Num cluster regions` is the number of intended convergent endpoint groups.
`Num diverging tokens` counts tokens deliberately sent away from the convergent cluster regions.
`Max cluster radius` measures how tight the intended cluster endpoints are.

| Case | Description | Endpoint median pairwise | Mean endpoint pairwise | Max endpoint pairwise | Num cluster regions | Num diverging tokens | Max cluster radius |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Case 1 | all tokens converge to one shared region | 0.094 | 0.082 | 0.139 | 1 | 0 | 0.077 |
| Case 2 | tokens land on a ring around the origin — critical / marginal stability | 0.483 | 0.423 | 0.714 | 1 | 0 | 0.397 |
| Case 3 | all tokens diverge away into distinct directions | 1.215 | 1.006 | 1.683 | 0 | 24 | nan |
| Case 4 | all tokens diverge maximally — pairs scatter to the full periphery | 1.471 | 1.325 | 2.089 | 0 | 24 | nan |

Figure: `s2_token_trajectories.png`

Suggested caption:

> Synthetic Scenario-2 token trajectories (unit-norm PCA scale). Case 2.1 converges to one shared endpoint region; Case 2.2 shows critical behavior — tokens orbit the origin without collapsing; Cases 2.3 and 2.4 fan tokens outward with increasing spread.
