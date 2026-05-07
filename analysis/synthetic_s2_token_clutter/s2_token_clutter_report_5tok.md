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
| Case 1 | all tokens converge to one shared region | 0.102 | 0.090 | 0.131 | 1 | 0 | 0.081 |
| Case 2 | tokens land on a ring around the origin — critical / marginal stability | 0.524 | 0.465 | 0.676 | 1 | 0 | 0.417 |
| Case 3 | all tokens diverge away into distinct directions | 1.319 | 1.163 | 1.572 | 0 | 5 | nan |
| Case 4 | all tokens diverge maximally — pairs scatter to the full periphery | 0.946 | 0.952 | 1.745 | 0 | 5 | nan |

Figure: `s2_token_trajectories_5tok.png`

Suggested caption:

> Synthetic Scenario-2 token trajectories (unit-norm PCA scale). Case 2.1 converges to one shared endpoint region; Case 2.2 shows critical behavior — tokens orbit the origin without collapsing; Cases 2.3 and 2.4 fan tokens outward with increasing spread.
