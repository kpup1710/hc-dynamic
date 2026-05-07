# Synthetic Scenario-1 Token Trajectory Visualization

This figure is illustrative synthetic data. It does not use a pretrained model, checkpoint, or activation dump.
The trajectories are constructed to match the intended Scenario-1 description.

## Visual Design

Each panel shows 24 token trajectories (4 sequences × 6 positions) across depth.
Colors identify sequences. Small hollow circles mark initial positions; filled circles show final endpoints.
The panels are designed to show the following qualitative behavior:

- Case 1: all token trajectories converge to one shared region
- Case 2: all token trajectories again converge to the same region, with a more direct path
- Case 3: several tokens cluster around the shared region, while the remaining tokens diverge away
- Case 4: all tokens diverge away into distinct directions
- Case 5: all tokens diverge maximally, with endpoint pairs scattered to the full periphery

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
| 1 | all tokens converge to one shared region | 0.102 | 0.090 | 0.131 | 1 | 0 | 0.081 |
| 2 | all tokens converge to the same region, with a more direct path | 0.102 | 0.090 | 0.131 | 1 | 0 | 0.081 |
| 3 | some tokens cluster around one region, while others diverge away | 0.121 | 0.246 | 0.548 | 1 | 1 | 0.080 |
| 4 | all tokens diverge away into distinct directions | 1.319 | 1.163 | 1.572 | 0 | 5 | nan |
| 5 | all tokens diverge maximally — pairs scatter to the full periphery | 0.946 | 0.952 | 1.745 | 0 | 5 | nan |

Figure: `s1_token_trajectories_5tok.png`

Suggested caption:

> Synthetic Scenario-1 token trajectories (unit-norm PCA scale). Cases 1 and 2 converge to one shared endpoint region; Case 3 keeps a convergent token cluster while some tokens diverge; Cases 4 and 5 fan tokens outward with progressively larger spread.
