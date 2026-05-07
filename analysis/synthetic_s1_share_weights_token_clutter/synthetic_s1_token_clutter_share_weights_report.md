# Synthetic Scenario-1 (Shared Weights) Token Trajectory Visualization

Illustrative synthetic data. No pretrained model, checkpoint, or activation dump used.

## Visual Design

Each panel shows 24 token trajectories (4 sequences × 6 positions) across depth.

- Case 1 & 2: all tokens converge to the origin
- Case 3: transition — two diffuse blobs partially overlapping near origin
- Case 4 & 5: tokens converge to two well-separated symmetric nonzero clusters

| Case | Description | Endpoint median pairwise | Mean endpoint pairwise | Max endpoint pairwise |
| --- | --- | ---: | ---: | ---: |
| 1 | all tokens converge to the origin (wide arcs) | 0.067 | 0.059 | 0.099 |
| 2 | all tokens converge to the origin (more direct paths) | 0.067 | 0.059 | 0.099 |
| 3 | transition — two diffuse blobs beginning to separate near origin | 0.418 | 0.452 | 1.023 |
| 4 | tokens converge to one of two nonzero symmetric clusters | 0.896 | 0.591 | 1.200 |
| 5 | tokens converge to two larger-amplitude symmetric clusters | 1.193 | 0.730 | 1.458 |

Figure: `synthetic_s1_token_trajectories_share_weights.png`
