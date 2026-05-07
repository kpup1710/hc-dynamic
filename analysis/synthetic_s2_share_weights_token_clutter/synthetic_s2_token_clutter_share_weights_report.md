# Synthetic Scenario-2 (Shared Weights) Token Trajectory Visualization

Illustrative synthetic data. No pretrained model, checkpoint, or activation dump used.

## Visual Design

Each panel shows 24 token trajectories (4 sequences × 6 positions) across depth.

- Case 1: all tokens converge to the origin
- Case 2: critical — tokens land on a diffuse ring around the origin
- Case 3: tokens diverge into 6 directional clusters
- Case 4: maximal divergence — 12 pairs scatter to the periphery

| Case | Description | Endpoint median pairwise | Mean endpoint pairwise | Max endpoint pairwise |
| --- | --- | ---: | ---: | ---: |
| 1 | all tokens converge to the origin | 0.067 | 0.059 | 0.099 |
| 2 | critical — tokens orbit the origin, landing on a diffuse ring | 0.483 | 0.423 | 0.714 |
| 3 | all tokens diverge into 6 distinct directional clusters | 1.215 | 1.006 | 1.683 |
| 4 | maximal divergence — 12 cross-sequence pairs scatter to the periphery | 1.471 | 1.325 | 2.089 |

Figure: `synthetic_s2_token_trajectories_share_weights.png`
