# Synthetic Scenario-2 (Shared Weights, 2 tok/seq) Token Trajectory Visualization

Illustrative synthetic data. No pretrained model, checkpoint, or activation dump used.

Each panel shows 8 token trajectories (4 sequences × 2 tokens) across depth.

- Case 1: all tokens converge to the origin
- Case 2: critical — tokens land on a diffuse ring around the origin
- Case 3: tokens diverge into 4 cross-sequence directional clusters
- Case 4: maximal divergence — 4 pairs scatter to the periphery

| Case | Description | Endpoint median pairwise | Mean | Max |
| --- | --- | ---: | ---: | ---: |
| 1 | all tokens converge to the origin | 0.070 | 0.064 | 0.100 |
| 2 | critical — tokens orbit the origin, landing on a diffuse ring | 0.504 | 0.458 | 0.720 |
| 3 | tokens diverge into 4 cross-sequence clusters | 1.176 | 1.044 | 1.623 |
| 4 | maximal divergence — 4 cross-sequence pairs scatter to the periphery | 1.425 | 1.382 | 2.058 |

Figure: `synthetic_s2_token_trajectories_2tok_share_weights.png`
