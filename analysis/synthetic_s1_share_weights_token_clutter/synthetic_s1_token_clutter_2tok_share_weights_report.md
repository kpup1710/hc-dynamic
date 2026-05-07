# Synthetic Scenario-1 (Shared Weights, 2 tok/seq) Token Trajectory Visualization

Illustrative synthetic data. No pretrained model, checkpoint, or activation dump used.

Each panel shows 8 token trajectories (4 sequences × 2 tokens) across depth.

- Case 1 & 2: all tokens converge to the origin
- Case 3: transition — two diffuse blobs partially overlapping near origin
- Case 4 & 5: tokens converge to two well-separated symmetric nonzero clusters

| Case | Description | Endpoint median pairwise | Mean | Max |
| --- | --- | ---: | ---: | ---: |
| 1 | all tokens converge to the origin (wide arcs) | 0.070 | 0.064 | 0.100 |
| 2 | all tokens converge to the origin (more direct paths) | 0.070 | 0.064 | 0.100 |
| 3 | transition — two diffuse blobs beginning to separate near origin | 0.351 | 0.368 | 0.892 |
| 4 | tokens converge to one of two nonzero symmetric clusters | 0.893 | 0.600 | 1.152 |
| 5 | tokens converge to two larger-amplitude symmetric clusters | 1.191 | 0.758 | 1.417 |

Figure: `synthetic_s1_token_trajectories_2tok_share_weights.png`
