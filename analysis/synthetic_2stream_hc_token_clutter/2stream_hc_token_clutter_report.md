# Synthetic 2-Stream HC Token Trajectory Visualization

This figure is illustrative synthetic data. It does not use a pretrained model, checkpoint, or activation dump.
The trajectories are constructed to compare two 2-stream HC settings with four matching cases each.

## Visual Design

Each panel shows 48 stream trajectories: 24 tokens across 2 streams.
Colors identify sequences. Solid lines/circle endpoints are stream 1; dashed lines/square endpoints are stream 2.
Scenario 2 keeps the same case pattern as Scenario 1, but with larger endpoint spread and wider arcs.

- Case 1: all trajectories converge to one shared region
- Case 2: all trajectories converge to one region, with more scatter
- Case 3: some trajectories converge to one region, while others diverge
- Case 4: all trajectories diverge

| Setting | Case | Description | Endpoint median pairwise | Mean endpoint pairwise | Max endpoint pairwise | Num cluster regions | Num diverging trajectories | Max cluster radius |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | all trajectories converge to one shared region | 0.088 | 0.086 | 0.191 | 1 | 0 | 0.105 |
| 1 | 2 | all trajectories converge to one region, with more scatter | 0.151 | 0.149 | 0.308 | 1 | 0 | 0.173 |
| 1 | 3 | some trajectories converge to one region, while others diverge | 0.467 | 0.398 | 1.387 | 1 | 16 | 0.118 |
| 1 | 4 | all trajectories diverge | 1.075 | 0.978 | 1.726 | 0 | 48 | nan |
| 2 | 1 | all trajectories converge to one shared region | 0.109 | 0.107 | 0.236 | 1 | 0 | 0.130 |
| 2 | 2 | all trajectories converge to one region, with more scatter | 0.189 | 0.186 | 0.381 | 1 | 0 | 0.215 |
| 2 | 3 | some trajectories converge to one region, while others diverge | 0.544 | 0.474 | 1.652 | 1 | 16 | 0.147 |
| 2 | 4 | all trajectories diverge | 1.272 | 1.155 | 2.045 | 0 | 48 | nan |

Figure prefix: `2stream_hc_setting1_token_trajectories.png`

Suggested caption:

> Synthetic 2-stream HC token trajectories. Rows compare Scenario 1 and Scenario 2; columns show Cases 1-4. Scenario 2 preserves the same qualitative case pattern but exhibits larger endpoint spread and more diverged trajectories.
