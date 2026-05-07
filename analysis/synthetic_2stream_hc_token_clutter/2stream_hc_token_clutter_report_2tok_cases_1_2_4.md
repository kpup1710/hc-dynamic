# Synthetic 2-Stream HC Token Trajectory Visualization

This figure is illustrative synthetic data. It does not use a pretrained model, checkpoint, or activation dump.
The trajectories are constructed to compare two 2-stream HC settings with four matching cases each.

## Visual Design

Each panel shows 16 stream trajectories: 8 tokens across 2 streams.
Colors identify sequences. Solid lines/circle endpoints are stream 1; dashed lines/square endpoints are stream 2.
Scenario 2 keeps the same case pattern as Scenario 1, but with larger endpoint spread and wider arcs.

- Case 1: all trajectories converge to one shared region
- Case 2: all trajectories converge to one region, with more scatter
- Case 3: some trajectories converge to one region, while others diverge
- Case 4: all trajectories diverge

| Setting | Case | Description | Endpoint median pairwise | Mean endpoint pairwise | Max endpoint pairwise | Num cluster regions | Num diverging trajectories | Max cluster radius |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | all trajectories converge to one shared region | 0.087 | 0.088 | 0.181 | 1 | 0 | 0.099 |
| 1 | 2 | all trajectories converge to one region, with more scatter | 0.160 | 0.151 | 0.285 | 1 | 0 | 0.161 |
| 1 | 3 | some trajectories converge to one region, while others diverge | 0.525 | 0.485 | 1.242 | 1 | 8 | 0.105 |
| 1 | 4 | all trajectories diverge | 1.008 | 0.973 | 1.747 | 0 | 16 | nan |
| 2 | 1 | all trajectories converge to one shared region | 0.109 | 0.109 | 0.222 | 1 | 0 | 0.123 |
| 2 | 2 | all trajectories converge to one region, with more scatter | 0.201 | 0.189 | 0.353 | 1 | 0 | 0.200 |
| 2 | 3 | some trajectories converge to one region, while others diverge | 0.620 | 0.576 | 1.483 | 1 | 8 | 0.131 |
| 2 | 4 | all trajectories diverge | 1.188 | 1.148 | 2.072 | 0 | 16 | nan |

Figure prefix: `2stream_hc_setting1_token_trajectories_2tok_cases_1_2_4.png`

Suggested caption:

> Synthetic 2-stream HC token trajectories. Rows compare Scenario 1 and Scenario 2; columns show Cases 1-4. Scenario 2 preserves the same qualitative case pattern but exhibits larger endpoint spread and more diverged trajectories.
