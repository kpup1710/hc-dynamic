# Scenario-1 Token Clutter Summary

## Metric Definition

For each scenario-1 case, I measure how spread out the selected token trajectories are at the final captured layer.
The selected tokens are the first 10 token positions used by the coalescence analysis.

For one input sequence, let `z_i` be the final activation vector for token `i` at the endpoint layer.
The script computes every pairwise endpoint distance `d_ij = ||z_i - z_j||_2` for token pairs `i < j`.
With 10 selected tokens, this gives 45 endpoint distances per sequence.

The per-sequence clutter value is the median of those 45 distances.
The reported `Clutter score` is the mean of that per-sequence median across all sampled sequences:

```text
clutter_score(case) = mean_sequences median_token_pairs ||z_i - z_j||_2
```

Lower `Clutter score` means the token endpoints occupy a smaller region of activation space.
That is the numerical proxy for less visual clutter in the trajectory plots.
I use the median pairwise distance instead of the minimum distance because a single close token pair can be misleading, and instead of the maximum distance because one outlier token can dominate the result.

`log10 score` is just `log10(Clutter score)`, which makes order-of-magnitude changes easier to read.
`Mean max pairwise` is included as a supporting spread measure: it is the average, over sequences, of the largest token-token endpoint distance.
`Close pairs` and `Largest cluster` use the coalescence threshold from the upstream analysis, so they measure strict endpoint coalescence rather than general clutter.

## Result

By the main clutter score, case 4 is 1.18e+08x lower than case 1 (2.899e+09 -> 24.521).
Cases 3 and 4 are close by this metric, so the strongest conclusion is that scenario-1 trajectories become much less cluttered from cases 1-2 to cases 3-4, rather than strictly decreasing at every step.

| Case | Clutter score | log10 score | Mean max pairwise | Median endpoint norm | Close pairs | Largest cluster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.899e+09 | 9.462 | 1.384e+10 | 26.596 | 0 | 1 |
| 2 | 9.220e+07 | 7.965 | 9.709e+08 | 27.172 | 0 | 1 |
| 3 | 23.248 | 1.366 | 40.869 | 20.046 | 0 | 1 |
| 4 | 24.521 | 1.390 | 40.965 | 20.108 | 0 | 1 |

Plot: `s1_token_clutter_log_endpoint_spread.png`

## Trajectory Visualization

To visually showcase the same effect, use a four-panel trajectory comparison with cases 1-4 side by side.
Use the same sampled sequence and the same token positions in every panel.
The start of each token path is shown with a small circle, and the final endpoint is shown with an `X` marker.
The key visual pattern to look for is whether the final endpoint markers and paths occupy a very large, tangled region or a compact region.

For the full-forward analysis directory, use raw PCA coordinates:

```bash
conda run -n mhc python examples/nanogpt/plot_s1_token_trajectory_comparison.py --mode raw
```

For the attention-only analysis directory produced by `plot_1s_traj.sh`, use unit-norm PCA coordinates:

```bash
conda run -n mhc python examples/nanogpt/plot_s1_token_trajectory_comparison.py \
  --analysis-dir examples/nanogpt/analysis/96l_partial10_token_coalescence_attention_only \
  --mode unit
```

Use the trajectory figure as qualitative evidence and the clutter table above as quantitative evidence.
Because raw PCA coordinates are fit within each run, they are best for within-case shape and spread; the shared-axis four-panel plot is a visual aid, not the formal metric.

Suggested caption:

> Lower endpoint spread indicates less trajectory clutter. In scenario 1, the later cases greatly reduce the token endpoint spread relative to case 1.
