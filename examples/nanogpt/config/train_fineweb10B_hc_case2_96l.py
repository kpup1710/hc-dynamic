# Real-model analogue of hc-simulation.md Case 2 at 96 layers.
# Conditions: fixed W_v = -I; one h_i > 1, remaining h_i < 1,
# sum_i 1/(1-h_i) < -n_layer.
# Use nonzero subcritical background h=-0.5 for the remaining layers.

exec(open("config/train_fineweb10B_hc_case2_48l.py").read())

n_layer = 96
out_dir = "out-fineweb10B-hc-case2-96l"
wandb_run_name = "hc-case2-96l"
wandb_tags = ["fineweb10B", "hc-case2", "L96", "negsymwv", "possymqk", "case-dynamics"]
subcritical_h = -0.5
rest_sum = (n_layer - 1) / (1.0 - subcritical_h)
supercritical_denom = n_layer + rest_sum + 1.0
attn_case_h_values = tuple([1.0 + 1.0 / supercritical_denom] + [subcritical_h] * (n_layer - 1))
attn_case_beta_values = tuple([1.0] * n_layer)
