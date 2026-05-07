# Real-model analogue of hc-simulation.md Case 5 at 96 layers.
# Conditions: fixed W_v = -I; at least two h_i > 1.

exec(open("config/train_fineweb10B_hc_case5_48l.py").read())

n_layer = 96
out_dir = "out-fineweb10B-hc-case5-96l"
wandb_run_name = "hc-case5-96l"
wandb_tags = ["fineweb10B", "hc-case5", "L96", "negsymwv", "possymqk", "case-dynamics"]
subcritical_h = -0.5
attn_case_h_values = tuple([1.5, 1.2] + [subcritical_h] * (n_layer - 2))
attn_case_beta_values = tuple([1.0] * n_layer)
