# Real-model analogue of hc-simulation.md Case 1 at 96 layers.
# Conditions: fixed W_v = -I, tied Q=K for positive-semidefinite QK scores,
# all h_i < 0.

exec(open("config/train_fineweb10B_hc_case1_48l.py").read())

n_layer = 96
out_dir = "out-fineweb10B-hc-case1-96l"
wandb_run_name = "hc-case1-96l"
wandb_tags = ["fineweb10B", "hc-case1", "L96", "negsymwv", "possymqk", "case-dynamics"]
attn_case_h_values = tuple([-0.5] * n_layer)
attn_case_beta_values = tuple([1.0] * n_layer)
