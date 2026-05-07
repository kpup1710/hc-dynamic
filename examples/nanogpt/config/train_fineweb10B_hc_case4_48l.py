# Real-model analogue of hc-simulation.md Case 4.
# Conditions: fixed W_v = -I; same as Case 2 but sum_i 1/(1-h_i) > -n_layer.
# Use nonzero subcritical background h=-0.5 for the remaining layers.

exec(open("config/train_fineweb10B_hc_1s_negsymwv_48l.py").read())

out_dir = "out-fineweb10B-hc-case4-48l"
wandb_run_name = "hc-case4-48l"
wandb_job_type = "case4"
wandb_tags = ["fineweb10B", "hc-case4", "negsymwv", "possymqk", "case-dynamics"]

positive_symmetric_qk = True
fixed_negative_identity_wv = True
attn_case_dynamics = True
subcritical_h = -0.5
attn_case_h_values = tuple([1.5] + [subcritical_h] * (n_layer - 1))
attn_case_beta_values = tuple([1.0] * n_layer)
attn_case_trainable = False
