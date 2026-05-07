# Real-model analogue of hc-simulation.md Case 5.
# Conditions: fixed W_v = -I; at least two h_i > 1.

exec(open("config/train_fineweb10B_hc_1s_negsymwv_48l.py").read())

out_dir = "out-fineweb10B-hc-case5-48l"
wandb_run_name = "hc-case5-48l"
wandb_job_type = "case5"
wandb_tags = ["fineweb10B", "hc-case5", "negsymwv", "possymqk", "case-dynamics"]

positive_symmetric_qk = True
fixed_negative_identity_wv = True
attn_case_dynamics = True
subcritical_h = -0.5
attn_case_h_values = tuple([1.5, 1.2] + [subcritical_h] * (n_layer - 2))
attn_case_beta_values = tuple([1.0] * n_layer)
attn_case_trainable = False
