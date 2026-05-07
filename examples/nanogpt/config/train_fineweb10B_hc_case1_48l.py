# Real-model analogue of hc-simulation.md Case 1.
# Conditions: fixed W_v = -I, tied Q=K for positive-semidefinite QK scores,
# all h_i < 0.

exec(open("config/train_fineweb10B_hc_1s_negsymwv_48l.py").read())

out_dir = "out-fineweb10B-hc-case1-48l"
wandb_run_name = "hc-case1-48l"
wandb_job_type = "case1"
wandb_tags = ["fineweb10B", "hc-case1", "negsymwv", "possymqk", "case-dynamics"]

positive_symmetric_qk = True
fixed_negative_identity_wv = True
attn_case_dynamics = True
attn_case_h_values = tuple([-0.5] * n_layer)
attn_case_beta_values = tuple([1.0] * n_layer)
attn_case_trainable = False
