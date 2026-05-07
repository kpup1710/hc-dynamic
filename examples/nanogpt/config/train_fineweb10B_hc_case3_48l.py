# Real-model analogue of hc-simulation.md Case 3.
# Fixed value projection W_v = -I.
# Conditions: same as Case 2 but equality. Use nonzero subcritical
# background h=-0.5 for the remaining layers:
# sum_i 1/(1-h_i) = -n_layer.

exec(open("config/train_fineweb10B_hc_1s_negsymwv_48l.py").read())

out_dir = "out-fineweb10B-hc-case3-48l"
wandb_run_name = "hc-case3-48l"
wandb_job_type = "case3"
wandb_tags = ["fineweb10B", "hc-case3", "negsymwv", "possymqk", "case-dynamics"]

positive_symmetric_qk = True
fixed_negative_identity_wv = True
attn_case_dynamics = True
subcritical_h = -0.5
rest_sum = (n_layer - 1) / (1.0 - subcritical_h)
supercritical_denom = n_layer + rest_sum
attn_case_h_values = tuple([1.0 + 1.0 / supercritical_denom] + [subcritical_h] * (n_layer - 1))
attn_case_beta_values = tuple([1.0] * n_layer)
attn_case_trainable = False
