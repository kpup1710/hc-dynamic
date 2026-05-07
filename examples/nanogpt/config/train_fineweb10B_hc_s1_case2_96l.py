# Setting 1.2 from hc_96l_config_hyperparameters.md.
# W_v has all negative eigenvalues throughout training; h_1 > 1, h_i < 1 for token i>=2,
# and sum_i alpha_i beta_i/(1-h_i) < L/lambda_max with L=#tokens and lambda_max fixed to -1.

exec(open("config/train_fineweb10B_hc_1s_negsymwv_48l.py").read())

n_layer = 96
out_dir = "out-fineweb10B-hc-s1-case2-96l"
wandb_run_name = "hc-s1-case2-96l"
wandb_job_type = "setting1-case2"
wandb_tags = ["fineweb10B", "hc-s1-case2", "96-layer", "token-h", "fixed-spectrum-wv", "case-dynamics"]

negative_symmetric_wv = False
fixed_negative_identity_wv = False
signed_symmetric_wv = False
fixed_spectrum_symmetric_wv = True
wv_num_positive = 0
positive_symmetric_qk = False

attn_case_dynamics = True
num_tokens = block_size
subcritical_h = 0.9
rest_sum = (num_tokens - 1) / (1.0 - subcritical_h)
denom = num_tokens + rest_sum + 1.0
attn_case_alpha_values = tuple([1.0] * num_tokens)
attn_case_h_values = tuple([1.0 + 1.0 / denom] + [subcritical_h] * (num_tokens - 1))
attn_case_beta_values = tuple([1.0] * num_tokens)
attn_case_trainable = False
