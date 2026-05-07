# Setting 2.3 from hc_96l_config_hyperparameters.md.
# W_v has one positive eigenvalue throughout training and all other eigenvalues negative.
# All token h_i < 1 and sum_i alpha_i beta_i/(1-h_i) > L/lambda_max, with L=#tokens
# and lambda_max fixed to 1.

exec(open("config/train_fineweb10B_hc_1s_negsymwv_48l.py").read())

n_layer = 96
out_dir = "out-fineweb10B-hc-s2-case3-96l"
wandb_run_name = "hc-s2-case3-96l"
wandb_job_type = "setting2-case3"
wandb_tags = ["fineweb10B", "hc-s2-case3", "96-layer", "token-h", "fixed-spectrum-wv", "case-dynamics"]

negative_symmetric_wv = False
fixed_negative_identity_wv = False
signed_symmetric_wv = False
fixed_spectrum_symmetric_wv = True
wv_num_positive = 1
positive_symmetric_qk = False

attn_case_dynamics = True
num_tokens = block_size
subcritical_h = 0.9
attn_case_alpha_values = tuple([1.0] * num_tokens)
attn_case_h_values = tuple([subcritical_h] * num_tokens)
attn_case_beta_values = tuple([1.0] * num_tokens)
attn_case_trainable = False
