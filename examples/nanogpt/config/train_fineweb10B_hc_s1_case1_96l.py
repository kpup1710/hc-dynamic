# Setting 1.1 from hc_96l_config_hyperparameters.md.
# All eigenvalues of W_v are negative throughout training and h_i < 1 for all token positions.

exec(open("config/train_fineweb10B_hc_1s_negsymwv_48l.py").read())

n_layer = 96
out_dir = "out-fineweb10B-hc-s1-case1-96l"
wandb_run_name = "hc-s1-case1-96l"
wandb_job_type = "setting1-case1"
wandb_tags = ["fineweb10B", "hc-s1-case1", "96-layer", "token-h", "fixed-spectrum-wv", "case-dynamics"]

negative_symmetric_wv = False
fixed_negative_identity_wv = False
signed_symmetric_wv = False
fixed_spectrum_symmetric_wv = True
wv_num_positive = 0
positive_symmetric_qk = False

attn_case_dynamics = True
num_tokens = block_size
attn_case_alpha_values = tuple([1.0] * num_tokens)
attn_case_h_values = tuple([0.9] * num_tokens)
attn_case_beta_values = tuple([1.0] * num_tokens)
attn_case_trainable = False
