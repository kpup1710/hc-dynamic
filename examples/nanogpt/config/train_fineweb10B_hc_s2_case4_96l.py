# Setting 2.4 from hc_96l_config_hyperparameters.md.
# W_v has one positive eigenvalue throughout training and all other eigenvalues negative.
# Free choice with m=#(h_i < 1) >= 1; this config uses m=1.

exec(open("config/train_fineweb10B_hc_1s_negsymwv_48l.py").read())

n_layer = 96
out_dir = "out-fineweb10B-hc-s2-case4-96l"
wandb_run_name = "hc-s2-case4-96l"
wandb_job_type = "setting2-case4"
wandb_tags = ["fineweb10B", "hc-s2-case4", "96-layer", "token-h", "fixed-spectrum-wv", "case-dynamics"]

negative_symmetric_wv = False
fixed_negative_identity_wv = False
signed_symmetric_wv = False
fixed_spectrum_symmetric_wv = True
wv_num_positive = 1
positive_symmetric_qk = False

attn_case_dynamics = True
num_tokens = block_size
attn_case_alpha_values = tuple([1.0] * num_tokens)
attn_case_h_values = tuple([0.5] + [1.1] * (num_tokens - 1))
attn_case_beta_values = tuple([1.0] * num_tokens)
attn_case_trainable = False
