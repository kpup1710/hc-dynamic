exec(open("config/train_fineweb10B_hc_vwonly_96l.py").read())

# 2-stream SHC model from hc_2s_96l_config_hyperparameters.md.
# H, alpha, and beta are shared across layers and tokens.
hc_num_streams = 2
hc_num_fracs = 1
hc_disable = False
shc_2s_dynamics = True
shc_2s_alpha = (0.5, 0.5)
shc_2s_beta = (0.5, 0.5)
shc_2s_constraint_eps = 1e-6
shc_2s_constrained_n = 10

# SHC supplies the attention residual dynamics. Do not also apply the
# older 1-stream token-wise h-correction path.
attn_case_dynamics = False
attn_case_constrained_learnable = False
attn_h_correction_n = 0

# The markdown leaves W_q^T W_k unconstrained.
positive_symmetric_qk = False

out_dir = "out-fineweb10B-hc-2s-shc-96l"
wandb_run_name = "hc-2s-shc-96l"
wandb_job_type = "2stream-shc"
wandb_tags = ["fineweb10B", "hc-2s-shc", "2-stream", "96-layer", "fixed-wv", "free-qk"]
