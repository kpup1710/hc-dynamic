# Real-model control: fix the value projection W_v = -I and enforce
# positive-semidefinite QK scores by tying Q=K.
# No explicit h-case dynamics; use the normal HC residual path.

exec(open("config/train_fineweb10B_hc_1s_negsymwv_48l.py").read())

out_dir = "out-fineweb10B-hc-vwonly-48l"
wandb_run_name = "hc-vwonly-48l"
wandb_job_type = "vwonly"
wandb_tags = ["fineweb10B", "hc-vwonly", "L48", "fixed-neg-id-wv", "possymqk"]

positive_symmetric_qk = True
fixed_negative_identity_wv = True
attn_case_dynamics = False
