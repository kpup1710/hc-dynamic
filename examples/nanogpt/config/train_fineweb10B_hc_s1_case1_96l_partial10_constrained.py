exec(open("config/train_fineweb10B_hc_vwonly_96l.py").read())

out_dir = "out-fineweb10B-hc-s1-case1-96l-partial10"
wandb_run_name = "hc-s1-case1-96l-partial10"
wandb_job_type = "setting1-case1-partial10"
wandb_tags = ["fineweb10B", "hc-s1-case1", "96-layer", "fixed-neg-id-wv", "possymqk", "h-constrained"]

gradient_accumulation_steps = 2

# h correction for first 10 tokens only; alpha=beta=1 fixed (h_only)
# Setting 1, Case 1.1: all h_i < 1.  With lambda_max=-1, threshold=-10.
# h_i=0.9 -> c_i=10 > 0 for all i; no threshold condition for case1. ✓
attn_h_correction_n = 10
attn_case_constrained_learnable = True
attn_case_constraint_case = "s1_case1"
attn_case_constraint_eps = 1e-6
attn_case_constraint_cmin = 1e-3
attn_case_constraint_lr_scale = 1.0
attn_case_h_only = True
attn_case_h_values = (0.9,) * 10
attn_case_alpha_values = (1.0,)
attn_case_beta_values = (1.0,)
