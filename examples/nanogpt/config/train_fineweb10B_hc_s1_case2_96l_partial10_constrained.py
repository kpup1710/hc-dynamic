exec(open("config/train_fineweb10B_hc_vwonly_96l.py").read())

out_dir = "out-fineweb10B-hc-s1-case2-96l-partial10"
wandb_run_name = "hc-s1-case2-96l-partial10"
wandb_job_type = "setting1-case2-partial10"
wandb_tags = ["fineweb10B", "hc-s1-case2", "96-layer", "fixed-neg-id-wv", "possymqk", "h-constrained"]

gradient_accumulation_steps = 2

# Setting 1, Case 1.2: h_0 > 1, h_1..9 < 1, sum(c_i) < threshold=-10.
# h_0=1.001 -> c_0=-1000; h_1..9=0.9 -> c_i=10; sum=-910 < -10. gap=900 > c_min. ✓
attn_h_correction_n = 10
attn_case_constrained_learnable = True
attn_case_constraint_case = "s1_case2"
attn_case_constraint_eps = 1e-6
attn_case_constraint_cmin = 1e-3
attn_case_constraint_lr_scale = 1.0
attn_case_h_only = True
attn_case_h_values = (1.001,) + (0.9,) * 9
attn_case_alpha_values = (1.0,)
attn_case_beta_values = (1.0,)
