exec(open("config/train_fineweb10B_hc_vwonly_96l.py").read())

out_dir = "out-fineweb10B-hc-s1-case3-96l-partial10"
wandb_run_name = "hc-s1-case3-96l-partial10"
wandb_job_type = "setting1-case3-partial10"
wandb_tags = ["fineweb10B", "hc-s1-case3", "96-layer", "fixed-neg-id-wv", "possymqk", "h-constrained"]

gradient_accumulation_steps = 2

# Setting 1, Case 1.3: h_0 > 1, h_1..9 < 1, sum(c_i) = threshold=-10 exactly.
# Formula: denom = n + (n-1)/(1-subcritical_h) = 10 + 9/0.1 = 100; h_0 = 1 + 1/100 = 1.01
# c_0=-100, c_1..9=10; sum=-100+90=-10 = threshold. ✓
attn_h_correction_n = 10
attn_case_constrained_learnable = True
attn_case_constraint_case = "s1_case3"
attn_case_constraint_eps = 1e-6
attn_case_constraint_cmin = 1e-3
attn_case_constraint_lr_scale = 1.0
attn_case_h_only = True
attn_case_h_values = (1.01,) + (0.9,) * 9
attn_case_alpha_values = (1.0,)
attn_case_beta_values = (1.0,)
