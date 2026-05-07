exec(open("config/train_fineweb10B_hc_vwonly_96l.py").read())

out_dir = "out-fineweb10B-hc-s1-case4-96l-partial10"
wandb_run_name = "hc-s1-case4-96l-partial10"
wandb_job_type = "setting1-case4-partial10"
wandb_tags = ["fineweb10B", "hc-s1-case4", "96-layer", "fixed-neg-id-wv", "possymqk", "h-constrained"]

gradient_accumulation_steps = 2

# Setting 1, Case 1.4: h_0 > 1, h_1..9 < 1, sum(c_i) > threshold=-10.
# h_0=1.1 -> c_0=-10; h_1..9=0.9 -> c_i=10; sum=80 > -10.
# delta=90, upper≈100; 0 < 90 < 100. ✓
attn_h_correction_n = 10
attn_case_constrained_learnable = True
attn_case_constraint_case = "s1_case4"
attn_case_constraint_eps = 1e-6
attn_case_constraint_cmin = 1e-3
attn_case_constraint_lr_scale = 1.0
attn_case_h_only = True
attn_case_h_values = (1.1,) + (0.9,) * 9
attn_case_alpha_values = (1.0,)
attn_case_beta_values = (1.0,)
