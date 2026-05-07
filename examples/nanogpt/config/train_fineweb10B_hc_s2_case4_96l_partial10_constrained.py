exec(open("config/train_fineweb10B_hc_vwonly_96l.py").read())

out_dir = "out-fineweb10B-hc-s2-case4-96l-partial10"
wandb_run_name = "hc-s2-case4-96l-partial10"
wandb_job_type = "setting2-case4-partial10"
wandb_tags = ["fineweb10B", "hc-s2-case4", "96-layer", "fixed-spectrum-wv", "possymqk", "h-constrained"]

gradient_accumulation_steps = 2

# Setting 2 requires lambda_max > 0: use fixed-spectrum Wv with 1 positive eigenvalue.
negative_symmetric_wv = False
fixed_negative_identity_wv = False
fixed_spectrum_symmetric_wv = True
wv_num_positive = 1   # lambda_max = +1 -> threshold = 10/1 = 10
wv_constrained_n = 10  # fixed-spectrum W_v only for positions 0-9

# m=1: h_0<1 c_0=2>0; h_1..9>1 c_i=-10<0 ✓
attn_h_correction_n = 10
attn_case_constrained_learnable = True
attn_case_constraint_case = "s2_case4"
attn_case_constraint_eps = 1e-6
attn_case_constraint_cmin = 1e-3
attn_case_constraint_lr_scale = 1.0
attn_case_h_only = True
attn_case_h_values = (0.5,) + (1.1,) * 9
attn_case_alpha_values = (1.0,)
attn_case_beta_values = (1.0,)
