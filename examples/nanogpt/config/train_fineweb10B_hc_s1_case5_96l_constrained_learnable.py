# Constrained-learnable variant of Setting 1.5.

exec(open("config/train_fineweb10B_hc_s1_case5_96l.py").read())

out_dir = "out-fineweb10B-hc-s1-case5-96l-constrained"
wandb_run_name = "hc-s1-case5-96l-constrained"
wandb_job_type = "setting1-case5-constrained"
wandb_tags = [
    "fineweb10B",
    "hc-s1-case5",
    "96-layer",
    "fixed-spectrum-wv",
    "case-dynamics",
    "attn-case-constrained",
]

attn_case_trainable = False
attn_case_constrained_learnable = True
attn_case_constraint_case = "s1_case5"
attn_case_constraint_eps = 1e-6
attn_case_constraint_cmin = 1e-3
attn_case_constraint_lr_scale = 1.0
