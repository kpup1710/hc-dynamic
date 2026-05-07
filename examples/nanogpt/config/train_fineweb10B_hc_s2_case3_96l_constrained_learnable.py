# Constrained-learnable variant of Setting 2.3.

exec(open("config/train_fineweb10B_hc_s2_case3_96l.py").read())

out_dir = "out-fineweb10B-hc-s2-case3-96l-constrained"
wandb_run_name = "hc-s2-case3-96l-constrained"
wandb_job_type = "setting2-case3-constrained"
wandb_tags = [
    "fineweb10B",
    "hc-s2-case3",
    "96-layer",
    "fixed-spectrum-wv",
    "case-dynamics",
    "attn-case-constrained",
]

attn_case_trainable = False
attn_case_constrained_learnable = True
attn_case_constraint_case = "s2_case3"
attn_case_constraint_eps = 1e-6
attn_case_constraint_cmin = 1e-3
attn_case_constraint_lr_scale = 1.0
