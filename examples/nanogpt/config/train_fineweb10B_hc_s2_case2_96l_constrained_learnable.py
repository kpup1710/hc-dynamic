# Example constrained-learnable variant of Setting 2.2.
# This keeps W_v's spectrum fixed, but makes token-wise alpha_i, beta_i, h_i
# learnable through the constrained parameterization implemented in model.py.

exec(open("config/train_fineweb10B_hc_s2_case2_96l.py").read())

out_dir = "out-fineweb10B-hc-s2-case2-96l-constrained"
wandb_run_name = "hc-s2-case2-96l-constrained"
wandb_job_type = "setting2-case2-constrained"
wandb_tags = [
    "fineweb10B",
    "hc-s2-case2",
    "96-layer",
    "fixed-spectrum-wv",
    "case-dynamics",
    "attn-case-constrained",
]

attn_case_trainable = False
attn_case_constrained_learnable = True
attn_case_constraint_case = "s2_case2"
attn_case_constraint_eps = 1e-6
attn_case_constraint_cmin = 1e-3
attn_case_constraint_lr_scale = 1.0
