exec(open("config/train_fineweb10B_hc_vwonly_96l.py").read())

out_dir = "out-fineweb10B-hc-vwonly-h09-96l"
wandb_run_name = "hc-vwonly-h09-96l"
wandb_job_type = "vwonly-h09"
wandb_tags = ["fineweb10B", "hc-vwonly", "96-layer", "fixed-neg-id-wv", "possymqk", "h09-correction"]

# Apply h_i = 0.9 correction for the first 10 token positions only.
# Everything else is identical to hc-vwonly-96l (no attn_case_dynamics).
gradient_accumulation_steps = 2

attn_h_correction_n = 10
attn_h_correction_value = 0.9
