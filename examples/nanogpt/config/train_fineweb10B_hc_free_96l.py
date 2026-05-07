exec(open("config/train_fineweb10B_hc_vwonly_h09_96l.py").read())

out_dir = "out-fineweb10B-hc-free-96l"
wandb_run_name = "hc-free-96l"
wandb_job_type = "free-learnable"
wandb_tags = ["fineweb10B", "hc-free", "96-layer", "fixed-neg-id-wv", "possymqk", "h09-correction"]
