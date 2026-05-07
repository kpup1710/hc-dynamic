# Real-model control: fix the value projection W_v = -I and enforce
# positive-semidefinite QK scores by tying Q=K at 96 layers.
# No explicit h-case dynamics; use the normal HC residual path.

exec(open("config/train_fineweb10B_hc_vwonly_48l.py").read())

n_layer = 96
out_dir = "out-fineweb10B-hc-vwonly-96l"
wandb_run_name = "hc-vwonly-96l"
wandb_tags = ["fineweb10B", "hc-vwonly", "L96", "fixed-neg-id-wv", "possymqk"]
