exec(open("config/train_fineweb10B_hc_2s_shc_96l.py").read())

shc_2s_case = "s1_case2"
shc_2s_H = ((-0.5, 0.0), (0.0, 0.0))
out_dir = "out-fineweb10B-hc-2s-s1-case2-96l-partial10"
wandb_run_name = "hc-2s-s1-case2-96l-partial10"
wandb_job_type = "2stream-setting1-case2-partial10"
wandb_tags = ["fineweb10B", "hc-2s-s1-case2", "2-stream-shc", "96-layer", "fixed-neg-id-wv", "free-qk"]
