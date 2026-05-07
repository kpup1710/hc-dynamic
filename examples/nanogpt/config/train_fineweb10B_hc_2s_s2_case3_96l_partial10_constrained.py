exec(open("config/train_fineweb10B_hc_2s_shc_96l.py").read())

fixed_negative_identity_wv = False
fixed_spectrum_symmetric_wv = True
wv_num_positive = 1
wv_constrained_n = 10
shc_2s_case = "s2_case3"
shc_2s_H = ((-0.25, -0.8), (0.8, -0.25))
out_dir = "out-fineweb10B-hc-2s-s2-case3-96l-partial10"
wandb_run_name = "hc-2s-s2-case3-96l-partial10"
wandb_job_type = "2stream-setting2-case3-partial10"
wandb_tags = ["fineweb10B", "hc-2s-s2-case3", "2-stream-shc", "96-layer", "fixed-spectrum-wv", "free-qk"]
