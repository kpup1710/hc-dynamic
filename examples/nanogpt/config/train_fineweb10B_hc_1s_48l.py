# FineWeb10B with HyperConnections (1 stream, 48 layers)
# ~20M param GPT-2 style model
# 1-stream HC: learnable scalar H_res (unlike baseline identity skip)
#
# Usage:
#   python train.py config/train_fineweb10B_hc_1s_48l.py
#   torchrun --standalone --nproc_per_node=4 train.py config/train_fineweb10B_hc_1s_48l.py

out_dir = "out-fineweb10B-hc-1s-48l"
wandb_run_name = "hc-1s-48l"
wandb_project = "mhc-nanogpt-48"

dataset = "fineweb10B"

# model
block_size = 1024
n_layer = 48
n_head = 6
n_embd = 150
dropout = 0.0
bias = False

batch_size = 64
gradient_accumulation_steps = 1
max_iters = 20000
eval_interval = 500
log_interval = 10
eval_iters = 100

# optimizer
learning_rate = 6e-4
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

# lr schedule
warmup_iters = 2000
lr_decay_iters = 20000
min_lr = 6e-5

# dtype
dtype = "bfloat16"

# hyper-connections: ENABLED (1 stream — learnable scalar residual)
hc_num_streams = 1
hc_num_fracs = 1
hc_disable = False
