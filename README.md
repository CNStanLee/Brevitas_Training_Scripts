# Brevitas_Training_Scripts
- python 3.10.12
- brevitas 0.11.0

# Models

MNIST SFC (1bit) (784) → FC(256) → FC(256) → FC(256) → FC(10) FINN 96%
JET   JSC-M (64,32,32,32,5, LUT) PloyLUT

python run_mnist_sfc.py --gpu 0

python run_mnist_sfc.py --gpu 0 --evaluate --export_qonnx \
    --resume results/sfc_1w1a_20260216_112828/checkpoints/best.tar \
    --experiment_name sfc_1w1a_20260216_112828

python run_mnist_sfc_prune.py --gpu 0 \
    --resume results/sfc_1w1a_20260216_112828/checkpoints/best.tar \
    --target_sparsity 0.9 --pruning_rounds 5 --finetune_epochs 20

python run_mnist_sfc_gradual_prune.py --gpu 0 \
--target_sparsity 0.9 --epochs 200 \
--prune_start 10 --prune_end 150 --prune_freq 5

python run_mnist_sfc_prune_optimized.py --gpu 0 --target_sparsity 0.9 --epochs 8 --prune_start 3 --prune_end 6 --prune_freq 1 --rewind_epoch 2 --rewind_mode weight --lr_warmup 1 --experiment_name _test_opt_dry 2>&1 | head -120

python run_mnist_sfc_prune_distill.py --gpu 0 \
    --teacher_checkpoint results/sfc_1w1a_20260216_112828/checkpoints/best.tar \
    --target_sparsity 0.9 --epochs 200 \
    --prune_start 10 --prune_end 120 --prune_freq 5 \
    --rewind_epoch 5 --rewind_mode weight \
    --distill_alpha 0.5 --distill_temperature 4.0

# 默认设置 (T=10, sequential training)
python run_mnist_sfc_noprop_prune.py --gpu 0 \
    --target_sparsity 0.9 --epochs 100 \
    --prune_start 10 --prune_end 60 --prune_freq 5

# 快速模式 (random block sampling, ~10x faster per epoch)
python run_mnist_sfc_noprop_prune.py --gpu 0 \
    --training_mode random --target_sparsity 0.9 --epochs 100


# 完整训练 + 90% 剪枝
python run_mnist_sfc_bnn_noprop_prune.py --gpu 0 \
    --T 10 --hidden_dim 256 --epochs 100 \
    --target_sparsity 0.9 --prune_start 10 --prune_end 60 --prune_freq 5

# 无剪枝基线
python run_mnist_sfc_bnn_noprop_prune.py --gpu 0 \
    --T 10 --hidden_dim 256 --epochs 100 --target_sparsity 0.0


python run_mnist_sfc_noprop_prune.py --gpu 0 \
  --target_sparsity 0.95 --epochs 120 \
  --prune_start 5 --prune_end 80