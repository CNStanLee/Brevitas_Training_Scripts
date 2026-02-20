#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MNIST SFC Post-Training Pruning & Retraining Script
=====================================================

Load a pre-trained quantized SFC model, apply unstructured weight pruning to
a target sparsity (e.g. 90%), and fine-tune (retrain) to recover accuracy.

Supports two pruning strategies:
  1. One-shot:  Prune to target sparsity at once, then fine-tune.
  2. Iterative: Gradually increase sparsity over multiple rounds,
                fine-tuning between each round.

Usage examples:
    # One-shot prune to 90% sparsity, fine-tune 50 epochs
    python run_mnist_sfc_prune.py --gpu 0 \
        --resume results/sfc_1w1a_20260216_112828/checkpoints/best.tar \
        --target_sparsity 0.9 --finetune_epochs 50

    # Iterative pruning: 5 rounds to reach 90%, 20 epochs each
    python run_mnist_sfc_prune.py --gpu 0 \
        --resume results/sfc_1w1a_20260216_112828/checkpoints/best.tar \
        --target_sparsity 0.9 --pruning_rounds 5 --finetune_epochs 20

    # Evaluate a pruned checkpoint
    python run_mnist_sfc_prune.py --gpu 0 --evaluate \
        --resume results/pruned_sfc_sp90/checkpoints/best.tar

    # Export pruned model to QONNX
    python run_mnist_sfc_prune.py --gpu 0 --evaluate --export_qonnx \
        --resume results/pruned_sfc_sp90/checkpoints/best.tar
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from datasets.mnist import get_mnist_dataset
from models.FC import FC
from models.losses import SqrHingeLoss
from brevitas.nn import QuantLinear


# ============================= Utilities ====================================

class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].flatten().float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_sfc_model(weight_bit_width=1, act_bit_width=1, in_bit_width=1,
                     hidden_features=None, num_classes=10, in_channels=1):
    if hidden_features is None:
        hidden_features = [256, 256, 256]
    return FC(
        num_classes=num_classes,
        weight_bit_width=weight_bit_width,
        act_bit_width=act_bit_width,
        in_bit_width=in_bit_width,
        in_channels=in_channels,
        out_features=hidden_features,
        in_features=(28, 28),
    )


# ========================= Pruning Helpers ==================================

def get_prunable_layers(model):
    """Return list of (module, 'weight') for all QuantLinear layers."""
    layers = []
    for name, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            layers.append((mod, 'weight'))
    return layers


def apply_global_pruning(model, sparsity):
    """
    Apply global unstructured L1 pruning across all QuantLinear layers.
    `sparsity` is the fraction of weights to zero out (0.0 to 1.0).
    """
    layers = get_prunable_layers(model)
    prune.global_unstructured(
        layers,
        pruning_method=prune.L1Unstructured,
        amount=sparsity,
    )
    return model


def get_model_sparsity(model):
    """
    Compute overall weight sparsity across all QuantLinear layers.
    Returns (total_zeros, total_params, sparsity_fraction).
    """
    total_zeros = 0
    total_params = 0
    for name, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            w = mod.weight.data
            total_params += w.numel()
            total_zeros += (w == 0).sum().item()
    sparsity = total_zeros / total_params if total_params > 0 else 0.0
    return total_zeros, total_params, sparsity


def print_layer_sparsity(model):
    """Print per-layer sparsity report."""
    print(f"  {'Layer':<35} {'Shape':<18} {'Total':>8} {'Zeros':>8} {'Sparsity':>10}")
    print("  " + "-" * 83)
    for name, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            w = mod.weight.data
            numel = w.numel()
            zeros = (w == 0).sum().item()
            sp = zeros / numel * 100
            print(f"  {name:<35} {str(list(w.shape)):<18} {numel:>8} {zeros:>8} {sp:>9.2f}%")
    total_z, total_p, total_sp = get_model_sparsity(model)
    print("  " + "-" * 83)
    print(f"  {'Overall':<35} {'':<18} {total_p:>8} {total_z:>8} {total_sp*100:>9.2f}%")


def make_pruning_permanent(model):
    """
    Remove pruning re-parametrization, making the zero-mask permanent.
    After this, pruned weights are truly zero in `weight` (no more `weight_orig`/`weight_mask`).
    """
    for name, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            try:
                prune.remove(mod, 'weight')
            except ValueError:
                pass  # not pruned
    return model


# ======================== Training / Eval ===================================

def train_one_epoch(model, train_loader, criterion, optimizer, device,
                    num_classes, epoch, log_freq):
    model.train()
    criterion.train()

    losses = AverageMeter()
    top1 = AverageMeter()
    use_hinge = isinstance(criterion, SqrHingeLoss)
    end = time.time()

    for i, (input_data, target) in enumerate(train_loader):
        input_data = input_data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        if use_hinge:
            target_unsq = target.unsqueeze(1)
            target_onehot = torch.full(
                (target.size(0), num_classes), -1.0, device=device)
            target_onehot.scatter_(1, target_unsq, 1.0)
            target_var = target_onehot
        else:
            target_var = target

        output = model(input_data)
        loss = criterion(output, target_var)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Weight clipping (important for BNN)
        if hasattr(model, 'clip_weights'):
            model.clip_weights(-1, 1)

        prec1, _ = accuracy(output.detach(), target, topk=(1, 5))
        losses.update(loss.item(), input_data.size(0))
        top1.update(prec1.item(), input_data.size(0))

        if i % log_freq == 0 or i == len(train_loader) - 1:
            print(
                f'    Epoch [{epoch}][{i}/{len(train_loader)}]  '
                f'Loss {losses.val:.4f} ({losses.avg:.4f})  '
                f'Top-1 {top1.val:.2f}% ({top1.avg:.2f}%)'
            )

    return losses.avg, top1.avg


@torch.no_grad()
def evaluate(model, test_loader, criterion, device, num_classes):
    model.eval()
    criterion.eval()

    losses = AverageMeter()
    top1 = AverageMeter()
    use_hinge = isinstance(criterion, SqrHingeLoss)

    for input_data, target in test_loader:
        input_data = input_data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        if use_hinge:
            target_unsq = target.unsqueeze(1)
            target_onehot = torch.full(
                (target.size(0), num_classes), -1.0, device=device)
            target_onehot.scatter_(1, target_unsq, 1.0)
            target_var = target_onehot
        else:
            target_var = target

        output = model(input_data)
        loss = criterion(output, target_var)

        prec1, _ = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), input_data.size(0))
        top1.update(prec1.item(), input_data.size(0))

    return losses.avg, top1.avg


# ========================= ONNX Export ======================================

def export_model_qonnx(model, train_loader, export_path):
    from brevitas.export import export_qonnx
    model_cpu = model.cpu()
    model_cpu.eval()
    dummy_input = train_loader.dataset[0][0].unsqueeze(0)
    export_qonnx(model_cpu, dummy_input, export_path)
    print(f"[Export] QONNX model saved to {export_path}")


# ========================= Args ============================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='MNIST SFC Pruning & Retraining')

    # Data
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=100)
    parser.add_argument('--num_workers', type=int, default=4)

    # Model / Quantization
    parser.add_argument('--weight_bit_width', type=int, default=1)
    parser.add_argument('--act_bit_width', type=int, default=1)
    parser.add_argument('--in_bit_width', type=int, default=1)
    parser.add_argument('--hidden_features', type=str, default='256,256,256')

    # Pruning
    parser.add_argument('--target_sparsity', type=float, default=0.9,
                        help='Target weight sparsity, 0.0~1.0 (default: 0.9 = 90%%)')
    parser.add_argument('--pruning_rounds', type=int, default=1,
                        help='Number of iterative pruning rounds (default: 1 = one-shot)')

    # Fine-tuning
    parser.add_argument('--finetune_epochs', type=int, default=50,
                        help='Fine-tune epochs per pruning round (default: 50)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Fine-tune learning rate (default: 0.001)')
    parser.add_argument('--optimizer', type=str, default='ADAM', choices=['ADAM', 'SGD'])
    parser.add_argument('--loss', type=str, default='SqrHinge',
                        choices=['SqrHinge', 'CrossEntropy'])
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.0)

    # Device
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)

    # Logging / Output
    parser.add_argument('--log_freq', type=int, default=100)
    parser.add_argument('--results_dir', type=str, default=None)
    parser.add_argument('--experiment_name', type=str, default=None)

    # Resume / Evaluate / Export
    parser.add_argument('--resume', type=str, required=True,
                        help='Path to pre-trained checkpoint (required)')
    parser.add_argument('--evaluate', action='store_true',
                        help='Evaluate only (no pruning or training)')
    parser.add_argument('--export_qonnx', action='store_true',
                        help='Export QONNX model')

    return parser.parse_args()


# ========================= Main =============================================

def main():
    args = parse_args()

    # ---- Paths ----
    if args.results_dir is None:
        args.results_dir = os.path.join(SCRIPT_DIR, 'results')

    sp_pct = int(args.target_sparsity * 100)
    if args.experiment_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.experiment_name = (
            f'pruned_sfc_{args.weight_bit_width}w{args.act_bit_width}a'
            f'_sp{sp_pct}_r{args.pruning_rounds}_{timestamp}'
        )

    experiment_dir = os.path.join(args.results_dir, args.experiment_name)
    checkpoint_dir = os.path.join(experiment_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    config_path = os.path.join(experiment_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f"[Config] Saved to {config_path}")

    # ---- Seed & Device ----
    set_seed(args.seed)

    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        torch.backends.cudnn.benchmark = True
        print(f"[Device] Using GPU: cuda:{args.gpu}")
    else:
        device = torch.device('cpu')
        print("[Device] Using CPU")

    # ---- Data ----
    print("[Data] Loading MNIST ...")
    train_loader = get_mnist_dataset(
        batch_size=args.batch_size, split='train',
        data_dir=args.data_dir, num_workers=args.num_workers)
    test_loader = get_mnist_dataset(
        batch_size=args.batch_size, split='test',
        data_dir=args.data_dir, num_workers=args.num_workers)

    # ---- Model ----
    hidden_features = [int(x) for x in args.hidden_features.split(',')]
    num_classes = 10

    model = build_sfc_model(
        weight_bit_width=args.weight_bit_width,
        act_bit_width=args.act_bit_width,
        in_bit_width=args.in_bit_width,
        hidden_features=hidden_features,
        num_classes=num_classes,
    )

    # ---- Load pre-trained checkpoint ----
    print(f"[Resume] Loading checkpoint: {args.resume}")
    ckpt = torch.load(args.resume, map_location='cpu')
    if 'state_dict' in ckpt:
        model.load_state_dict(ckpt['state_dict'])
    else:
        model.load_state_dict(ckpt)
    model = model.to(device)

    # ---- Loss ----
    if args.loss == 'SqrHinge':
        criterion = SqrHingeLoss()
    else:
        criterion = nn.CrossEntropyLoss()
    criterion = criterion.to(device)

    # ---- Evaluate only mode ----
    if args.evaluate:
        print("\n" + "=" * 60)
        print("  Evaluation Mode (Pruned Model)")
        print("=" * 60)

        test_loss, test_acc = evaluate(model, test_loader, criterion, device, num_classes)
        print(f"\n  Test Loss: {test_loss:.4f}  |  Test Accuracy: {test_acc:.2f}%")

        print("\n  Weight Sparsity:")
        print_layer_sparsity(model)

        if args.export_qonnx:
            onnx_path = os.path.join(
                experiment_dir,
                f'pruned_sfc_{args.weight_bit_width}w{args.act_bit_width}a_sp{sp_pct}.onnx')
            make_pruning_permanent(model)
            export_model_qonnx(model, train_loader, onnx_path)
        return

    # ---- Evaluate before pruning ----
    print("\n" + "=" * 60)
    print("  Before Pruning")
    print("=" * 60)
    pre_loss, pre_acc = evaluate(model, test_loader, criterion, device, num_classes)
    print(f"  Test Accuracy (dense): {pre_acc:.2f}%")
    print_layer_sparsity(model)

    # ==================================================================
    # Iterative Pruning + Fine-tuning
    # ==================================================================
    history = []
    best_val_acc = 0.0
    n_rounds = args.pruning_rounds

    for round_idx in range(1, n_rounds + 1):
        # Compute sparsity for this round (cubic schedule for gradual pruning)
        # s_r = target * (1 - (1 - r/R)^3)  — follows the gradual pruning paper
        if n_rounds == 1:
            current_sparsity = args.target_sparsity
        else:
            current_sparsity = args.target_sparsity * (
                1.0 - (1.0 - round_idx / n_rounds) ** 3
            )

        print(f"\n{'=' * 60}")
        print(f"  Pruning Round {round_idx}/{n_rounds}  "
              f"| Target Sparsity: {current_sparsity*100:.1f}%")
        print(f"{'=' * 60}")

        # Remove previous pruning re-parametrization (if any) before re-applying
        make_pruning_permanent(model)

        # Apply global unstructured L1 pruning
        apply_global_pruning(model, sparsity=current_sparsity)

        # Report sparsity after pruning
        _, _, actual_sp = get_model_sparsity(model)
        print(f"\n  [Prune] Actual sparsity after pruning: {actual_sp*100:.2f}%")

        # Evaluate right after pruning (before fine-tuning)
        post_prune_loss, post_prune_acc = evaluate(
            model, test_loader, criterion, device, num_classes)
        print(f"  [Prune] Test accuracy (before fine-tune): {post_prune_acc:.2f}%")
        print_layer_sparsity(model)

        # ---- Fine-tuning ----
        print(f"\n  Fine-tuning for {args.finetune_epochs} epochs (lr={args.lr}) ...")

        # Create fresh optimizer for each round
        if args.optimizer == 'ADAM':
            optimizer = optim.Adam(
                model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        else:
            optimizer = optim.SGD(
                model.parameters(), lr=args.lr,
                momentum=args.momentum, weight_decay=args.weight_decay)

        for epoch in range(1, args.finetune_epochs + 1):
            epoch_start = time.time()

            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device,
                num_classes, epoch, args.log_freq)

            test_loss, test_acc = evaluate(
                model, test_loader, criterion, device, num_classes)

            epoch_time = time.time() - epoch_start

            # Halve LR every 20 epochs during fine-tuning
            if epoch % 20 == 0:
                for pg in optimizer.param_groups:
                    pg['lr'] *= 0.5
                print(f"    [LR] Halved to {optimizer.param_groups[0]['lr']:.6f}")

            _, _, ep_sparsity = get_model_sparsity(model)

            record = {
                'round': round_idx,
                'epoch': epoch,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'test_loss': test_loss,
                'test_acc': test_acc,
                'sparsity': ep_sparsity,
                'lr': optimizer.param_groups[0]['lr'],
                'epoch_time': epoch_time,
            }
            history.append(record)

            is_best = test_acc > best_val_acc
            if is_best:
                best_val_acc = test_acc

            print(
                f'  >>> R{round_idx} Epoch {epoch}/{args.finetune_epochs}  '
                f'Train: {train_acc:.2f}%  Test: {test_acc:.2f}%  '
                f'Best: {best_val_acc:.2f}%  '
                f'Sparsity: {ep_sparsity*100:.1f}%  '
                f'Time: {epoch_time:.1f}s'
            )

            # Save checkpoints
            ckpt_data = {
                'round': round_idx,
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optim_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'sparsity': ep_sparsity,
            }

            latest_path = os.path.join(checkpoint_dir, 'checkpoint.tar')
            torch.save(ckpt_data, latest_path)

            if is_best:
                best_path = os.path.join(checkpoint_dir, 'best.tar')
                torch.save(ckpt_data, best_path)
                print(f'      ★ New best! Saved.')

    # ==================================================================
    # Final report
    # ==================================================================
    make_pruning_permanent(model)
    _, _, final_sparsity = get_model_sparsity(model)
    final_loss, final_acc = evaluate(model, test_loader, criterion, device, num_classes)

    print(f"\n{'=' * 60}")
    print(f"  Pruning Complete!")
    print(f"{'=' * 60}")
    print(f"  Dense accuracy (before pruning):  {pre_acc:.2f}%")
    print(f"  Final accuracy (after fine-tune):  {final_acc:.2f}%")
    print(f"  Best accuracy:                     {best_val_acc:.2f}%")
    print(f"  Accuracy drop:                     {pre_acc - best_val_acc:+.2f}%")
    print(f"  Final sparsity:                    {final_sparsity*100:.2f}%")
    print()
    print("  Per-layer sparsity:")
    print_layer_sparsity(model)

    # ---- Save history CSV ----
    csv_path = os.path.join(experiment_dir, 'pruning_history.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"\n[History] Saved to {csv_path}")

    # ---- Save summary ----
    summary = {
        'dense_acc': pre_acc,
        'best_pruned_acc': best_val_acc,
        'final_pruned_acc': final_acc,
        'acc_drop': pre_acc - best_val_acc,
        'target_sparsity': args.target_sparsity,
        'final_sparsity': final_sparsity,
        'pruning_rounds': args.pruning_rounds,
        'finetune_epochs_per_round': args.finetune_epochs,
        'model': f'SFC-{args.weight_bit_width}W{args.act_bit_width}A',
        'hidden_features': hidden_features,
        'loss': args.loss,
        'optimizer': args.optimizer,
        'lr': args.lr,
        'batch_size': args.batch_size,
        'seed': args.seed,
    }
    summary_path = os.path.join(experiment_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"[Summary] Saved to {summary_path}")

    # ---- Export QONNX ----
    if args.export_qonnx:
        best_ckpt = torch.load(
            os.path.join(checkpoint_dir, 'best.tar'), map_location='cpu')
        model.cpu()
        model.load_state_dict(best_ckpt['state_dict'])
        onnx_path = os.path.join(
            experiment_dir,
            f'pruned_sfc_{args.weight_bit_width}w{args.act_bit_width}a_sp{sp_pct}.onnx')
        export_model_qonnx(model, train_loader, onnx_path)

    print(f"\nDone! Results saved in: {experiment_dir}")


if __name__ == '__main__':
    main()
