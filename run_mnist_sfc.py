#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MNIST SFC (Small Fully-Connected) Quantized Training Script
============================================================

Train a quantized fully-connected network on MNIST, following the FINN paper [1]
and the Brevitas BNN-PYNQ examples [2].

Architecture (SFC-1W1A):
    Input(1×28×28) → QuantIdentity(1b)
    → QuantLinear(784→256, 1b) → BN → QuantIdentity(1b) → Dropout
    → QuantLinear(256→256, 1b) → BN → QuantIdentity(1b) → Dropout
    → QuantLinear(256→256, 1b) → BN → QuantIdentity(1b) → Dropout
    → QuantLinear(256→10,  1b) → TensorNorm
    → 10 classes

References:
    [1] Umuroglu et al., "FINN: A Framework for Fast, Scalable Binarized
        Neural Network Inference", FPGA 2017.
    [2] https://github.com/Xilinx/brevitas/tree/master/src/brevitas_examples/bnn_pynq

Usage:
    python run_mnist_sfc.py                       # train SFC-1W1A for 100 epochs
    python run_mnist_sfc.py --epochs 200          # more epochs
    python run_mnist_sfc.py --weight_bit_width 2 --act_bit_width 2  # 2-bit variant
    python run_mnist_sfc.py --evaluate --resume results/sfc_1w1a_best.pth
    python run_mnist_sfc.py --export_qonnx --resume results/sfc_1w1a_best.pth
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
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR

# ---------------------------------------------------------------------------
# Project root for resolving relative paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from datasets.mnist import get_mnist_dataset
from models.FC import FC
from models.losses import SqrHingeLoss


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
    """Computes the precision@k for the specified values of k."""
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
    """Reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ========================= Model Builder ====================================

def build_sfc_model(
    weight_bit_width: int = 1,
    act_bit_width: int = 1,
    in_bit_width: int = 1,
    hidden_features: list = None,
    num_classes: int = 10,
    in_channels: int = 1,
):
    """
    Build the SFC (Small Fully-Connected) quantized model for MNIST.

    The 'S' in SFC stands for Small: three hidden layers of 256 units each,
    as defined in the FINN paper.  TFC uses 64, LFC uses 1024.
    """
    if hidden_features is None:
        hidden_features = [256, 256, 256]  # SFC default from FINN paper

    model = FC(
        num_classes=num_classes,
        weight_bit_width=weight_bit_width,
        act_bit_width=act_bit_width,
        in_bit_width=in_bit_width,
        in_channels=in_channels,
        out_features=hidden_features,
        in_features=(28, 28),
    )
    return model


# ======================== Training / Eval ===================================

def train_one_epoch(model, train_loader, criterion, optimizer, device, num_classes, epoch, args):
    """Train for one epoch and return (avg_loss, avg_top1)."""
    model.train()
    criterion.train()

    losses = AverageMeter()
    top1 = AverageMeter()
    batch_time = AverageMeter()

    use_hinge = isinstance(criterion, SqrHingeLoss)
    end = time.time()

    for i, (input_data, target) in enumerate(train_loader):
        input_data = input_data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # Prepare target for Squared Hinge Loss (one-hot with ±1)
        if use_hinge:
            target_unsq = target.unsqueeze(1)
            target_onehot = torch.full(
                (target.size(0), num_classes), -1.0, device=device)
            target_onehot.scatter_(1, target_unsq, 1.0)
            target_var = target_onehot
        else:
            target_var = target

        # Forward
        output = model(input_data)
        loss = criterion(output, target_var)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Weight clipping to [-1, 1] (important for BNN convergence)
        if hasattr(model, 'clip_weights'):
            model.clip_weights(-1, 1)

        # Metrics
        batch_time.update(time.time() - end)
        end = time.time()

        prec1, _ = accuracy(output.detach(), target, topk=(1, 5))
        losses.update(loss.item(), input_data.size(0))
        top1.update(prec1.item(), input_data.size(0))

        if i % args.log_freq == 0 or i == len(train_loader) - 1:
            print(
                f'  Train Epoch [{epoch}][{i}/{len(train_loader)}]  '
                f'Loss {losses.val:.4f} ({losses.avg:.4f})  '
                f'Top-1 {top1.val:.2f}% ({top1.avg:.2f}%)  '
                f'Time {batch_time.val:.3f}s'
            )

    return losses.avg, top1.avg


@torch.no_grad()
def evaluate(model, test_loader, criterion, device, num_classes):
    """Evaluate model and return (avg_loss, avg_top1)."""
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
    """Export model to QONNX format (used by FINN compiler)."""
    from brevitas.export import export_qonnx
    model_cpu = model.cpu()
    model_cpu.eval()
    dummy_input = train_loader.dataset[0][0].unsqueeze(0)
    export_qonnx(model_cpu, dummy_input, export_path)
    print(f"[Export] QONNX model saved to {export_path}")


# ========================= Main =============================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='MNIST SFC Quantized Training (FINN-style BNN with Brevitas)')

    # Data
    parser.add_argument('--data_dir', type=str, default=None,
                        help='MNIST data directory (default: <project>/data/)')
    parser.add_argument('--batch_size', type=int, default=100,
                        help='Training batch size (default: 100)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Data loading workers (default: 4)')

    # Model / Quantization
    parser.add_argument('--weight_bit_width', type=int, default=1,
                        help='Weight bit-width (default: 1)')
    parser.add_argument('--act_bit_width', type=int, default=1,
                        help='Activation bit-width (default: 1)')
    parser.add_argument('--in_bit_width', type=int, default=1,
                        help='Input quantization bit-width (default: 1)')
    parser.add_argument('--hidden_features', type=str, default='256,256,256',
                        help='Hidden layer sizes, comma-separated (default: 256,256,256)')

    # Training
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs (default: 100)')
    parser.add_argument('--lr', type=float, default=0.02,
                        help='Learning rate (default: 0.02)')
    parser.add_argument('--optimizer', type=str, default='ADAM', choices=['ADAM', 'SGD'],
                        help='Optimizer (default: ADAM)')
    parser.add_argument('--loss', type=str, default='SqrHinge',
                        choices=['SqrHinge', 'CrossEntropy'],
                        help='Loss function (default: SqrHinge)')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='Weight decay (default: 0.0)')
    parser.add_argument('--scheduler', type=str, default='FIXED',
                        choices=['FIXED', 'STEP'],
                        help='LR scheduler (default: FIXED, halves every 40 epochs)')
    parser.add_argument('--milestones', type=str, default='100,150,200,250',
                        help='MultiStepLR milestones for STEP scheduler')

    # Device
    parser.add_argument('--gpu', type=int, default=None,
                        help='GPU id to use (default: None = CPU)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')

    # Logging / Output
    parser.add_argument('--log_freq', type=int, default=50,
                        help='Print every N batches (default: 50)')
    parser.add_argument('--results_dir', type=str, default=None,
                        help='Results directory (default: <project>/results/)')
    parser.add_argument('--experiment_name', type=str, default=None,
                        help='Experiment sub-folder name (auto-generated if not set)')

    # Resume / Evaluate / Export
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--evaluate', action='store_true',
                        help='Evaluate only (no training)')
    parser.add_argument('--export_qonnx', action='store_true',
                        help='Export QONNX model after training / evaluation')

    return parser.parse_args()


def main():
    args = parse_args()

    # ---- Paths ----
    if args.results_dir is None:
        args.results_dir = os.path.join(SCRIPT_DIR, 'results')

    if args.experiment_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.experiment_name = (
            f'sfc_{args.weight_bit_width}w{args.act_bit_width}a_{timestamp}'
        )

    experiment_dir = os.path.join(args.results_dir, args.experiment_name)
    checkpoint_dir = os.path.join(experiment_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    # ---- Save config ----
    config_path = os.path.join(experiment_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f"[Config] Saved to {config_path}")

    # ---- Seed ----
    set_seed(args.seed)

    # ---- Device ----
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        torch.backends.cudnn.benchmark = True
        print(f"[Device] Using GPU: cuda:{args.gpu}")
    else:
        device = torch.device('cpu')
        print("[Device] Using CPU")

    # ---- Data ----
    print("[Data] Loading MNIST dataset ...")
    train_loader = get_mnist_dataset(
        batch_size=args.batch_size, split='train',
        data_dir=args.data_dir, num_workers=args.num_workers)
    test_loader = get_mnist_dataset(
        batch_size=args.batch_size, split='test',
        data_dir=args.data_dir, num_workers=args.num_workers)
    print(f"[Data] Train: {len(train_loader.dataset)} samples, "
          f"Test: {len(test_loader.dataset)} samples")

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
    print(f"\n[Model] SFC-{args.weight_bit_width}W{args.act_bit_width}A")
    print(f"  Hidden layers: {hidden_features}")
    print(f"  Weight bit-width: {args.weight_bit_width}")
    print(f"  Activation bit-width: {args.act_bit_width}")
    print(f"  Input bit-width: {args.in_bit_width}")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # ---- Resume ----
    if args.resume:
        print(f"[Resume] Loading checkpoint from {args.resume}")
        checkpoint = torch.load(args.resume, map_location='cpu')
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("[Resume] Checkpoint loaded successfully.")

    model = model.to(device)

    # ---- Loss ----
    if args.loss == 'SqrHinge':
        criterion = SqrHingeLoss()
    else:
        criterion = nn.CrossEntropyLoss()
    criterion = criterion.to(device)
    print(f"[Loss] {args.loss}")

    # ---- Optimizer ----
    if args.optimizer == 'ADAM':
        optimizer = optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.SGD(
            model.parameters(), lr=args.lr,
            momentum=args.momentum, weight_decay=args.weight_decay)
    print(f"[Optimizer] {args.optimizer}, lr={args.lr}")

    # ---- Scheduler ----
    scheduler = None
    if args.scheduler == 'STEP':
        milestones = [int(x) for x in args.milestones.split(',')]
        scheduler = MultiStepLR(optimizer=optimizer, milestones=milestones, gamma=0.1)
        print(f"[Scheduler] MultiStepLR, milestones={milestones}")
    else:
        print("[Scheduler] FIXED (halve LR every 40 epochs)")

    # ---- Evaluate only ----
    if args.evaluate:
        print("\n" + "=" * 60)
        print("  Evaluation Mode")
        print("=" * 60)
        val_loss, val_acc = evaluate(model, test_loader, criterion, device, num_classes)
        print(f"\n  Test Loss: {val_loss:.4f}  |  Test Accuracy: {val_acc:.2f}%\n")

        if args.export_qonnx:
            onnx_path = os.path.join(experiment_dir, f'sfc_{args.weight_bit_width}w{args.act_bit_width}a.onnx')
            export_model_qonnx(model, train_loader, onnx_path)
        return

    # ---- Training Loop ----
    print("\n" + "=" * 60)
    print("  Starting Training")
    print("=" * 60 + "\n")

    best_val_acc = 0.0
    history = []

    # Resume optimizer / epoch if checkpoint has them
    start_epoch = 1
    if args.resume and isinstance(checkpoint, dict):
        if 'optim_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optim_dict'])
        if 'epoch' in checkpoint:
            start_epoch = checkpoint['epoch'] + 1
        if 'best_val_acc' in checkpoint:
            best_val_acc = checkpoint['best_val_acc']

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, num_classes, epoch, args)

        # Evaluate
        val_loss, val_acc = evaluate(model, test_loader, criterion, device, num_classes)

        epoch_time = time.time() - epoch_start

        # LR scheduling
        if scheduler is not None:
            scheduler.step()
        else:
            # FIXED scheduler: halve LR every 40 epochs
            if epoch % 40 == 0:
                for param_group in optimizer.param_groups:
                    param_group['lr'] *= 0.5
                print(f"  [LR] Halved to {optimizer.param_groups[0]['lr']:.6f}")

        current_lr = optimizer.param_groups[0]['lr']

        # Record
        record = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'lr': current_lr,
            'epoch_time': epoch_time,
        }
        history.append(record)

        # Summary
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc

        print(
            f'\n>>> Epoch {epoch}/{args.epochs}  '
            f'Train: {train_acc:.2f}%  Val: {val_acc:.2f}%  '
            f'Best: {best_val_acc:.2f}%  '
            f'LR: {current_lr:.6f}  Time: {epoch_time:.1f}s'
        )
        if is_best:
            print(f'    ★ New best! Saving best checkpoint ...')

        # Save checkpoints
        ckpt = {
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optim_dict': optimizer.state_dict(),
            'best_val_acc': best_val_acc,
            'train_acc': train_acc,
            'val_acc': val_acc,
        }

        # Always save latest
        latest_path = os.path.join(checkpoint_dir, 'checkpoint.tar')
        torch.save(ckpt, latest_path)

        # Save best
        if is_best:
            best_path = os.path.join(checkpoint_dir, 'best.tar')
            torch.save(ckpt, best_path)

        print()

    # ---- Training Complete ----
    print("=" * 60)
    print(f"  Training Complete!  Best Validation Accuracy: {best_val_acc:.2f}%")
    print("=" * 60)

    # Save training history as CSV
    csv_path = os.path.join(experiment_dir, 'training_history.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"[History] Saved to {csv_path}")

    # Save final summary
    summary = {
        'best_val_acc': best_val_acc,
        'total_epochs': args.epochs,
        'model': f'SFC-{args.weight_bit_width}W{args.act_bit_width}A',
        'hidden_features': hidden_features,
        'weight_bit_width': args.weight_bit_width,
        'act_bit_width': args.act_bit_width,
        'in_bit_width': args.in_bit_width,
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

    # Export QONNX if requested
    if args.export_qonnx:
        # Reload best model
        best_ckpt = torch.load(os.path.join(checkpoint_dir, 'best.tar'), map_location='cpu')
        model.cpu()
        model.load_state_dict(best_ckpt['state_dict'])
        onnx_path = os.path.join(
            experiment_dir,
            f'sfc_{args.weight_bit_width}w{args.act_bit_width}a.onnx')
        export_model_qonnx(model, train_loader, onnx_path)

    print("\nDone! Results saved in:", experiment_dir)


if __name__ == '__main__':
    main()
