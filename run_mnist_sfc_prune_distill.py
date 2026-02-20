#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MNIST SFC Gradual Pruning with Knowledge Distillation
======================================================

Extends the optimized pruning pipeline (cosine LR + weight rewinding) with
**knowledge distillation**.  A pre-trained dense teacher model provides soft
targets that guide the pruned student during training.

Techniques combined:
  1. **Cosine Annealing LR** with linear warm-up
  2. **Weight Rewinding** (Lottery Ticket) or LR rewinding
  3. **Knowledge Distillation** — KL-divergence between temperature-scaled
     softmax outputs of teacher (dense) and student (pruned) models.

Distillation loss:
    L_total = (1 - α) * L_hard  +  α * T² * KL( softmax(z_s/T) ‖ softmax(z_t/T) )

  where:
    z_s, z_t  = student / teacher logits
    T         = temperature (higher → softer distribution, default 4.0)
    α         = distill_alpha  (balance between hard and soft loss, default 0.5)
    L_hard    = SqrHingeLoss or CrossEntropyLoss (original task loss)

Usage:
    # Full pipeline: teacher-guided pruning to 90%
    python run_mnist_sfc_prune_distill.py --gpu 0 \\
        --teacher_checkpoint results/sfc_1w1a_.../checkpoints/best.tar \\
        --target_sparsity 0.9 --epochs 200 \\
        --prune_start 10 --prune_end 120 --prune_freq 5 \\
        --rewind_epoch 5 --rewind_mode weight \\
        --distill_alpha 0.5 --distill_temperature 4.0

    # Without rewinding, distillation only
    python run_mnist_sfc_prune_distill.py --gpu 0 \\
        --teacher_checkpoint results/sfc_1w1a_.../checkpoints/best.tar \\
        --target_sparsity 0.9 --epochs 200 \\
        --prune_start 10 --prune_end 120 --prune_freq 5 \\
        --rewind_mode none \\
        --distill_alpha 0.7 --distill_temperature 6.0

    # With dynamic alpha (anneals from distill_alpha → 0 during finetune)
    python run_mnist_sfc_prune_distill.py --gpu 0 \\
        --teacher_checkpoint results/sfc_1w1a_.../checkpoints/best.tar \\
        --target_sparsity 0.9 --epochs 200 \\
        --prune_start 10 --prune_end 120 --prune_freq 5 \\
        --rewind_mode weight --rewind_epoch 5 \\
        --distill_alpha 0.5 --distill_temperature 4.0 --distill_anneal

    # From pre-trained student
    python run_mnist_sfc_prune_distill.py --gpu 0 \\
        --teacher_checkpoint results/sfc_1w1a_.../checkpoints/best.tar \\
        --resume results/optimized_.../checkpoints/best.tar \\
        --target_sparsity 0.9 --epochs 150 \\
        --prune_start 0 --prune_end 80 --prune_freq 5 \\
        --rewind_epoch 0 --rewind_mode weight

    # Evaluate / Export
    python run_mnist_sfc_prune_distill.py --gpu 0 --evaluate \\
        --resume results/distill_.../checkpoints/best.tar
    python run_mnist_sfc_prune_distill.py --gpu 0 --evaluate --export_qonnx \\
        --resume results/distill_.../checkpoints/best.tar
"""

import argparse
import copy
import csv
import json
import math
import os
import random
import sys
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import torch.optim as optim

# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from datasets.mnist import get_mnist_dataset
from models.FC import FC
from models.losses import SqrHingeLoss
from brevitas.nn import QuantLinear


# ============================= Utilities ====================================

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = 0.0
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


# ====================== Cosine Annealing LR =================================

def cosine_lr(base_lr, epoch, total_epochs, warmup_epochs=0, min_lr=0.0):
    """Cosine annealing with optional linear warmup."""
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer, lr):
    for pg in optimizer.param_groups:
        pg['lr'] = lr


# ========================= Pruning Helpers ==================================

def get_prunable_layers(model):
    return [(mod, 'weight') for _, mod in model.named_modules()
            if isinstance(mod, QuantLinear)]


def compute_sparsity_schedule(epoch, target_sparsity, prune_start, prune_end):
    """Cubic schedule (Zhu & Gupta 2017)."""
    if epoch < prune_start:
        return 0.0
    if epoch >= prune_end:
        return target_sparsity
    progress = (epoch - prune_start) / (prune_end - prune_start)
    return target_sparsity * (1.0 - (1.0 - progress) ** 3)


def remove_pruning_reparametrization(model):
    for _, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            try:
                prune.remove(mod, 'weight')
            except ValueError:
                pass


def apply_global_pruning(model, sparsity):
    remove_pruning_reparametrization(model)
    if sparsity <= 0.0:
        return
    layers = get_prunable_layers(model)
    prune.global_unstructured(
        layers,
        pruning_method=prune.L1Unstructured,
        amount=sparsity,
    )


def get_model_sparsity(model):
    total_zeros = total_params = 0
    for _, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            w = mod.weight.data
            total_params += w.numel()
            total_zeros += (w == 0).sum().item()
    sp = total_zeros / total_params if total_params > 0 else 0.0
    return total_zeros, total_params, sp


def print_layer_sparsity(model):
    print(f"  {'Layer':<35} {'Shape':<18} {'Total':>8} {'Zeros':>8} {'Sparsity':>10}")
    print("  " + "-" * 83)
    for name, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            w = mod.weight.data
            n = w.numel()
            z = (w == 0).sum().item()
            print(f"  {name:<35} {str(list(w.shape)):<18} {n:>8} {z:>8} {z/n*100:>9.2f}%")
    tz, tp, tsp = get_model_sparsity(model)
    print("  " + "-" * 83)
    print(f"  {'Overall':<35} {'':<18} {tp:>8} {tz:>8} {tsp*100:>9.2f}%")


# ==================== Weight Rewinding Helpers ===============================

def save_weight_snapshot(model):
    """Deep-copy model weights for later rewinding."""
    snapshot = {}
    for name, param in model.named_parameters():
        snapshot[name] = param.data.detach().clone().cpu()
    return snapshot


def rewind_weights(model, snapshot, device):
    """Rewind unpruned weights to snapshot, respecting current masks."""
    snapshot_keys = set(snapshot.keys())
    for name, param in model.named_parameters():
        lookup_name = name.replace('_orig', '')
        if lookup_name in snapshot_keys:
            param.data.copy_(snapshot[lookup_name].to(device))


# ===================== Knowledge Distillation ===============================

def distillation_loss(student_logits, teacher_logits, temperature):
    """
    KL-divergence between temperature-scaled soft targets.

    Returns T² * KL( softmax(z_s/T) ‖ softmax(z_t/T) )

    The T² factor compensates for the 1/T² gradient scaling from the
    temperature-scaled softmax (Hinton et al., 2015).
    """
    log_p_s = F.log_softmax(student_logits / temperature, dim=1)
    p_t = F.softmax(teacher_logits / temperature, dim=1)
    kl = F.kl_div(log_p_s, p_t, reduction='batchmean')
    return (temperature ** 2) * kl


def get_distill_alpha(base_alpha, epoch, prune_end, total_epochs, anneal=False):
    """
    Optionally anneal distillation weight during fine-tune phase.

    During warmup + pruning (epoch <= prune_end): use full base_alpha
    During finetune (epoch > prune_end): linearly anneal α → 0
      so the student gradually relies more on its own hard loss.
    """
    if not anneal or epoch <= prune_end:
        return base_alpha

    finetune_progress = (epoch - prune_end) / max(1, total_epochs - prune_end)
    return base_alpha * (1.0 - finetune_progress)


# ======================== Training / Eval ===================================

def train_one_epoch_distill(model, teacher, train_loader, criterion, optimizer,
                            device, num_classes, epoch, log_freq,
                            distill_alpha, temperature):
    """
    Training step with knowledge distillation.

    L_total = (1 - α) * L_hard + α * L_distill
    """
    model.train()
    criterion.train()
    teacher.eval()  # teacher always in eval mode

    losses = AverageMeter()
    hard_losses = AverageMeter()
    distill_losses = AverageMeter()
    top1 = AverageMeter()
    use_hinge = isinstance(criterion, SqrHingeLoss)

    for i, (input_data, target) in enumerate(train_loader):
        input_data = input_data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # --- Student forward ---
        student_logits = model(input_data)

        # --- Hard loss ---
        if use_hinge:
            target_unsq = target.unsqueeze(1)
            target_onehot = torch.full(
                (target.size(0), num_classes), -1.0, device=device)
            target_onehot.scatter_(1, target_unsq, 1.0)
            target_var = target_onehot
        else:
            target_var = target

        loss_hard = criterion(student_logits, target_var)

        # --- Teacher forward (no grad) ---
        with torch.no_grad():
            teacher_logits = teacher(input_data)

        # --- Distillation loss ---
        loss_distill = distillation_loss(student_logits, teacher_logits, temperature)

        # --- Combined loss ---
        loss = (1.0 - distill_alpha) * loss_hard + distill_alpha * loss_distill

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if hasattr(model, 'clip_weights'):
            model.clip_weights(-1, 1)

        prec1, _ = accuracy(student_logits.detach(), target, topk=(1, 5))
        losses.update(loss.item(), input_data.size(0))
        hard_losses.update(loss_hard.item(), input_data.size(0))
        distill_losses.update(loss_distill.item(), input_data.size(0))
        top1.update(prec1.item(), input_data.size(0))

        if i % log_freq == 0 or i == len(train_loader) - 1:
            print(
                f'    [{epoch}][{i}/{len(train_loader)}]  '
                f'Loss {losses.val:.4f} ({losses.avg:.4f})  '
                f'Hard {hard_losses.val:.4f}  Dist {distill_losses.val:.4f}  '
                f'Top-1 {top1.val:.2f}% ({top1.avg:.2f}%)'
            )

    return losses.avg, hard_losses.avg, distill_losses.avg, top1.avg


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
        description='MNIST SFC Gradual Pruning with Knowledge Distillation')

    # Data
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=100)
    parser.add_argument('--num_workers', type=int, default=4)

    # Model / Quantization
    parser.add_argument('--weight_bit_width', type=int, default=1)
    parser.add_argument('--act_bit_width', type=int, default=1)
    parser.add_argument('--in_bit_width', type=int, default=1)
    parser.add_argument('--hidden_features', type=str, default='256,256,256')

    # Training
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.02)
    parser.add_argument('--min_lr', type=float, default=1e-5)
    parser.add_argument('--lr_warmup', type=int, default=5)
    parser.add_argument('--optimizer', type=str, default='ADAM', choices=['ADAM', 'SGD'])
    parser.add_argument('--loss', type=str, default='SqrHinge',
                        choices=['SqrHinge', 'CrossEntropy'])
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.0)

    # Pruning schedule
    parser.add_argument('--target_sparsity', type=float, default=0.9)
    parser.add_argument('--prune_start', type=int, default=10)
    parser.add_argument('--prune_end', type=int, default=120)
    parser.add_argument('--prune_freq', type=int, default=5)

    # Rewinding
    parser.add_argument('--rewind_mode', type=str, default='weight',
                        choices=['none', 'weight', 'lr'])
    parser.add_argument('--rewind_epoch', type=int, default=5)

    # Knowledge Distillation
    parser.add_argument('--teacher_checkpoint', type=str, required=False, default=None,
                        help='Path to pre-trained dense teacher checkpoint (required)')
    parser.add_argument('--distill_alpha', type=float, default=0.5,
                        help='Weight for distillation loss: '
                             'L = (1-α)*L_hard + α*L_distill (default: 0.5)')
    parser.add_argument('--distill_temperature', type=float, default=4.0,
                        help='Temperature for softmax in KD (default: 4.0)')
    parser.add_argument('--distill_anneal', action='store_true',
                        help='Linearly anneal α → 0 during finetune phase')

    # Device
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)

    # Logging / Output
    parser.add_argument('--log_freq', type=int, default=100)
    parser.add_argument('--results_dir', type=str, default=None)
    parser.add_argument('--experiment_name', type=str, default=None)

    # Resume / Evaluate / Export
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--export_qonnx', action='store_true')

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
            f'distill_sfc_{args.weight_bit_width}w{args.act_bit_width}a'
            f'_sp{sp_pct}_{args.rewind_mode}_{timestamp}'
        )

    experiment_dir = os.path.join(args.results_dir, args.experiment_name)
    checkpoint_dir = os.path.join(experiment_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    with open(os.path.join(experiment_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # ---- Seed & Device ----
    set_seed(args.seed)
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        torch.backends.cudnn.benchmark = True
        print(f"[Device] GPU cuda:{args.gpu}")
    else:
        device = torch.device('cpu')
        print("[Device] CPU")

    # ---- Data ----
    print("[Data] Loading MNIST ...")
    train_loader = get_mnist_dataset(
        batch_size=args.batch_size, split='train',
        data_dir=args.data_dir, num_workers=args.num_workers)
    test_loader = get_mnist_dataset(
        batch_size=args.batch_size, split='test',
        data_dir=args.data_dir, num_workers=args.num_workers)

    # ---- Student model ----
    hidden_features = [int(x) for x in args.hidden_features.split(',')]
    num_classes = 10
    model = build_sfc_model(
        weight_bit_width=args.weight_bit_width,
        act_bit_width=args.act_bit_width,
        in_bit_width=args.in_bit_width,
        hidden_features=hidden_features,
        num_classes=num_classes,
    )

    if args.resume:
        print(f"[Resume] Student: {args.resume}")
        ckpt = torch.load(args.resume, map_location='cpu')
        if 'state_dict' in ckpt:
            model.load_state_dict(ckpt['state_dict'])
        else:
            model.load_state_dict(ckpt)

    model = model.to(device)

    # ---- Teacher model ----
    teacher = None
    if args.teacher_checkpoint and not args.evaluate:
        print(f"[Teacher] Loading: {args.teacher_checkpoint}")
        teacher = build_sfc_model(
            weight_bit_width=args.weight_bit_width,
            act_bit_width=args.act_bit_width,
            in_bit_width=args.in_bit_width,
            hidden_features=hidden_features,
            num_classes=num_classes,
        )
        teacher_ckpt = torch.load(args.teacher_checkpoint, map_location='cpu')
        if 'state_dict' in teacher_ckpt:
            teacher.load_state_dict(teacher_ckpt['state_dict'])
        else:
            teacher.load_state_dict(teacher_ckpt)
        teacher = teacher.to(device)
        teacher.eval()
        # Freeze teacher — no gradients needed
        for p in teacher.parameters():
            p.requires_grad = False

        # Verify teacher accuracy
        teacher_loss, teacher_acc = evaluate(
            teacher, test_loader,
            SqrHingeLoss().to(device) if args.loss == 'SqrHinge' else nn.CrossEntropyLoss().to(device),
            device, num_classes)
        print(f"[Teacher] Test accuracy: {teacher_acc:.2f}%")

    # ---- Loss ----
    if args.loss == 'SqrHinge':
        criterion = SqrHingeLoss()
    else:
        criterion = nn.CrossEntropyLoss()
    criterion = criterion.to(device)

    # ---- Evaluate only ----
    if args.evaluate:
        print("\n" + "=" * 60)
        print("  Evaluation Mode")
        print("=" * 60)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device, num_classes)
        print(f"\n  Test Loss: {test_loss:.4f}  |  Test Accuracy: {test_acc:.2f}%\n")
        print("  Weight Sparsity:")
        print_layer_sparsity(model)
        if args.export_qonnx:
            remove_pruning_reparametrization(model)
            onnx_path = os.path.join(experiment_dir,
                f'distill_sfc_{args.weight_bit_width}w{args.act_bit_width}a_sp{sp_pct}.onnx')
            export_model_qonnx(model, train_loader, onnx_path)
        return

    # ---- Validate teacher is provided for training ----
    if teacher is None:
        print("[WARNING] No --teacher_checkpoint provided!")
        print("          Training will proceed WITHOUT distillation (hard loss only).")
        print("          Pass --teacher_checkpoint to enable knowledge distillation.\n")

    # ---- Optimizer ----
    if args.optimizer == 'ADAM':
        optimizer = optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.SGD(
            model.parameters(), lr=args.lr,
            momentum=args.momentum, weight_decay=args.weight_decay)

    # ---- Print plan ----
    print(f"\n[Model] SFC-{args.weight_bit_width}W{args.act_bit_width}A  "
          f"({sum(p.numel() for p in model.parameters()):,} params)")

    print(f"\n[Optimization]")
    print(f"  LR schedule:      cosine annealing ({args.lr} → {args.min_lr})")
    print(f"  LR warmup:        {args.lr_warmup} epochs")
    print(f"  Rewind mode:      {args.rewind_mode}")
    if args.rewind_mode == 'weight':
        print(f"  Rewind epoch:     {args.rewind_epoch} (save weight snapshot)")
    elif args.rewind_mode == 'lr':
        print(f"  LR rewind:        restart cosine after each prune step")

    print(f"\n[Knowledge Distillation]")
    if teacher is not None:
        print(f"  Teacher:          {args.teacher_checkpoint}")
        print(f"  Alpha (α):        {args.distill_alpha}")
        print(f"  Temperature (T):  {args.distill_temperature}")
        print(f"  Anneal α:         {'yes (→ 0 in finetune)' if args.distill_anneal else 'no (constant)'}")
        print(f"  Loss formula:     L = (1-α)*L_hard + α*T²*KL(student‖teacher)")
    else:
        print(f"  DISABLED (no teacher checkpoint)")

    print(f"\n[Pruning Schedule]")
    print(f"  Target sparsity:  {args.target_sparsity*100:.0f}%")
    print(f"  Pruning window:   epoch {args.prune_start} → {args.prune_end}")
    print(f"  Mask update freq: every {args.prune_freq} epochs")
    print(f"  Total epochs:     {args.epochs}")

    # Preview schedule
    print(f"\n  {'Epoch':>6}  {'Sparsity':>9}  {'LR':>12}  {'Alpha':>7}  Phase")
    print(f"  {'─'*6}  {'─'*9}  {'─'*12}  {'─'*7}  {'─'*20}")
    for e in range(0, args.epochs + 1, max(1, args.epochs // 20)):
        sp = compute_sparsity_schedule(e, args.target_sparsity, args.prune_start, args.prune_end)
        lr = cosine_lr(args.lr, e, args.epochs, args.lr_warmup, args.min_lr)
        alpha = get_distill_alpha(
            args.distill_alpha, e, args.prune_end, args.epochs, args.distill_anneal
        ) if teacher is not None else 0.0
        if e < args.prune_start:
            phase = "WARMUP"
        elif e <= args.prune_end:
            phase = "PRUNE"
        else:
            phase = "FINETUNE"
        rw = " ← rewind" if (args.rewind_mode == 'weight' and e == args.rewind_epoch) else ""
        print(f"  {e:>6}  {sp*100:>8.1f}%  {lr:>12.6f}  {alpha:>6.3f}  {phase}{rw}")

    # ==================================================================
    # Training loop
    # ==================================================================
    print(f"\n{'=' * 60}")
    print(f"  Starting Distillation-Guided Gradual Pruning")
    print(f"{'=' * 60}\n")

    history = []
    best_val_acc = 0.0
    weight_snapshot = None
    lr_rewind_base_epoch = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        # ---- 1) Cosine LR (or LR rewind) ----
        if args.rewind_mode == 'lr' and lr_rewind_base_epoch > 0:
            remaining = args.epochs - lr_rewind_base_epoch
            local_epoch = epoch - lr_rewind_base_epoch
            lr = cosine_lr(args.lr, local_epoch, remaining, warmup_epochs=0, min_lr=args.min_lr)
        else:
            lr = cosine_lr(args.lr, epoch, args.epochs, args.lr_warmup, args.min_lr)
        set_lr(optimizer, lr)

        # ---- 2) Save weight snapshot at rewind_epoch ----
        if args.rewind_mode == 'weight' and epoch == args.rewind_epoch:
            weight_snapshot = save_weight_snapshot(model)
            print(f"  📸 Epoch {epoch}: weight snapshot saved for rewinding")

        # ---- 3) Update pruning mask ----
        pruned_this_epoch = False
        if (args.prune_start <= epoch <= args.prune_end
                and epoch % args.prune_freq == 0):

            target_sp = compute_sparsity_schedule(
                epoch, args.target_sparsity, args.prune_start, args.prune_end)
            apply_global_pruning(model, sparsity=target_sp)
            _, _, actual_sp = get_model_sparsity(model)
            pruned_this_epoch = True

            print(f"  ✂ Epoch {epoch}: prune → target {target_sp*100:.1f}%, "
                  f"actual {actual_sp*100:.2f}%")

            # ---- 4a) Weight rewinding ----
            if args.rewind_mode == 'weight' and weight_snapshot is not None:
                rewind_weights(model, weight_snapshot, device)
                print(f"  ↩ Weights rewound to epoch {args.rewind_epoch} snapshot")

            # ---- 4b) LR rewinding ----
            if args.rewind_mode == 'lr':
                lr_rewind_base_epoch = epoch
                lr = cosine_lr(args.lr, 0, args.epochs - epoch, warmup_epochs=0, min_lr=args.min_lr)
                set_lr(optimizer, lr)
                for pg in optimizer.param_groups:
                    for p in pg['params']:
                        state = optimizer.state.get(p, {})
                        if 'exp_avg' in state:
                            state['exp_avg'].zero_()
                        if 'exp_avg_sq' in state:
                            state['exp_avg_sq'].zero_()
                print(f"  ↩ LR rewound: cosine restarted from {lr:.6f}")

        # ---- 5) Compute distillation alpha (potentially annealed) ----
        current_alpha = 0.0
        if teacher is not None:
            current_alpha = get_distill_alpha(
                args.distill_alpha, epoch, args.prune_end, args.epochs, args.distill_anneal)

        # ---- Train (with or without distillation) ----
        if teacher is not None and current_alpha > 0:
            train_loss, hard_loss, distill_loss_val, train_acc = train_one_epoch_distill(
                model, teacher, train_loader, criterion, optimizer, device,
                num_classes, epoch, args.log_freq,
                distill_alpha=current_alpha,
                temperature=args.distill_temperature)
        else:
            # Fall back to standard training (no teacher)
            train_loss, train_acc = train_one_epoch_no_distill(
                model, train_loader, criterion, optimizer, device,
                num_classes, epoch, args.log_freq)
            hard_loss = train_loss
            distill_loss_val = 0.0

        # ---- Evaluate ----
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device, num_classes)

        epoch_time = time.time() - epoch_start
        _, _, ep_sparsity = get_model_sparsity(model)
        current_lr = optimizer.param_groups[0]['lr']

        record = {
            'epoch': epoch,
            'train_loss': train_loss,
            'hard_loss': hard_loss,
            'distill_loss': distill_loss_val,
            'distill_alpha': current_alpha,
            'train_acc': train_acc,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'sparsity': ep_sparsity,
            'lr': current_lr,
            'epoch_time': epoch_time,
        }
        history.append(record)

        is_best = test_acc > best_val_acc
        if is_best:
            best_val_acc = test_acc

        # Phase label
        if epoch < args.prune_start:
            phase = "WARMUP"
        elif epoch <= args.prune_end:
            phase = "PRUNE"
        else:
            phase = "FINETUNE"

        alpha_str = f"α={current_alpha:.3f}  " if teacher is not None else ""
        print(
            f'\n>>> [{phase}] Epoch {epoch}/{args.epochs}  '
            f'Train: {train_acc:.2f}%  Test: {test_acc:.2f}%  '
            f'Best: {best_val_acc:.2f}%  '
            f'Sp: {ep_sparsity*100:.1f}%  '
            f'{alpha_str}'
            f'LR: {current_lr:.6f}  Time: {epoch_time:.1f}s'
        )

        # ---- Checkpoints ----
        ckpt_data = {
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optim_dict': optimizer.state_dict(),
            'best_val_acc': best_val_acc,
            'sparsity': ep_sparsity,
        }
        torch.save(ckpt_data, os.path.join(checkpoint_dir, 'checkpoint.tar'))
        if is_best:
            torch.save(ckpt_data, os.path.join(checkpoint_dir, 'best.tar'))
            print(f'    ★ New best! Saved.')
        print()

    # ==================================================================
    # Final report
    # ==================================================================
    remove_pruning_reparametrization(model)
    _, _, final_sp = get_model_sparsity(model)
    final_loss, final_acc = evaluate(model, test_loader, criterion, device, num_classes)

    print(f"{'=' * 60}")
    print(f"  Training Complete!")
    print(f"{'=' * 60}")
    print(f"  Rewind mode:          {args.rewind_mode}")
    print(f"  Distillation:         {'ON' if teacher else 'OFF'}")
    if teacher:
        print(f"    α = {args.distill_alpha}, T = {args.distill_temperature}, "
              f"anneal = {args.distill_anneal}")
    print(f"  Best test accuracy:   {best_val_acc:.2f}%")
    print(f"  Final test accuracy:  {final_acc:.2f}%")
    print(f"  Final sparsity:       {final_sp*100:.2f}%")
    print(f"\n  Per-layer sparsity:")
    print_layer_sparsity(model)

    # ---- Save history ----
    csv_path = os.path.join(experiment_dir, 'training_history.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"\n[History] {csv_path}")

    # ---- Save summary ----
    summary = {
        'best_test_acc': best_val_acc,
        'final_test_acc': final_acc,
        'final_sparsity': final_sp,
        'target_sparsity': args.target_sparsity,
        'rewind_mode': args.rewind_mode,
        'rewind_epoch': args.rewind_epoch if args.rewind_mode == 'weight' else None,
        'distillation': teacher is not None,
        'distill_alpha': args.distill_alpha,
        'distill_temperature': args.distill_temperature,
        'distill_anneal': args.distill_anneal,
        'teacher_checkpoint': args.teacher_checkpoint,
        'lr_schedule': 'cosine',
        'base_lr': args.lr,
        'min_lr': args.min_lr,
        'prune_start': args.prune_start,
        'prune_end': args.prune_end,
        'prune_freq': args.prune_freq,
        'total_epochs': args.epochs,
        'model': f'SFC-{args.weight_bit_width}W{args.act_bit_width}A',
        'hidden_features': hidden_features,
        'loss': args.loss,
        'optimizer': args.optimizer,
        'batch_size': args.batch_size,
        'seed': args.seed,
    }
    summary_path = os.path.join(experiment_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"[Summary] {summary_path}")

    # ---- Export ----
    if args.export_qonnx:
        best_ckpt = torch.load(
            os.path.join(checkpoint_dir, 'best.tar'), map_location='cpu')
        model.cpu()
        model.load_state_dict(best_ckpt['state_dict'])
        remove_pruning_reparametrization(model)
        onnx_path = os.path.join(experiment_dir,
            f'distill_sfc_{args.weight_bit_width}w{args.act_bit_width}a_sp{sp_pct}.onnx')
        export_model_qonnx(model, train_loader, onnx_path)

    print(f"\nDone! Results in: {experiment_dir}")


def train_one_epoch_no_distill(model, train_loader, criterion, optimizer,
                                device, num_classes, epoch, log_freq):
    """Standard training without distillation (fallback)."""
    model.train()
    criterion.train()

    losses = AverageMeter()
    top1 = AverageMeter()
    use_hinge = isinstance(criterion, SqrHingeLoss)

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

        if hasattr(model, 'clip_weights'):
            model.clip_weights(-1, 1)

        prec1, _ = accuracy(output.detach(), target, topk=(1, 5))
        losses.update(loss.item(), input_data.size(0))
        top1.update(prec1.item(), input_data.size(0))

        if i % log_freq == 0 or i == len(train_loader) - 1:
            print(
                f'    [{epoch}][{i}/{len(train_loader)}]  '
                f'Loss {losses.val:.4f} ({losses.avg:.4f})  '
                f'Top-1 {top1.val:.2f}% ({top1.avg:.2f}%)'
            )

    return losses.avg, top1.avg


if __name__ == '__main__':
    main()
