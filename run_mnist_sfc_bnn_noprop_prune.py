#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
BNN-NoProp-Prune: Binary Weight NoProp Pruning for MNIST SFC
==============================================================

Reconciles NoProp (diffusion-based local training) with Binary Neural Networks:

The Problem
-----------
NoProp requires **continuous** intermediate representations z_t (Gaussian-noised
class embeddings) flowing between blocks for the denoising process.  BNN uses
**binary** weights and activations ({-1, +1}).  These seem incompatible.

The Solution — Binary Weights, Continuous Signals
--------------------------------------------------
Key insight: separate **weight quantization** from **inter-block signal flow**.

  ┌──────────────────────────────────────────────────────────────┐
  │  WEIGHTS (within each block):  BINARY (1-bit QuantLinear)    │
  │  ─ QuantLinear with 1-bit weights from Brevitas               │
  │  ─ sign(W) ∈ {-1, +1}, trained via STE                       │
  │  ─ This is where hardware efficiency & pruning benefits are   │
  │                                                                │
  │  SIGNALS (between blocks):  CONTINUOUS (float32)              │
  │  ─ z_t = diffusion variable, Gaussian-noised class embedding  │
  │  ─ Must remain continuous for denoising math to work          │
  │                                                                │
  │  ACTIVATIONS (within block):  CONTINUOUS (tanh → [-1, 1])    │
  │  ─ QuantLinear(1-bit W) output is continuous:                  │
  │      output = x @ sign(W) = Σ ±x_i  (continuous if x is)     │
  │  ─ BatchNorm rescales to arbitrary range                      │
  │  ─ tanh provides smooth [-1,1] nonlinearity (BNN range)      │
  └──────────────────────────────────────────────────────────────┘

  This is effectively a "Binary Weight Network" (BWN, Rastegari 2016).
  Each NoProp block uses binary weights internally but processes continuous
  diffusion signals.  STE handles gradient flow through quantization.

Why pruning is EASIER with NoProp:
  - Each block is trained independently (no cross-block gradient)
  - Pruning block k does NOT affect block j's training
  - Each block can independently recover from pruning
  - No gradient interference between pruned and unpruned blocks

Class Embedding
---------------
  Bipolar encoding:  u_y ∈ {-1, +1}^C
    u_y[y] = +1,  u_y[i≠y] = -1

  This matches BNN value range and aligns with SqrHingeLoss target encoding
  from the original SFC.  The noise schedule smoothly transitions:
    z_0 ~ N(0, I)  →  z_T ≈ u_y ∈ {-1, +1}^C

Architecture
------------
  T BNN denoising blocks + BNN output classifier
  Each block:
    x path:   QuantLinear(784→H, 1-bit W) → BN → tanh
    z path:   QuantLinear(d→H, 1-bit W)   → BN → tanh
    combine:  QuantLinear(2H→H, 1-bit W)  → BN → tanh → Dropout
    head:     QuantLinear(H→C, 1-bit W)   → TensorNorm
    output:   softmax(head) @ W_embed → û_t (continuous)

Usage:
    # BNN-NoProp + prune to 90%%
    python run_mnist_sfc_bnn_noprop_prune.py --gpu 0 \\
        --target_sparsity 0.9 --epochs 100 \\
        --prune_start 10 --prune_end 60 --prune_freq 5

    # BNN-NoProp baseline (no pruning)
    python run_mnist_sfc_bnn_noprop_prune.py --gpu 0 \\
        --target_sparsity 0.0 --epochs 100

    # Fewer blocks, wider hidden
    python run_mnist_sfc_bnn_noprop_prune.py --gpu 0 \\
        --T 5 --hidden_dim 512 --target_sparsity 0.9

    # Random block sampling (faster training)
    python run_mnist_sfc_bnn_noprop_prune.py --gpu 0 \\
        --training_mode random --target_sparsity 0.9

Reference:
    Li, Teh & Pascanu, "NoProp: Training Neural Networks without Full
    Back-propagation or Full Forward-propagation", CoLLAs 2025.
    (arXiv:2503.24322)
"""

import argparse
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
from torch.nn import BatchNorm1d

# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from datasets.mnist import get_mnist_dataset
from models.common import CommonWeightQuant
from models.tensor_norm import TensorNorm
from brevitas.nn import QuantLinear


# ===================== BNN-NoProp Model =====================================

class BNNNoPropBlock(nn.Module):
    """
    A single NoProp denoising block with **binary (1-bit) weights**.

    Input:  z_{t-1} ∈ R^d  (noisy class embedding — continuous)
            x       ∈ R^n  (flattened image — continuous)
    Output: û       ∈ R^d  (predicted clean class embedding — continuous)

    Internal computation uses QuantLinear with 1-bit weights (via STE).
    Activations use tanh (smooth, maps to [-1,1], BNN-compatible range).

    Why QuantLinear preserves continuous signals:
        output = x @ sign(W) = Σ ±x_i
        With continuous x, the output is continuous (sum of ±x_i).
        BN then rescales to arbitrary range.  tanh smoothly squashes to [-1,1].
    """

    def __init__(self, input_dim, embed_dim, hidden_dim, num_classes,
                 weight_bit_width=1, dropout=0.2):
        super().__init__()

        # Image pathway:  x ∈ R^784 → h_x ∈ R^H
        self.x_linear = QuantLinear(
            input_dim, hidden_dim, bias=False,
            weight_bit_width=weight_bit_width,
            weight_quant=CommonWeightQuant)
        self.x_bn = BatchNorm1d(hidden_dim)

        # Latent pathway:  z_{t-1} ∈ R^d → h_z ∈ R^H
        self.z_linear = QuantLinear(
            embed_dim, hidden_dim, bias=False,
            weight_bit_width=weight_bit_width,
            weight_quant=CommonWeightQuant)
        self.z_bn = BatchNorm1d(hidden_dim)

        # Combine:  [h_x, h_z] ∈ R^{2H} → h ∈ R^H
        self.combine_linear = QuantLinear(
            hidden_dim * 2, hidden_dim, bias=False,
            weight_bit_width=weight_bit_width,
            weight_quant=CommonWeightQuant)
        self.combine_bn = BatchNorm1d(hidden_dim)
        self.drop = nn.Dropout(dropout)

        # Output head:  h ∈ R^H → logits ∈ R^C
        self.head_linear = QuantLinear(
            hidden_dim, num_classes, bias=False,
            weight_bit_width=weight_bit_width,
            weight_quant=CommonWeightQuant)
        self.head_norm = TensorNorm()

    def forward(self, z_prev, x, W_embed):
        """
        Returns:
            u_hat:  [B, embed_dim]  predicted clean class embedding
            logits: [B, num_classes]
        """
        hx = torch.tanh(self.x_bn(self.x_linear(x)))
        hz = torch.tanh(self.z_bn(self.z_linear(z_prev)))
        h = torch.cat([hx, hz], dim=1)
        h = torch.tanh(self.combine_bn(self.combine_linear(h)))
        h = self.drop(h)
        logits = self.head_norm(self.head_linear(h))

        # û_t = softmax(logits) @ W_embed  (convex combination of embeddings)
        probs = F.softmax(logits, dim=1)        # [B, C]
        u_hat = torch.matmul(probs, W_embed)    # [B, d]
        return u_hat, logits


class BNNNoPropSFC(nn.Module):
    """
    BNN-NoProp-DT model for MNIST classification.

    Architecture:
      - T denoising blocks, each with 1-bit QuantLinear weights
      - Bipolar class embedding: u_y[y]=+1, u_y[i≠y]=-1
      - Cosine noise schedule  ᾱ_0 ≈ 0 → ᾱ_T ≈ 1
      - BNN output classifier: QuantLinear + TensorNorm
    """

    def __init__(self, T=10, input_dim=784, hidden_dim=256,
                 num_classes=10, weight_bit_width=1, dropout=0.2):
        super().__init__()

        self.T = T
        self.num_classes = num_classes
        self.embed_dim = num_classes

        # Bipolar embedding: u_y[y] = +1, u_y[i≠y] = -1
        W = -torch.ones(num_classes, num_classes)
        W.fill_diagonal_(1.0)
        self.register_buffer('W_embed', W)

        # Cosine noise schedule
        alpha_bar = self._build_cosine_schedule(T)
        self.register_buffer('alpha_bar', alpha_bar)

        # T BNN denoising blocks
        self.blocks = nn.ModuleList([
            BNNNoPropBlock(input_dim, self.embed_dim, hidden_dim,
                           num_classes, weight_bit_width, dropout)
            for _ in range(T)
        ])

        # BNN output classifier: z_T → class logits
        self.classifier_linear = QuantLinear(
            self.embed_dim, num_classes, bias=False,
            weight_bit_width=weight_bit_width,
            weight_quant=CommonWeightQuant)
        self.classifier_norm = TensorNorm()

        # Initialize QuantLinear weights uniformly in [-1, 1] (standard BNN init)
        for m in self.modules():
            if isinstance(m, QuantLinear):
                torch.nn.init.uniform_(m.weight.data, -1, 1)

    @staticmethod
    def _build_cosine_schedule(T):
        """ᾱ_t = sin²(πt / (2T)),  increasing from ~0 to ~1."""
        t = torch.arange(T + 1, dtype=torch.float32)
        alpha_bar = torch.sin(t / T * math.pi / 2.0) ** 2
        alpha_bar = alpha_bar.clamp(min=1e-4, max=1.0 - 1e-4)
        return alpha_bar

    def snr_weight(self, t):
        """SNR(t) - SNR(t-1), capped for numerical stability."""
        snr_t = self.alpha_bar[t] / (1.0 - self.alpha_bar[t])
        snr_prev = self.alpha_bar[t - 1] / (1.0 - self.alpha_bar[t - 1])
        return (snr_t - snr_prev).clamp(min=0.01, max=50.0)

    def sample_noisy_label(self, u_y, t):
        """z_{t-1} ~ q(z_{t-1}|y) = N(√ᾱ_{t-1} · u_y, (1-ᾱ_{t-1})·I)"""
        ab = self.alpha_bar[t - 1]
        mean = ab.sqrt() * u_y
        std = (1.0 - ab).sqrt()
        return mean + std * torch.randn_like(u_y)

    def clip_weights(self, min_val=-1, max_val=1):
        """Clip underlying float weights to [-1, 1] (standard BNN practice)."""
        for m in self.modules():
            if isinstance(m, QuantLinear):
                if hasattr(m, 'weight_orig'):
                    m.weight_orig.data.clamp_(min_val, max_val)
                else:
                    m.weight.data.clamp_(min_val, max_val)

    @torch.no_grad()
    def inference(self, x, deterministic=False):
        """
        Sequential denoising inference:
            z_0 ~ N(0,I) → block_1 → z_1 → ... → block_T → z_T → classifier

        z_t = a_t · û_t + b_t · z_{t-1} [+ c_t · ε_t]

        Coefficients from NoProp Eq. 40-41 (posterior of OU process).
        """
        B = x.size(0)
        z = torch.randn(B, self.embed_dim, device=x.device)

        for t in range(1, self.T + 1):
            u_hat, _ = self.blocks[t - 1](z, x, self.W_embed)

            ab_t = self.alpha_bar[t]
            ab_prev = self.alpha_bar[t - 1]
            alpha_prev = ab_prev / (ab_t + 1e-8)

            denom = (1.0 - ab_prev).clamp(min=1e-8)
            a_t = ab_t * (1.0 - alpha_prev) / denom
            b_t = alpha_prev * (1.0 - ab_t) / denom
            c_t_sq = ((1.0 - ab_t) * (1.0 - alpha_prev) / denom).clamp(min=0.0)

            z = a_t * u_hat + b_t * z
            if not deterministic and t < self.T:
                z = z + c_t_sq.sqrt() * torch.randn_like(z)

        logits = self.classifier_norm(self.classifier_linear(z))
        return logits

    def forward(self, x):
        """Deterministic forward (for export / quick eval)."""
        x = x.view(x.size(0), -1)
        x = 2.0 * x - 1.0
        return self.inference(x, deterministic=True)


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


# ====================== Cosine Annealing LR =================================

def cosine_lr(base_lr, epoch, total_epochs, warmup_epochs=0, min_lr=0.0):
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer, lr):
    for pg in optimizer.param_groups:
        pg['lr'] = lr


# ========================= Pruning Helpers ==================================

def get_prunable_layers(model):
    """All QuantLinear layers in the blocks (not classifier)."""
    layers = []
    for name, mod in model.named_modules():
        if isinstance(mod, QuantLinear) and 'classifier' not in name:
            layers.append((mod, 'weight'))
    return layers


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
    if not layers:
        return
    prune.global_unstructured(
        layers,
        pruning_method=prune.L1Unstructured,
        amount=sparsity,
    )


def get_model_sparsity(model):
    total_zeros = total_params = 0
    for name, mod in model.named_modules():
        if isinstance(mod, QuantLinear) and 'classifier' not in name:
            w = mod.weight.data
            total_params += w.numel()
            total_zeros += (w == 0).sum().item()
    sp = total_zeros / total_params if total_params > 0 else 0.0
    return total_zeros, total_params, sp


def print_layer_sparsity(model):
    print(f"  {'Layer':<45} {'Shape':<16} {'Total':>8} {'Zeros':>8} {'Sp':>9}")
    print("  " + "-" * 90)
    for name, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            w = mod.weight.data
            n = w.numel()
            z = (w == 0).sum().item()
            print(f"  {name:<45} {str(list(w.shape)):<16} {n:>8} {z:>8} {z/n*100:>8.2f}%")
    tz, tp, tsp = get_model_sparsity(model)
    print("  " + "-" * 90)
    print(f"  {'Overall (blocks)':<45} {'':<16} {tp:>8} {tz:>8} {tsp*100:>8.2f}%")


# ======================== Training / Eval ===================================

def train_one_epoch_sequential(model, train_loader, optimizer, device,
                               epoch, eta, log_freq):
    """
    NoProp-DT training (Algorithm 1): iterate t = 1..T, each over all batches.

    Loss_t = (η/2) · w_t · ‖û_t - u_y‖²  +  CE(classifier(z_T), y)

    Gradient flows ONLY within block t and classifier — no cross-block backprop.
    STE handles gradient through binary weight quantization.
    """
    model.train()
    T = model.T

    losses = AverageMeter()
    losses_denoise = AverageMeter()
    losses_ce = AverageMeter()
    top1 = AverageMeter()

    for t in range(1, T + 1):
        w_t = model.snr_weight(t).item()
        ab_T = model.alpha_bar[T]

        for i, (input_data, target) in enumerate(train_loader):
            input_data = input_data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            x = input_data.view(input_data.size(0), -1)
            x = 2.0 * x - 1.0
            B = x.size(0)

            u_y = model.W_embed[target]                        # [B, d] bipolar

            # --- Noisy label for block t ---
            z_prev = model.sample_noisy_label(u_y, t)

            # --- Block t denoising prediction ---
            u_hat, _ = model.blocks[t - 1](z_prev, x, model.W_embed)
            loss_denoise = F.mse_loss(u_hat, u_y)

            # --- Classifier on near-clean z_T ---
            z_T = (ab_T.sqrt() * u_y
                   + (1.0 - ab_T).sqrt() * torch.randn_like(u_y))
            logits_out = model.classifier_norm(
                model.classifier_linear(z_T))
            loss_ce = F.cross_entropy(logits_out, target)

            # --- Total NoProp loss (Eq. 8) ---
            loss = 0.5 * eta * w_t * loss_denoise + loss_ce

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # --- BNN weight clipping ---
            model.clip_weights(-1, 1)

            prec1, = accuracy(logits_out.detach(), target, topk=(1,))
            losses.update(loss.item(), B)
            losses_denoise.update(loss_denoise.item(), B)
            losses_ce.update(loss_ce.item(), B)
            top1.update(prec1.item(), B)

            if (i % log_freq == 0 or i == len(train_loader) - 1) and t in (1, T):
                print(
                    f'    [E{epoch}][B{t}/{T}][{i}/{len(train_loader)}]  '
                    f'Loss {losses.val:.4f}({losses.avg:.4f})  '
                    f'Denoise {losses_denoise.val:.4f}  CE {losses_ce.val:.4f}  '
                    f'Acc {top1.val:.1f}%({top1.avg:.1f}%)'
                )

    return losses.avg, losses_denoise.avg, losses_ce.avg, top1.avg


def train_one_epoch_random(model, train_loader, optimizer, device,
                           epoch, eta, log_freq):
    """
    Faster variant: randomly sample one block per batch.
    ~T× faster per epoch, but noisier gradient estimate.
    """
    model.train()
    T = model.T
    ab_T = model.alpha_bar[T]

    losses = AverageMeter()
    losses_denoise = AverageMeter()
    losses_ce = AverageMeter()
    top1 = AverageMeter()

    for i, (input_data, target) in enumerate(train_loader):
        input_data = input_data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        x = input_data.view(input_data.size(0), -1)
        x = 2.0 * x - 1.0
        B = x.size(0)

        t = random.randint(1, T)
        w_t = model.snr_weight(t).item()

        u_y = model.W_embed[target]
        z_prev = model.sample_noisy_label(u_y, t)

        u_hat, _ = model.blocks[t - 1](z_prev, x, model.W_embed)
        loss_denoise = F.mse_loss(u_hat, u_y)

        z_T = (ab_T.sqrt() * u_y
               + (1.0 - ab_T).sqrt() * torch.randn_like(u_y))
        logits_out = model.classifier_norm(
            model.classifier_linear(z_T))
        loss_ce = F.cross_entropy(logits_out, target)

        # Scale by T (unbiased estimator: sample 1 of T blocks)
        loss = 0.5 * eta * T * w_t * loss_denoise + loss_ce

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.clip_weights(-1, 1)

        prec1, = accuracy(logits_out.detach(), target, topk=(1,))
        losses.update(loss.item(), B)
        losses_denoise.update(loss_denoise.item(), B)
        losses_ce.update(loss_ce.item(), B)
        top1.update(prec1.item(), B)

        if i % log_freq == 0 or i == len(train_loader) - 1:
            print(
                f'    [E{epoch}][{i}/{len(train_loader)}]  '
                f'Loss {losses.val:.4f}({losses.avg:.4f})  '
                f'Denoise {losses_denoise.val:.4f}  CE {losses_ce.val:.4f}  '
                f'Acc {top1.val:.1f}%({top1.avg:.1f}%)'
            )

    return losses.avg, losses_denoise.avg, losses_ce.avg, top1.avg


@torch.no_grad()
def evaluate(model, test_loader, device, n_samples=5):
    """
    Multi-sample stochastic inference: run n_samples times, average logits.
    Reduces variance from random z_0 initialisation.
    """
    model.eval()
    top1 = AverageMeter()
    losses = AverageMeter()

    for input_data, target in test_loader:
        input_data = input_data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        x = input_data.view(input_data.size(0), -1)
        x = 2.0 * x - 1.0

        logits_sum = None
        for _ in range(n_samples):
            logits = model.inference(x, deterministic=False)
            logits_sum = logits if logits_sum is None else logits_sum + logits

        logits_avg = logits_sum / n_samples
        loss = F.cross_entropy(logits_avg, target)

        prec1, = accuracy(logits_avg, target, topk=(1,))
        top1.update(prec1.item(), target.size(0))
        losses.update(loss.item(), target.size(0))

    return losses.avg, top1.avg


def export_onnx(model, export_path):
    """Export to standard ONNX (deterministic forward)."""
    model_cpu = model.cpu()
    model_cpu.eval()
    dummy = torch.randn(1, 1, 28, 28)
    torch.onnx.export(
        model_cpu, dummy, export_path,
        input_names=['input'], output_names=['output'],
        dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
        opset_version=13,
    )
    fsize = os.path.getsize(export_path) / 1024 / 1024
    print(f"[Export] ONNX saved to {export_path} ({fsize:.1f} MB)")


# ========================= Args ============================================

def parse_args():
    p = argparse.ArgumentParser(
        description='BNN-NoProp-Prune: Binary Weight NoProp Pruning')

    p.add_argument('--data_dir', type=str, default=None)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--num_workers', type=int, default=4)

    # BNN-NoProp Architecture
    p.add_argument('--T', type=int, default=10,
                   help='Number of denoising blocks (default: 10)')
    p.add_argument('--hidden_dim', type=int, default=256,
                   help='Hidden dim per block (default: 256)')
    p.add_argument('--weight_bit_width', type=int, default=1,
                   help='Weight bit width (default: 1 = binary)')
    p.add_argument('--dropout', type=float, default=0.2)

    # Training
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--min_lr', type=float, default=1e-5)
    p.add_argument('--lr_warmup', type=int, default=3)
    p.add_argument('--weight_decay', type=float, default=0.001)
    p.add_argument('--eta', type=float, default=0.1,
                   help='η: denoising loss weight (default: 0.1)')
    p.add_argument('--training_mode', type=str, default='sequential',
                   choices=['sequential', 'random'])

    # Pruning
    p.add_argument('--target_sparsity', type=float, default=0.9)
    p.add_argument('--prune_start', type=int, default=10)
    p.add_argument('--prune_end', type=int, default=60)
    p.add_argument('--prune_freq', type=int, default=5)

    # Inference
    p.add_argument('--n_inference_samples', type=int, default=5)

    # Device
    p.add_argument('--gpu', type=int, default=None)
    p.add_argument('--seed', type=int, default=42)

    # Logging
    p.add_argument('--log_freq', type=int, default=200)
    p.add_argument('--results_dir', type=str, default=None)
    p.add_argument('--experiment_name', type=str, default=None)

    # Resume / Evaluate / Export
    p.add_argument('--resume', type=str, default=None)
    p.add_argument('--evaluate', action='store_true')
    p.add_argument('--export_onnx', action='store_true')

    return p.parse_args()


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
            f'bnn_noprop_T{args.T}_h{args.hidden_dim}'
            f'_{args.weight_bit_width}b_sp{sp_pct}_{timestamp}'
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

    # ---- Model ----
    num_classes = 10
    model = BNNNoPropSFC(
        T=args.T,
        input_dim=784,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        weight_bit_width=args.weight_bit_width,
        dropout=args.dropout,
    )

    total_params = sum(p.numel() for p in model.parameters())
    block_params = sum(
        p.numel() for n, p in model.named_parameters()
        if 'classifier' not in n)

    # Count QuantLinear params
    quant_params = sum(
        m.weight.numel()
        for m in model.modules() if isinstance(m, QuantLinear))

    # ---- Resume ----
    if args.resume:
        print(f"[Resume] {args.resume}")
        ckpt = torch.load(args.resume, map_location='cpu')
        if 'state_dict' in ckpt:
            model.load_state_dict(ckpt['state_dict'])
        else:
            model.load_state_dict(ckpt)

    model = model.to(device)

    # ---- Evaluate only ----
    if args.evaluate:
        print("\n" + "=" * 60)
        print("  Evaluation Mode")
        print("=" * 60)
        test_loss, test_acc = evaluate(
            model, test_loader, device, args.n_inference_samples)
        print(f"\n  Test Loss: {test_loss:.4f}  |  Test Acc: {test_acc:.2f}%")
        print(f"  ({args.n_inference_samples}-sample avg)\n")
        print("  Weight Sparsity:")
        print_layer_sparsity(model)
        if args.export_onnx:
            remove_pruning_reparametrization(model)
            onnx_path = os.path.join(experiment_dir,
                f'bnn_noprop_T{args.T}_sp{sp_pct}.onnx')
            export_onnx(model, onnx_path)
        return

    # ---- Optimizer: AdamW ----
    optimizer = optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # ---- Print plan ----
    print(f"\n[Model] BNN-NoProp-SFC  T={args.T}, H={args.hidden_dim}, "
          f"W={args.weight_bit_width}-bit")
    print(f"  Total params:      {total_params:,}")
    print(f"  Block params:      {block_params:,}  (prunable)")
    print(f"  QuantLinear params: {quant_params:,}  (binary weights)")
    print(f"  Embed type:        bipolar {{-1, +1}}^{model.embed_dim}")

    print(f"\n[Training]")
    print(f"  Mode:       {args.training_mode}")
    speed = "T passes/epoch" if args.training_mode == 'sequential' else "1 pass/epoch"
    print(f"  Data:       {speed}")
    print(f"  η:          {args.eta}")
    print(f"  Optimizer:  AdamW (lr={args.lr}, wd={args.weight_decay})")
    print(f"  LR:         cosine ({args.lr} → {args.min_lr})")
    print(f"  Inference:  {args.n_inference_samples}-sample avg")
    print(f"  BNN:        clip_weights(-1, 1) after each step")

    if args.target_sparsity > 0:
        print(f"\n[Pruning]")
        print(f"  Target:     {args.target_sparsity*100:.0f}%")
        print(f"  Window:     epoch {args.prune_start} → {args.prune_end}")
        print(f"  Frequency:  every {args.prune_freq} epochs")
    else:
        print(f"\n[Pruning] DISABLED")

    print(f"  Epochs:     {args.epochs}")

    # Noise schedule
    print(f"\n  Noise schedule:")
    print(f"  {'t':>4}  {'ᾱ_t':>8}  {'SNR':>10}  {'w_t':>8}")
    print(f"  {'─'*4}  {'─'*8}  {'─'*10}  {'─'*8}")
    for t in range(0, args.T + 1):
        ab = model.alpha_bar[t].item()
        snr = ab / (1.0 - ab)
        w = model.snr_weight(t).item() if t > 0 else 0.0
        print(f"  {t:>4}  {ab:>8.4f}  {snr:>10.4f}  {w:>8.4f}")

    # ==================================================================
    print(f"\n{'=' * 60}")
    print(f"  Starting BNN-NoProp Training + Gradual Pruning")
    print(f"{'=' * 60}\n")

    history = []
    best_test_acc = 0.0

    train_fn = (train_one_epoch_sequential if args.training_mode == 'sequential'
                else train_one_epoch_random)

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        # ---- Cosine LR ----
        lr = cosine_lr(args.lr, epoch, args.epochs, args.lr_warmup, args.min_lr)
        set_lr(optimizer, lr)

        # ---- Train ----
        train_loss, denoise_loss, ce_loss, train_acc = train_fn(
            model, train_loader, optimizer, device,
            epoch, args.eta, args.log_freq)

        # ---- Prune ----
        if (args.target_sparsity > 0
                and args.prune_start <= epoch <= args.prune_end
                and epoch % args.prune_freq == 0):
            target_sp = compute_sparsity_schedule(
                epoch, args.target_sparsity, args.prune_start, args.prune_end)
            apply_global_pruning(model, sparsity=target_sp)
            _, _, actual_sp = get_model_sparsity(model)
            print(f"  ✂ Epoch {epoch}: prune → target {target_sp*100:.1f}%, "
                  f"actual {actual_sp*100:.2f}%")

        # ---- Evaluate ----
        test_loss, test_acc = evaluate(
            model, test_loader, device, args.n_inference_samples)

        epoch_time = time.time() - epoch_start
        _, _, ep_sparsity = get_model_sparsity(model)
        current_lr = optimizer.param_groups[0]['lr']

        record = {
            'epoch': epoch,
            'train_loss': train_loss,
            'denoise_loss': denoise_loss,
            'ce_loss': ce_loss,
            'train_acc': train_acc,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'sparsity': ep_sparsity,
            'lr': current_lr,
            'epoch_time': epoch_time,
        }
        history.append(record)

        is_best = test_acc > best_test_acc
        if is_best:
            best_test_acc = test_acc

        if args.target_sparsity <= 0:
            phase = "TRAIN"
        elif epoch < args.prune_start:
            phase = "WARMUP"
        elif epoch <= args.prune_end:
            phase = "PRUNE"
        else:
            phase = "FINETUNE"

        print(
            f'\n>>> [{phase}] Epoch {epoch}/{args.epochs}  '
            f'Train: {train_acc:.2f}%  Test: {test_acc:.2f}%  '
            f'Best: {best_test_acc:.2f}%  '
            f'Sp: {ep_sparsity*100:.1f}%  '
            f'LR: {current_lr:.6f}  Time: {epoch_time:.1f}s'
        )

        ckpt_data = {
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optim_dict': optimizer.state_dict(),
            'best_test_acc': best_test_acc,
            'sparsity': ep_sparsity,
            'args': vars(args),
        }
        torch.save(ckpt_data, os.path.join(checkpoint_dir, 'checkpoint.tar'))
        if is_best:
            torch.save(ckpt_data, os.path.join(checkpoint_dir, 'best.tar'))
            print(f'    ★ New best! Saved.')
        print()

    # ==================================================================
    remove_pruning_reparametrization(model)
    _, _, final_sp = get_model_sparsity(model)
    final_loss, final_acc = evaluate(
        model, test_loader, device, args.n_inference_samples)

    print(f"{'=' * 60}")
    print(f"  Training Complete!")
    print(f"{'=' * 60}")
    print(f"  Model:              BNN-NoProp-SFC (T={args.T}, H={args.hidden_dim}, "
          f"W={args.weight_bit_width}b)")
    print(f"  Training mode:      {args.training_mode}")
    print(f"  Best test accuracy: {best_test_acc:.2f}%")
    print(f"  Final test accuracy:{final_acc:.2f}%")
    print(f"  Final sparsity:     {final_sp*100:.2f}%")
    print(f"  Total params:       {total_params:,}")
    print(f"  Binary params:      {quant_params:,}")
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
        'best_test_acc': best_test_acc,
        'final_test_acc': final_acc,
        'final_sparsity': final_sp,
        'target_sparsity': args.target_sparsity,
        'method': 'BNN-NoProp-DT',
        'T': args.T,
        'hidden_dim': args.hidden_dim,
        'weight_bit_width': args.weight_bit_width,
        'embed_type': 'bipolar',
        'training_mode': args.training_mode,
        'eta': args.eta,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'total_epochs': args.epochs,
        'total_params': total_params,
        'block_params': block_params,
        'quant_params': quant_params,
        'batch_size': args.batch_size,
        'seed': args.seed,
    }
    summary_path = os.path.join(experiment_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"[Summary] {summary_path}")

    if args.export_onnx:
        best_ckpt = torch.load(
            os.path.join(checkpoint_dir, 'best.tar'), map_location='cpu')
        model.cpu()
        model.load_state_dict(best_ckpt['state_dict'])
        remove_pruning_reparametrization(model)
        onnx_path = os.path.join(experiment_dir,
            f'bnn_noprop_T{args.T}_sp{sp_pct}.onnx')
        export_onnx(model, onnx_path)

    print(f"\nDone! Results in: {experiment_dir}")


if __name__ == '__main__':
    main()
