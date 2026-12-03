"""
Glow Training Pipeline -- Imbalanced Setting
=============================================
Trains conditional Glow models on Raman spectral residuals under a 4:2:1
class imbalance and generates synthetic spectra for data augmentation.

Class imbalance (applied to training only; validation stays balanced)
---------------------------------------------------------------------
    Classes  0-9  (majority): 8 samples at n=10, 20 at n=25
    Classes 10-19 (medium):   4 samples at n=10, 10 at n=25
    Classes 20-29 (minority): 2 samples at n=10,  5 at n=25

Output files (per domain, per budget)
--------------------------------------
    syn_Glow_imbalanced_residual_n{b}_T10.npy  -- synthetic spectra
    labels_imbalanced_n{b}.npy                 -- synthetic labels
    class_means_imbalanced_n{b}.npy            -- per-class mean spectra used for reconstruction

Install dependencies
--------------------
    pip install torch nflows numpy
"""

import os
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from nflows.flows import Flow
from nflows.distributions import StandardNormal
from nflows.transforms import (
    CompositeTransform,
    ActNorm,
    AffineCouplingTransform,
    RandomPermutation,
)

# =============================================================================
# CONFIGURATION  --  edit DOMAINS and BUDGETS to select which runs to execute
# =============================================================================
DOMAINS = ['reference', 'finetune']
BUDGETS = [10, 25]
# =============================================================================

# Fixed settings
N_CLASSES = 30
SPEC_DIM  = 1000
SEED      = 42
TEMP      = 1.0
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(SEED)
np.random.seed(SEED)

# Hyperparameters per budget (capacity scales with data size)
CONFIGS = {
    10: dict(n_steps=2, hidden=64, n_blocks=1, epochs=600,  lr=0.001,  batch=32, patience=80),
    25: dict(n_steps=4, hidden=64, n_blocks=1, epochs=800,  lr=0.0005, batch=32, patience=100),
}


# =============================================================================
# Data helpers
# =============================================================================

def load_data(domain, budget):
    """
    Load spectra and index files for the given domain and budget,
    then apply class imbalance to the training set.
    Update the file names below to match your directory structure.
    """
    if domain == 'reference':
        X_full = np.load('X_ref_train_smooth.npy').astype(np.float32)
        y_full = np.load('y_ref_train_500.npy').astype(np.int64)
    else:
        X_full = np.load('X_finetune_smooth.npy').astype(np.float32)
        y_full = np.load('y_finetune.npy').astype(np.int64)

    raw_train_idx = np.load(f'train_idx_n{budget}.npy')
    val_idx       = np.load(f'val_idx_n{budget}.npy')

    # Apply imbalance to training only; validation stays balanced
    train_idx        = create_imbalanced_idx(raw_train_idx, y_full, budget)
    X_train, y_train = X_full[train_idx], y_full[train_idx]
    X_val,   y_val   = X_full[val_idx],   y_full[val_idx]
    return X_train, y_train, X_val, y_val


def create_imbalanced_idx(original_idx, y_full, budget):
    """
    Subsample balanced training indices to create a 4:2:1 class imbalance.
    Validation indices are not modified and remain balanced.
    """
    y_train = y_full[original_idx]
    new_idx = []
    for c in range(N_CLASSES):
        global_idx = original_idx[np.where(y_train == c)[0]]
        if budget == 10:
            keep = 8 if c < 10 else (4 if c < 20 else 2)
        else:
            keep = 20 if c < 10 else (10 if c < 20 else 5)
        new_idx.extend(global_idx[:keep])
    return np.array(new_idx, dtype=np.int64)


def compute_class_means(X, y):
    means = {}
    for c in range(N_CLASSES):
        means[c] = X[y == c].mean(axis=0).astype(np.float32)
    return means


def compute_residuals(X, y, means):
    R = np.zeros_like(X)
    for i in range(len(X)):
        R[i] = X[i] - means[int(y[i])]
    return R.astype(np.float32)


class ResidualScaler:
    """Global z-score scaler fitted on training residuals."""
    def fit(self, R):
        self.mu    = float(R.mean())
        self.sigma = float(R.std())
        return self

    def transform(self, R):
        return ((R - self.mu) / (self.sigma + 1e-8)).astype(np.float32)

    def inverse(self, R_scaled):
        return (R_scaled * self.sigma + self.mu).astype(np.float32)


def one_hot(y):
    oh = torch.zeros(len(y), N_CLASSES)
    oh[torch.arange(len(y)), torch.as_tensor(y).long()] = 1.0
    return oh.to(DEVICE)


# =============================================================================
# Glow architecture
# =============================================================================

class ContextConcatNet(nn.Module):
    """MLP coupling network that concatenates the class one-hot to its input."""
    def __init__(self, in_features, hidden, out_features, n_blocks, context_features):
        super().__init__()
        layers = [nn.Linear(in_features + context_features, hidden), nn.ReLU()]
        for _ in range(n_blocks - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        layers.append(nn.Linear(hidden, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x, context=None):
        if context is not None:
            x = torch.cat([x, context], dim=1)
        return self.net(x)


def build_glow(cfg):
    """
    Build a Glow-style flow with ActNorm, affine coupling, and random
    permutations. The class one-hot vector is injected via ContextConcatNet.
    """
    half_dim   = SPEC_DIM // 2
    other_dim  = SPEC_DIM - half_dim
    transforms = []

    for _ in range(cfg['n_steps']):
        transforms.append(ActNorm(features=SPEC_DIM))

        def make_net(in_f, out_f, h=cfg['hidden'], nb=cfg['n_blocks']):
            return ContextConcatNet(in_f, h, out_f, nb, context_features=N_CLASSES)

        mask_array = torch.cat([torch.ones(half_dim), torch.zeros(other_dim)])
        transforms.append(
            AffineCouplingTransform(mask=mask_array, transform_net_create_fn=make_net)
        )
        transforms.append(RandomPermutation(features=SPEC_DIM))

    return Flow(
        transform=CompositeTransform(transforms),
        distribution=StandardNormal(shape=[SPEC_DIM]),
    ).to(DEVICE)


# =============================================================================
# Training
# =============================================================================

def train_glow(model, X_tr, y_tr, X_vl, y_vl, cfg):
    Xtr  = torch.from_numpy(X_tr).float().to(DEVICE)
    ctr  = one_hot(y_tr)
    Xvl  = torch.from_numpy(X_vl).float().to(DEVICE)
    cvl  = one_hot(y_vl)

    loader = DataLoader(TensorDataset(Xtr, ctr), batch_size=cfg['batch'],
                        shuffle=True, drop_last=False)

    opt   = optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['epochs'], eta_min=1e-5)

    best_val = float('inf')
    best_w   = copy.deepcopy(model.state_dict())
    patience = 0

    for epoch in range(cfg['epochs']):
        model.train()
        for xb, cb in loader:
            opt.zero_grad()
            nll = torch.mean(-model.log_prob(xb, context=cb))
            if torch.isnan(nll):
                continue
            nll.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_nll = torch.mean(-model.log_prob(Xvl, context=cvl)).item()

        if val_nll < best_val - 1e-4:
            best_val = val_nll
            best_w   = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1

        if (epoch + 1) % 100 == 0:
            print(f'  Epoch {epoch+1}  val_nll={val_nll:.4f}  patience={patience}')

        if patience >= cfg['patience']:
            print(f'  Early stopping at epoch {epoch+1}')
            break

    model.load_state_dict(best_w)
    print(f'  Best val NLL: {best_val:.4f}')
    return model


# =============================================================================
# Generation
# =============================================================================

@torch.no_grad()
def generate(model, n_per_class_list, batch_size=512):
    """
    Sample residuals from the trained flow with per-class counts.
    n_per_class_list: list of 30 integers so minority classes receive
    more synthetic samples and no replacement sampling is needed downstream.
    """
    labels = np.concatenate([
        np.full(n_per_class_list[c], c) for c in range(N_CLASSES)
    ])
    chunks = []
    for start in range(0, len(labels), batch_size):
        batch_labels = labels[start:start + batch_size]
        cond         = one_hot(batch_labels)
        noise        = torch.randn(len(batch_labels), SPEC_DIM, device=DEVICE) * TEMP
        samples, _   = model._transform.inverse(noise, context=cond)
        chunks.append(samples.cpu().numpy())
        torch.cuda.empty_cache()
    return np.concatenate(chunks, axis=0).astype(np.float32), labels


def reconstruct(raw, syn_labels, scaler, class_means):
    """Inverse-scale residuals, add class mean, clip to valid range."""
    r     = scaler.inverse(raw)
    X_syn = np.stack([r[i] + class_means[c] for i, c in enumerate(syn_labels)])

    total      = X_syn.size
    below_zero = (X_syn < 0).sum() / total * 100
    above_one  = (X_syn > 1).sum() / total * 100
    print(f'  Clip diagnostic -- below 0: {below_zero:.4f}%  above 1: {above_one:.4f}%')

    return np.clip(X_syn, -0.25, 1.1).astype(np.float32)


# =============================================================================
# Main
# =============================================================================

def main():
    print(f'Device: {DEVICE}')

    for domain in DOMAINS:
        os.makedirs(domain, exist_ok=True)

        for budget in BUDGETS:
            print(f'\nDomain: {domain}  |  Budget: {budget}')
            cfg = CONFIGS[budget]

            # Load data with imbalance applied
            X_train, y_train, X_val, y_val = load_data(domain, budget)
            print(f'Train: {X_train.shape}  Val: {X_val.shape}')

            # Compute residuals
            class_means  = compute_class_means(X_train, y_train)
            residuals_tr = compute_residuals(X_train, y_train, class_means)
            residuals_vl = compute_residuals(X_val,   y_val,   class_means)
            scaler       = ResidualScaler().fit(residuals_tr)
            R_tr         = scaler.transform(residuals_tr)
            R_vl         = scaler.transform(residuals_vl)

            # Build and train
            torch.manual_seed(SEED)
            model = build_glow(cfg)
            print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
            model = train_glow(model, R_tr, y_train, R_vl, y_val, cfg)

            # Save weights
            weight_file = f'{domain}/Glow_imbalanced_n{budget}_weights.pt'
            torch.save(model.state_dict(), weight_file)
            print(f'Weights saved: {weight_file}')

            # Compute per-class generation counts so minority classes get enough
            # synthetic samples to reach target_at_max without replacement sampling
            majority_count   = 8 if budget == 10 else 20
            target_at_max    = majority_count + budget * 10
            real_counts      = [majority_count      if c < 10 else
                                (majority_count // 2 if c < 20 else
                                 majority_count // 4) for c in range(N_CLASSES)]
            n_per_class_list = [target_at_max - real_counts[c] for c in range(N_CLASSES)]

            raw_syn, syn_lbl = generate(model, n_per_class_list)
            raw_syn          = np.nan_to_num(raw_syn, nan=0.0, posinf=5.0, neginf=-5.0)
            X_syn            = reconstruct(raw_syn, syn_lbl, scaler, class_means)

            # Save outputs
            means_arr = np.array([class_means[c] for c in range(N_CLASSES)])
            np.save(f'{domain}/syn_Glow_imbalanced_residual_n{budget}_T10.npy', X_syn)
            np.save(f'{domain}/class_means_imbalanced_n{budget}.npy',           means_arr)

            # Labels shared with MAF -- only save if not already written
            lpath = f'{domain}/labels_imbalanced_n{budget}.npy'
            if not os.path.exists(lpath):
                np.save(lpath, syn_lbl.astype(np.int64))

            print(f'Synthetic data saved: {X_syn.shape}')
            print(f'Std check  -- real: {X_train.std():.4f}  synthetic: {X_syn.std():.4f}')

            del model
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
