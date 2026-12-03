"""
NSF (Neural Spline Flow) Training Pipeline
==========================================
Trains a conditional Neural Spline Flow using piecewise rational quadratic
coupling transforms on Raman spectral residuals and generates synthetic spectra.

Required input files
--------------------
Reference domain:
    X_ref_train_smooth.npy   -- preprocessed reference spectra  (15000, 1000)
    y_ref_train_500.npy      -- reference labels                (15000,)
    train_idx_n10.npy        -- training indices for budget 10
    val_idx_n10.npy          -- validation indices for budget 10

Finetune domain:
    X_finetune_smooth.npy    -- preprocessed finetune spectra   (3000, 1000)
    y_finetune.npy           -- finetune labels                 (3000,)
    train_idx_n10.npy        -- training indices for budget 10
    val_idx_n10.npy          -- validation indices for budget 10

Output files
------------
    syn_NSF_residual_n10_T10.npy   -- synthetic spectra  (n_classes * budget * 10, 1000)
    labels_n10.npy                 -- synthetic labels
    class_means_n10.npy            -- per-class mean spectra used for reconstruction

Install dependencies
--------------------
    pip install torch nflows numpy
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from nflows.flows import Flow
from nflows.distributions import StandardNormal
from nflows.transforms import (
    PiecewiseRationalQuadraticCouplingTransform,
    CompositeTransform,
    RandomPermutation,
)
from nflows.nn.nets import ResidualNet


# CONFIGURATION  --  change these two lines to switch domain or budget

DOMAIN = 'reference'   # 'reference' or 'finetune'
BUDGET = 10            # 10, 25, 50, or 100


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
    10:  dict(n_transforms=2, hidden=32,  bins=4,  n_blocks=2, epochs=400, lr=0.0003, batch=16, patience=50),
    25:  dict(n_transforms=3, hidden=64,  bins=6,  n_blocks=2, epochs=500, lr=0.0005, batch=32, patience=60),
    50:  dict(n_transforms=4, hidden=64,  bins=8,  n_blocks=2, epochs=600, lr=0.0003, batch=64, patience=70),
    100: dict(n_transforms=4, hidden=64,  bins=8,  n_blocks=2, epochs=600, lr=0.0003, batch=64, patience=70),
}


# =============================================================================
# Data helpers
# =============================================================================

def load_data():
    """
    Load spectra and index files based on DOMAIN and BUDGET.
    Update the file names below to match your directory structure.
    """
    if DOMAIN == 'reference':
        # -- reference domain files --
        X_full = np.load('X_ref_train_smooth.npy').astype(np.float32)
        y_full = np.load('y_ref_train_500.npy').astype(np.int64)
    else:
        # -- finetune domain files --
        X_full = np.load('X_finetune_smooth.npy').astype(np.float32)
        y_full = np.load('y_finetune.npy').astype(np.int64)

    train_idx = np.load(f'train_idx_n{BUDGET}.npy')
    val_idx   = np.load(f'val_idx_n{BUDGET}.npy')

    X_train, y_train = X_full[train_idx], y_full[train_idx]
    X_val,   y_val   = X_full[val_idx],   y_full[val_idx]
    return X_train, y_train, X_val, y_val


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
# NSF architecture
# =============================================================================

def build_nsf(cfg):
    """
    Build a Neural Spline Flow with piecewise rational quadratic coupling
    transforms. Features are split with alternating binary masks and a
    ResidualNet coupling network that receives the class one-hot as context.
    tail_bound=5.0 ensures the spline covers the normalised residual range.
    """
    transforms = []

    for i in range(cfg['n_transforms']):
        # Alternating mask: even transforms pass first half, odd pass second half
        mask = torch.zeros(SPEC_DIM)
        if i % 2 == 0:
            mask[::2] = 1
        else:
            mask[1::2] = 1

        def make_resnet(in_f, out_f, h=cfg['hidden'], nb=cfg['n_blocks']):
            return ResidualNet(
                in_features=in_f,
                out_features=out_f,
                hidden_features=h,
                context_features=N_CLASSES,
                num_blocks=nb,
                dropout_probability=0.1,
                use_batch_norm=False,
            )

        transforms.append(
            PiecewiseRationalQuadraticCouplingTransform(
                mask=mask,
                transform_net_create_fn=make_resnet,
                num_bins=cfg['bins'],
                tails='linear',
                tail_bound=5.0,
            )
        )
        transforms.append(RandomPermutation(features=SPEC_DIM))

    return Flow(
        transform=CompositeTransform(transforms),
        distribution=StandardNormal(shape=[SPEC_DIM]),
    ).to(DEVICE)


# =============================================================================
# Training
# =============================================================================

def train_nsf(model, X_tr, y_tr, X_vl, y_vl, cfg):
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
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
def generate(model, n_per_class, batch_size=512):
    """Sample residuals from the trained flow for every class."""
    labels = np.repeat(np.arange(N_CLASSES), n_per_class)
    chunks = []
    for start in range(0, len(labels), batch_size):
        batch_labels = labels[start:start + batch_size]
        cond  = one_hot(batch_labels)
        noise = torch.randn(len(batch_labels), SPEC_DIM, device=DEVICE) * TEMP
        samples, _ = model._transform.inverse(noise, context=cond)
        chunks.append(samples.cpu().numpy())
        torch.cuda.empty_cache()
    return np.concatenate(chunks, axis=0).astype(np.float32), labels


def reconstruct(raw, syn_labels, scaler, class_means):
    """Inverse-scale residuals, add class mean, clip to valid range."""
    r     = scaler.inverse(raw)
    X_syn = np.stack([r[i] + class_means[c] for i, c in enumerate(syn_labels)])

    total       = X_syn.size
    below_zero  = (X_syn < 0).sum() / total * 100
    above_one   = (X_syn > 1).sum() / total * 100
    print(f'  Clip diagnostic -- below 0: {below_zero:.4f}%  above 1: {above_one:.4f}%')

    return np.clip(X_syn, -0.25, 1.1).astype(np.float32)


# =============================================================================
# Main
# =============================================================================

def main():
    print(f'Device: {DEVICE}')
    print(f'Domain: {DOMAIN}  |  Budget: {BUDGET}')

    cfg = CONFIGS[BUDGET]

    # Load data
    X_train, y_train, X_val, y_val = load_data()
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
    model = build_nsf(cfg)
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    model = train_nsf(model, R_tr, y_train, R_vl, y_val, cfg)

    # Save weights
    weight_file = f'NSF_{DOMAIN}_n{BUDGET}_weights.pt'
    torch.save(model.state_dict(), weight_file)
    print(f'Weights saved: {weight_file}')

    # Generate synthetic spectra  (10x the budget per class)
    n_per_class      = BUDGET * 10
    raw_syn, syn_lbl = generate(model, n_per_class)
    raw_syn          = np.nan_to_num(raw_syn, nan=0.0, posinf=5.0, neginf=-5.0)
    X_syn            = reconstruct(raw_syn, syn_lbl, scaler, class_means)

    # Save outputs
    means_arr = np.array([class_means[c] for c in range(N_CLASSES)])
    np.save(f'syn_NSF_residual_n{BUDGET}_T10.npy', X_syn)
    np.save(f'labels_n{BUDGET}.npy',               syn_lbl.astype(np.int64))
    np.save(f'class_means_n{BUDGET}.npy',          means_arr)

    print(f'Synthetic data saved: {X_syn.shape}')
    print(f'Std check  -- real: {X_train.std():.4f}  synthetic: {X_syn.std():.4f}')


if __name__ == '__main__':
    main()
