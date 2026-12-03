"""
WGAN-GP (Wasserstein GAN with Gradient Penalty) Training Pipeline
=================================================================
Trains a conditional WGAN-GP on Raman spectral residuals and generates
synthetic spectra for data augmentation.

Required input files
--------------------
Reference domain:
    X_ref_train_smooth.npy   -- preprocessed reference spectra  (15000, 1000)
    y_ref_train_500.npy      -- reference labels                (15000,)
    train_idx_n10.npy        -- training indices for budget 10

Finetune domain:
    X_finetune_smooth.npy    -- preprocessed finetune spectra   (3000, 1000)
    y_finetune.npy           -- finetune labels                 (3000,)
    train_idx_n10.npy        -- training indices for budget 10

Note: WGAN-GP uses fixed epoch training with no validation set.
      Critic loss does not reliably indicate generation quality,
      so early stopping is not used.

Output files
------------
    syn_WGAN_residual_n10_T10.npy   -- synthetic spectra  (n_classes * budget * 10, 1000)
    labels_n10.npy                  -- synthetic labels
    class_means_n10.npy             -- per-class mean spectra used for reconstruction

Install dependencies
--------------------
    pip install torch numpy
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# =============================================================================
# CONFIGURATION  --  change these two lines to switch domain or budget
# =============================================================================
DOMAIN = 'reference'   # 'reference' or 'finetune'
BUDGET = 10            # 10, 25, or 50
# =============================================================================

# Fixed settings
N_CLASSES  = 30
SPEC_DIM   = 1000
SEED       = 42
LATENT_DIM = 128
N_EPOCHS   = 2000
N_CRITIC   = 5        # critic updates per generator update (standard WGAN-GP)
GP_LAMBDA  = 10       # gradient penalty coefficient
BATCH_SIZE = 8
LR         = 1e-4
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(SEED)
np.random.seed(SEED)


# =============================================================================
# Data helpers
# =============================================================================

def load_data():
    """
    Load spectra and training index file based on DOMAIN and BUDGET.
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
    return X_full[train_idx], y_full[train_idx]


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


# =============================================================================
# WGAN-GP architecture
# =============================================================================

class Generator(nn.Module):
    """
    Fully connected generator.
    Input:  latent noise z (128-dim) + class embedding (32-dim)
    Output: normalised residual (1000-dim), bounded to [-1, 1] by Tanh
    """
    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(N_CLASSES, 32)
        self.net = nn.Sequential(
            nn.Linear(LATENT_DIM + 32, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 512),             nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),            nn.LeakyReLU(0.2),
            nn.Linear(1024, SPEC_DIM),       nn.Tanh(),
        )

    def forward(self, z, labels):
        return self.net(torch.cat([z, self.label_emb(labels)], dim=1))


class Critic(nn.Module):
    """
    Fully connected critic (no sigmoid -- outputs raw Wasserstein estimate).
    Input:  spectrum (1000-dim) + class embedding (32-dim)
    """
    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(N_CLASSES, 32)
        self.net = nn.Sequential(
            nn.Linear(SPEC_DIM + 32, 1024), nn.LeakyReLU(0.2),
            nn.Linear(1024, 512),           nn.LeakyReLU(0.2),
            nn.Linear(512, 256),            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x, labels):
        return self.net(torch.cat([x, self.label_emb(labels)], dim=1))


def gradient_penalty(critic, real, fake, labels):
    """WGAN-GP gradient penalty enforcing Lipschitz constraint."""
    alpha        = torch.rand(real.size(0), 1, device=DEVICE)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    critic_out   = critic(interpolated, labels)
    gradients    = torch.autograd.grad(
        outputs=critic_out, inputs=interpolated,
        grad_outputs=torch.ones_like(critic_out),
        create_graph=True, retain_graph=True,
    )[0]
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()


# =============================================================================
# Training
# =============================================================================

def train_wgan(residuals, labels):
    """
    Fixed-epoch WGAN-GP training. The critic is updated N_CRITIC times
    per generator step. Adam with betas=(0.0, 0.9) is used as recommended
    in the original WGAN-GP paper.
    """
    G     = Generator().to(DEVICE)
    C     = Critic().to(DEVICE)
    opt_G = optim.Adam(G.parameters(), lr=LR, betas=(0.0, 0.9))
    opt_C = optim.Adam(C.parameters(), lr=LR, betas=(0.0, 0.9))

    res_t   = torch.tensor(residuals, dtype=torch.float32).to(DEVICE)
    label_t = torch.tensor(labels,    dtype=torch.long).to(DEVICE)
    N       = res_t.size(0)
    batches = 0

    for epoch in range(N_EPOCHS):
        perm    = torch.randperm(N)
        res_t   = res_t[perm]
        label_t = label_t[perm]

        for i in range(0, N, BATCH_SIZE):
            real = res_t[i:i + BATCH_SIZE]
            lbl  = label_t[i:i + BATCH_SIZE]
            bs   = real.size(0)

            # --- Critic update ---
            z    = torch.randn(bs, LATENT_DIM, device=DEVICE)
            fake = G(z, lbl).detach()
            gp   = gradient_penalty(C, real, fake, lbl)
            loss_C = -(C(real, lbl).mean() - C(fake, lbl).mean()) + GP_LAMBDA * gp
            opt_C.zero_grad()
            loss_C.backward()
            opt_C.step()

            # --- Generator update (every N_CRITIC critic steps) ---
            if batches % N_CRITIC == 0:
                z      = torch.randn(bs, LATENT_DIM, device=DEVICE)
                loss_G = -C(G(z, lbl), lbl).mean()
                opt_G.zero_grad()
                loss_G.backward()
                opt_G.step()

            batches += 1

        if (epoch + 1) % 500 == 0:
            print(f'  Epoch {epoch+1}/{N_EPOCHS}'
                  f'  loss_C={loss_C.item():.4f}'
                  f'  loss_G={loss_G.item():.4f}')

    return G


# =============================================================================
# Generation
# =============================================================================

def generate(G, class_means, res_scale, n_per_class):
    """Generate synthetic spectra for all 30 classes."""
    G.eval()
    spectra, all_labels = [], []
    with torch.no_grad():
        for c in range(N_CLASSES):
            z   = torch.randn(n_per_class, LATENT_DIM, device=DEVICE)
            lbl = torch.full((n_per_class,), c, dtype=torch.long, device=DEVICE)
            # Generator outputs in [-1, 1]; inverse-scale then add class mean
            res  = G(z, lbl).cpu().numpy() * res_scale
            spec = res + class_means[c]
            spectra.append(spec)
            all_labels.append(np.full(n_per_class, c))

    X_syn = np.vstack(spectra).astype(np.float32)

    total      = X_syn.size
    below_zero = (X_syn < 0).sum() / total * 100
    above_one  = (X_syn > 1).sum() / total * 100
    print(f'  Clip diagnostic -- below 0: {below_zero:.4f}%  above 1: {above_one:.4f}%')

    return np.clip(X_syn, -0.25, 1.1).astype(np.float32), np.concatenate(all_labels).astype(np.int64)


# =============================================================================
# Main
# =============================================================================

def main():
    print(f'Device: {DEVICE}')
    print(f'Domain: {DOMAIN}  |  Budget: {BUDGET}')

    # Load data
    X_train, y_train = load_data()
    print(f'Train: {X_train.shape}')

    # Compute residuals and normalise to [-1, 1] to match Generator Tanh output
    class_means = compute_class_means(X_train, y_train)
    residuals   = compute_residuals(X_train, y_train, class_means)
    res_scale   = float(np.abs(residuals).max())
    residuals   = residuals / res_scale if res_scale > 0 else residuals

    # Train
    G = train_wgan(residuals, y_train)

    # Save generator weights
    weight_file = f'WGAN_{DOMAIN}_n{BUDGET}_weights.pt'
    torch.save(G.state_dict(), weight_file)
    print(f'Weights saved: {weight_file}')

    # Generate synthetic spectra  (10x the budget per class)
    n_per_class      = BUDGET * 10
    X_syn, syn_lbl   = generate(G, class_means, res_scale, n_per_class)

    # Save outputs
    means_arr = np.array([class_means[c] for c in range(N_CLASSES)])
    np.save(f'syn_WGAN_residual_n{BUDGET}_T10.npy', X_syn)
    np.save(f'labels_n{BUDGET}.npy',                syn_lbl)
    np.save(f'class_means_n{BUDGET}.npy',           means_arr)

    print(f'Synthetic data saved: {X_syn.shape}')
    print(f'Std check  -- real: {X_train.std():.4f}  synthetic: {X_syn.std():.4f}')


if __name__ == '__main__':
    main()
