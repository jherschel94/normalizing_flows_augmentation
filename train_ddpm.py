"""
DDPM (Denoising Diffusion Probabilistic Model) Training Pipeline
================================================================
Trains a conditional 1D DDPM on Raman spectral residuals and generates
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

Note: DDPM uses fixed epoch training with no validation set.
      MSE noise-prediction loss does not directly reflect sample quality,
      so early stopping is not appropriate here.

Output files
------------
    syn_DDPM_residual_n10_T10.npy   -- synthetic spectra  (n_classes * budget * 10, 1000)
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
T          = 250       # diffusion timesteps
N_EPOCHS   = 2000
BATCH_SIZE = 8
LR         = 2e-4
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(SEED)
np.random.seed(SEED)


# =============================================================================
# Diffusion schedule
# =============================================================================

def get_betas():
    """Linear beta schedule from 1e-4 to 0.02 over T timesteps."""
    return torch.linspace(1e-4, 0.02, T, device=DEVICE)


def get_alphas(betas):
    alphas     = 1.0 - betas
    alphas_bar = torch.cumprod(alphas, dim=0)
    return alphas, alphas_bar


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
# 1D U-Net architecture
# =============================================================================

class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal positional embedding for the diffusion timestep."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half  = self.dim // 2
        freqs = torch.exp(
            -torch.arange(half, device=t.device) *
            (torch.log(torch.tensor(10000.0)) / (half - 1))
        )
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock1D(nn.Module):
    """
    Residual convolutional block with additive time and class conditioning.
    Both the timestep embedding and class embedding are injected into the
    feature maps before the second convolution.
    """
    def __init__(self, channels, time_dim, class_dim):
        super().__init__()
        self.conv1   = nn.Conv1d(channels, channels, 3, padding=1)
        self.conv2   = nn.Conv1d(channels, channels, 3, padding=1)
        self.bn1     = nn.BatchNorm1d(channels)
        self.bn2     = nn.BatchNorm1d(channels)
        self.time_fc = nn.Linear(time_dim, channels)
        self.cls_fc  = nn.Linear(class_dim, channels)

    def forward(self, x, t_emb, c_emb):
        h = torch.relu(self.bn1(self.conv1(x)))
        h = h + self.time_fc(t_emb).unsqueeze(-1)
        h = h + self.cls_fc(c_emb).unsqueeze(-1)
        h = self.bn2(self.conv2(h))
        return torch.relu(x + h)


class UNet1D(nn.Module):
    """
    1D U-Net denoising network with skip connections.
    - Encoder:     two strided conv downsampling stages (1000 -> 500 -> 250)
    - Bottleneck:  one residual block at the lowest resolution
    - Decoder:     two transposed conv upsampling stages with encoder skip connections
    - Conditioning: sinusoidal time embedding (128-dim) + class embedding (64-dim)
      added to every residual block.
    """
    def __init__(self):
        super().__init__()
        time_dim  = 128
        class_dim = 64
        ch        = 64

        self.time_emb  = SinusoidalTimeEmbedding(time_dim)
        self.class_emb = nn.Embedding(N_CLASSES, class_dim)

        self.input_conv = nn.Conv1d(1, ch, 3, padding=1)

        # Encoder
        self.enc1  = ResBlock1D(ch,     time_dim, class_dim)
        self.down1 = nn.Conv1d(ch, ch * 2, 3, stride=2, padding=1)
        self.enc2  = ResBlock1D(ch * 2, time_dim, class_dim)
        self.down2 = nn.Conv1d(ch * 2, ch * 4, 3, stride=2, padding=1)

        # Bottleneck
        self.mid = ResBlock1D(ch * 4, time_dim, class_dim)

        # Decoder (skip connections concatenate encoder features)
        self.up2  = nn.ConvTranspose1d(ch * 4, ch * 2, 4, stride=2, padding=1)
        self.dec2 = ResBlock1D(ch * 4, time_dim, class_dim)  # ch*4 because of skip
        self.up1  = nn.ConvTranspose1d(ch * 4, ch, 4, stride=2, padding=1)
        self.dec1 = ResBlock1D(ch * 2, time_dim, class_dim)  # ch*2 because of skip

        self.output_conv = nn.Conv1d(ch * 2, 1, 1)

    def forward(self, x, t, labels):
        t_emb = self.time_emb(t)
        c_emb = self.class_emb(labels)

        x  = self.input_conv(x)
        e1 = self.enc1(x,  t_emb, c_emb)
        e2 = self.enc2(self.down1(e1), t_emb, c_emb)
        m  = self.mid(self.down2(e2),  t_emb, c_emb)

        d2 = self.dec2(torch.cat([self.up2(m),  e2], dim=1), t_emb, c_emb)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), t_emb, c_emb)

        return self.output_conv(d1)


# =============================================================================
# Forward diffusion
# =============================================================================

def q_sample(x0, t, alphas_bar, noise=None):
    """Sample noisy version of x0 at timestep t using the closed-form expression."""
    if noise is None:
        noise = torch.randn_like(x0)
    ab = alphas_bar[t].view(-1, 1, 1)
    return torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise, noise


# =============================================================================
# Training
# =============================================================================

def train_ddpm(residuals, labels):
    """
    Fixed-epoch DDPM training. At each step a random timestep is sampled,
    the residual is corrupted to that timestep, and the U-Net predicts
    the added noise (standard noise-prediction parameterisation).
    """
    model      = UNet1D().to(DEVICE)
    opt        = optim.Adam(model.parameters(), lr=LR)
    crit       = nn.MSELoss()
    betas      = get_betas()
    _, alphas_bar = get_alphas(betas)

    res_t   = torch.tensor(residuals[:, None, :], dtype=torch.float32).to(DEVICE)
    label_t = torch.tensor(labels,                dtype=torch.long).to(DEVICE)
    N       = res_t.size(0)

    for epoch in range(N_EPOCHS):
        perm    = torch.randperm(N)
        res_t   = res_t[perm]
        label_t = label_t[perm]

        epoch_loss = 0.0
        for i in range(0, N, BATCH_SIZE):
            x0  = res_t[i:i + BATCH_SIZE]
            lbl = label_t[i:i + BATCH_SIZE]
            bs  = x0.size(0)

            t             = torch.randint(0, T, (bs,), device=DEVICE)
            xt, noise     = q_sample(x0, t, alphas_bar)
            pred_noise    = model(xt, t, lbl)
            loss          = crit(pred_noise, noise)

            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 500 == 0:
            print(f'  Epoch {epoch+1}/{N_EPOCHS}  loss={epoch_loss:.4f}')

    return model


# =============================================================================
# Sampling (reverse diffusion)
# =============================================================================

def sample(model, class_means, res_scale, n_per_class):
    """
    DDPM reverse diffusion sampling from pure Gaussian noise.
    Gaussian noise is added at every step except t=0.
    """
    model.eval()
    betas              = get_betas()
    alphas, alphas_bar = get_alphas(betas)
    all_spectra, all_labels = [], []

    with torch.no_grad():
        for c in range(N_CLASSES):
            xt  = torch.randn(n_per_class, 1, SPEC_DIM, device=DEVICE)
            lbl = torch.full((n_per_class,), c, dtype=torch.long, device=DEVICE)

            for t_step in reversed(range(T)):
                t_batch    = torch.full((n_per_class,), t_step, dtype=torch.long, device=DEVICE)
                pred_noise = model(xt, t_batch, lbl)

                a_t  = alphas[t_step].view(1, 1, 1)
                ab_t = alphas_bar[t_step].view(1, 1, 1)
                b_t  = betas[t_step].view(1, 1, 1)

                coef = (1.0 - a_t) / torch.sqrt(1.0 - ab_t)
                mean = (1.0 / torch.sqrt(a_t)) * (xt - coef * pred_noise)
                xt   = mean + torch.sqrt(b_t) * torch.randn_like(xt) if t_step > 0 else mean

            res  = xt.squeeze(1).cpu().numpy() * res_scale
            spec = res + class_means[c]
            all_spectra.append(spec)
            all_labels.append(np.full(n_per_class, c))

    X_syn = np.vstack(all_spectra).astype(np.float32)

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

    # Compute residuals and normalise by max absolute value
    # so the residuals roughly span [-1, 1] -- a stable range for the U-Net
    class_means = compute_class_means(X_train, y_train)
    residuals   = compute_residuals(X_train, y_train, class_means)
    res_scale   = float(np.abs(residuals).max())
    residuals   = residuals / res_scale if res_scale > 0 else residuals

    # Train
    model = train_ddpm(residuals, y_train)

    # Save model weights
    weight_file = f'DDPM_{DOMAIN}_n{BUDGET}_weights.pt'
    torch.save(model.state_dict(), weight_file)
    print(f'Weights saved: {weight_file}')

    # Generate synthetic spectra  (10x the budget per class)
    n_per_class    = BUDGET * 10
    X_syn, syn_lbl = sample(model, class_means, res_scale, n_per_class)

    # Save outputs
    means_arr = np.array([class_means[c] for c in range(N_CLASSES)])
    np.save(f'syn_DDPM_residual_n{BUDGET}_T10.npy', X_syn)
    np.save(f'labels_n{BUDGET}.npy',                syn_lbl)
    np.save(f'class_means_n{BUDGET}.npy',           means_arr)

    print(f'Synthetic data saved: {X_syn.shape}')
    print(f'Std check  -- real: {X_train.std():.4f}  synthetic: {X_syn.std():.4f}')


if __name__ == '__main__':
    main()
