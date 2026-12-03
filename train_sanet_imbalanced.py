"""
SANet Classifier Training and Evaluation -- Imbalanced Setting
==============================================================
Trains SANet on real + synthetic data under a 4:2:1 class imbalance
and evaluates on two held-out test sets (gen and ref).

Augmentation methods
--------------------
    Baseline:     original imbalanced data unchanged
    Oversampling: duplicate real minority samples with replacement
    MAF / Glow:   fill each class from NF pool without replacement;
                  pools are pre-sized so replacement is never needed

Output files
------------
    results_gen_test.xlsx   -- accuracy, F1, group accuracy on X_test
    results_ref_test.xlsx   -- accuracy, F1, group accuracy on X_ref_test
    confusion_matrices/     -- per-seed CM images for every condition

Install dependencies
--------------------
    pip install torch numpy pandas matplotlib scikit-learn openpyxl
"""

import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# =============================================================================
# CONFIGURATION  --  edit DOMAINS, BUDGETS, and SEEDS to select which runs
# =============================================================================
DOMAINS = ['reference', 'finetune']
BUDGETS = [10, 25]
SEEDS   = [0, 1, 2]
# =============================================================================

# Fixed settings
NUM_CLASSES = 30
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Class group boundaries for CM visualisation
MAJ_END = 10   # classes 0-9
MED_END = 20   # classes 10-19
# classes 20-29 = minority


# =============================================================================
# Data helpers
# =============================================================================

def load_data(domain, budget):
    """
    Load spectra, index files, and synthetic pools for the given domain and budget.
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

    train_idx    = create_imbalanced_idx(raw_train_idx, y_full, budget)
    X_tr, y_tr   = X_full[train_idx], y_full[train_idx]
    X_vl, y_vl   = X_full[val_idx],   y_full[val_idx]
    return X_tr, y_tr, X_vl, y_vl


def load_test_sets():
    """Load held-out test sets. Update file names to match your directory structure."""
    gen_x = np.load('X_test_smooth.npy').astype(np.float32)
    gen_y = np.load('y_test.npy').astype(np.int64)
    ref_x = np.load('X_ref_test_smooth.npy').astype(np.float32)
    ref_y = np.load('y_ref_test_1500.npy').astype(np.int64)
    return gen_x, gen_y, ref_x, ref_y


def load_syn(domain, budget, nf_model):
    """Load pre-generated synthetic pool for a given domain, budget, and NF model."""
    xp = f'{domain}/syn_{nf_model}_imbalanced_residual_n{budget}_T10.npy'
    yp = f'{domain}/labels_imbalanced_n{budget}.npy'
    if os.path.exists(xp) and os.path.exists(yp):
        return np.load(xp).astype(np.float32), np.load(yp).astype(np.int64)
    print(f'  WARNING: missing {xp}')
    return None, None


def create_imbalanced_idx(original_idx, y_full, budget):
    """
    Subsample balanced training indices to create a 4:2:1 class imbalance.
    Validation indices are not modified and remain balanced.
    """
    y_train = y_full[original_idx]
    new_idx = []
    for c in range(NUM_CLASSES):
        global_idx = original_idx[np.where(y_train == c)[0]]
        if budget == 10:
            keep = 8 if c < 10 else (4 if c < 20 else 2)
        else:
            keep = 20 if c < 10 else (10 if c < 20 else 5)
        new_idx.extend(global_idx[:keep])
    return np.array(new_idx, dtype=np.int64)


def build_augmented_set(aug, ratio, budget, X_tr, y_tr,
                        syn_x_maf, syn_y_maf,
                        syn_x_glow, syn_y_glow,
                        rng_seed):
    """
    Build a perfectly class-balanced training set.

    target_total = majority_count + budget * ratio
    Every class reaches exactly target_total after augmentation.

    Baseline:     original imbalanced data unchanged.
    Oversampling: duplicate real minority samples with replacement (ratio=1 only).
    MAF / Glow:   fill from NF pool without replacement.
                  Pools are pre-sized so replacement is never needed.

    An assertion verifies exact balance after construction.
    """
    np.random.seed(rng_seed)

    majority_count = 8 if budget == 10 else 20

    if aug == 'Baseline':
        return X_tr.copy(), y_tr.copy()

    target_total = majority_count + budget * ratio
    syn_x, syn_y = (syn_x_maf,  syn_y_maf)  if aug == 'MAF'  else \
                   (syn_x_glow, syn_y_glow)  if aug == 'Glow' else \
                   (None, None)

    x_parts, y_parts = [], []

    for c in range(NUM_CLASSES):
        mask_c  = y_tr == c
        real_xc = X_tr[mask_c]
        real_yc = y_tr[mask_c]
        x_parts.append(real_xc)
        y_parts.append(real_yc)

        needed = target_total - len(real_xc)
        if needed <= 0:
            continue

        if aug == 'Oversampling':
            chosen = np.random.choice(len(real_xc), size=needed, replace=True)
            x_parts.append(real_xc[chosen])
            y_parts.append(real_yc[chosen])
        else:
            pool_idx = np.where(syn_y == c)[0]
            # Pool is pre-sized to always cover ratio=10 without replacement.
            # If this assertion fails, re-run the NF pipeline.
            assert len(pool_idx) >= needed, (
                f'Pool too small for class {c}: need {needed}, '
                f'have {len(pool_idx)}. Re-run NF training pipeline.')
            chosen = np.random.choice(pool_idx, size=needed, replace=False)
            x_parts.append(syn_x[chosen])
            y_parts.append(syn_y[chosen])

    X_final = np.concatenate(x_parts)
    y_final = np.concatenate(y_parts)

    counts = np.array([(y_final == c).sum() for c in range(NUM_CLASSES)])
    assert counts.min() == counts.max() == target_total, \
        f'Balance failed: min={counts.min()} max={counts.max()} target={target_total}'

    return X_final, y_final


# =============================================================================
# SANet architecture
# =============================================================================

class MultiScaleBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        assert out_c % 6 == 0
        mid_c = out_c // 6
        self.branch1 = nn.Sequential(nn.Conv1d(in_c, mid_c,  3, padding=1, bias=False), nn.BatchNorm1d(mid_c), nn.ReLU(inplace=True))
        self.branch2 = nn.Sequential(nn.Conv1d(in_c, mid_c,  5, padding=2, bias=False), nn.BatchNorm1d(mid_c), nn.ReLU(inplace=True))
        self.branch3 = nn.Sequential(nn.Conv1d(in_c, mid_c,  7, padding=3, bias=False), nn.BatchNorm1d(mid_c), nn.ReLU(inplace=True))
        self.branch4 = nn.Sequential(nn.Conv1d(in_c, mid_c,  9, padding=4, bias=False), nn.BatchNorm1d(mid_c), nn.ReLU(inplace=True))
        self.branch5 = nn.Sequential(nn.Conv1d(in_c, mid_c, 11, padding=5, bias=False), nn.BatchNorm1d(mid_c), nn.ReLU(inplace=True))
        self.branch6 = nn.Sequential(nn.Conv1d(in_c, mid_c, 13, padding=6, bias=False), nn.BatchNorm1d(mid_c), nn.ReLU(inplace=True))
        reduction = max(1, out_c // 16)
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(out_c, reduction, bias=False), nn.ReLU(inplace=True),
            nn.Linear(reduction, out_c, bias=False), nn.Sigmoid())
        self.pw_conv    = nn.Sequential(nn.Conv1d(out_c, out_c, 1, bias=False), nn.BatchNorm1d(out_c))
        self.downsample = nn.MaxPool1d(stride, stride) if stride > 1 else nn.Identity()
        self.shortcut   = (nn.Sequential(nn.Conv1d(in_c, out_c, 1, bias=False), nn.BatchNorm1d(out_c))
                           if in_c != out_c else nn.Identity())

    def forward(self, x):
        identity = self.downsample(x)
        x        = self.downsample(x)
        out = torch.cat([self.branch1(x), self.branch2(x), self.branch3(x),
                         self.branch4(x), self.branch5(x), self.branch6(x)], dim=1)
        att = self.channel_attention(out).unsqueeze(2)
        return F.relu(self.pw_conv(out * att) + self.shortcut(identity))


class SANet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.stem   = nn.Sequential(
            nn.Conv1d(1, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.MaxPool1d(3, stride=2, padding=1))
        self.block1 = MultiScaleBlock( 64,  96, stride=1)
        self.block2 = MultiScaleBlock( 96, 192, stride=2)
        self.block3 = MultiScaleBlock(192, 288, stride=2)
        self.block4 = MultiScaleBlock(288, 384, stride=2)
        self.block5 = MultiScaleBlock(384, 384, stride=1)
        self.head   = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(384, num_classes))

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x); x = self.block2(x); x = self.block3(x)
        x = self.block4(x); x = self.block5(x)
        return self.head(x)


# =============================================================================
# Training
# =============================================================================

def train_model(model, X_train, y_train, X_val, y_val, seed, weight_path):
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr = torch.tensor(X_train).float().unsqueeze(1).to(DEVICE)
    ytr = torch.tensor(y_train).long().to(DEVICE)
    Xvl = torch.tensor(X_val).float().unsqueeze(1).to(DEVICE)
    yvl = torch.tensor(y_val).long().to(DEVICE)

    opt   = optim.Adam(model.parameters(), lr=0.001)
    crit  = nn.CrossEntropyLoss()
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=10)

    best_val = float('inf')
    best_w   = copy.deepcopy(model.state_dict())
    patience = 0

    for epoch in range(300):
        model.train()
        perm     = torch.randperm(Xtr.size(0))
        Xtr, ytr = Xtr[perm], ytr[perm]

        for i in range(0, Xtr.size(0), 16):
            xb, yb = Xtr[i:i+16], ytr[i:i+16]
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for i in range(0, Xvl.size(0), 256):
                xb, yb    = Xvl[i:i+256], yvl[i:i+256]
                val_loss += crit(model(xb), yb).item() * xb.size(0)
        val_loss /= Xvl.size(0)
        sched.step(val_loss)

        if val_loss + 1e-5 < best_val:
            best_val = val_loss
            best_w   = copy.deepcopy(model.state_dict())
            torch.save(best_w, weight_path)
            patience = 0
        else:
            patience += 1
            if patience >= 20:
                break

    model.load_state_dict(best_w)
    return model, epoch + 1


# =============================================================================
# Evaluation
# =============================================================================

def evaluate(model, X_test, y_test):
    """
    Returns overall accuracy, macro F1, weighted F1,
    group accuracy (majority / medium / minority),
    per-class accuracy for all 30 classes,
    and the full confusion matrix (raw counts, not averaged).
    """
    model.eval()
    Xt    = torch.tensor(X_test).float().unsqueeze(1).to(DEVICE)
    preds = []
    with torch.no_grad():
        for i in range(0, Xt.size(0), 256):
            _, p = torch.max(model(Xt[i:i+256]), 1)
            preds.extend(p.cpu().numpy())

    p_arr       = np.array(preds)
    acc         = accuracy_score(y_test, p_arr)
    f1_macro    = f1_score(y_test, p_arr, average='macro',    zero_division=0)
    f1_weighted = f1_score(y_test, p_arr, average='weighted', zero_division=0)
    cm          = confusion_matrix(y_test, p_arr, labels=np.arange(NUM_CLASSES))
    row_sums    = cm.sum(axis=1)
    per_class   = np.where(row_sums > 0, cm.diagonal() / row_sums, 0.0)

    return {
        'acc':          round(float(acc), 4),
        'f1_macro':     round(float(f1_macro), 4),
        'f1_weighted':  round(float(f1_weighted), 4),
        'majority_acc': round(float(per_class[:MAJ_END].mean()), 4),
        'medium_acc':   round(float(per_class[MAJ_END:MED_END].mean()), 4),
        'minority_acc': round(float(per_class[MED_END:].mean()), 4),
        'per_class':    per_class,
        'cm':           cm,
    }


# =============================================================================
# Results helpers
# =============================================================================

def save_cm_image(cm, title, filepath):
    """Save a 30x30 confusion matrix PNG with group boundaries and raw counts."""
    fig, ax = plt.subplots(figsize=(16, 14))

    row_s   = cm.sum(axis=1, keepdims=True)
    row_s   = np.where(row_s == 0, 1, row_s)
    cm_norm = cm.astype(float) / row_s

    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    thresh = cm_norm.max() / 2.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val = cm[i, j]
            if val > 0:
                colour = 'white' if cm_norm[i, j] > thresh else 'black'
                ax.text(j, i, str(val), ha='center', va='center',
                        fontsize=4, color=colour)

    for boundary in [MAJ_END - 0.5, MED_END - 0.5]:
        ax.axhline(boundary, color='red', linewidth=1.5, linestyle='--')
        ax.axvline(boundary, color='red', linewidth=1.5, linestyle='--')

    ticks  = np.arange(NUM_CLASSES)
    labels = [f'C{c:02d}' if c % 5 == 0 else '' for c in range(NUM_CLASSES)]
    ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel('Predicted class', fontsize=10)
    ax.set_ylabel('True class', fontsize=10)
    ax.set_title(title, fontsize=9, pad=10)

    patches = [
        mpatches.Patch(color='none', label='Majority: C00-C09'),
        mpatches.Patch(color='none', label='Medium:   C10-C19'),
        mpatches.Patch(color='none', label='Minority: C20-C29'),
    ]
    ax.legend(handles=patches, loc='upper right', fontsize=7,
              framealpha=0.8, bbox_to_anchor=(1.18, 1.0))

    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close(fig)


def make_agg(df):
    if df.empty:
        return df
    return (
        df.groupby(['Domain', 'Budget', 'Method', 'Ratio'])
          .agg(
              Mean_Acc          = ('Acc',          'mean'),
              Std_Acc           = ('Acc',          'std'),
              Mean_F1_Macro     = ('F1_Macro',     'mean'),
              Std_F1_Macro      = ('F1_Macro',     'std'),
              Mean_F1_Weighted  = ('F1_Weighted',  'mean'),
              Std_F1_Weighted   = ('F1_Weighted',  'std'),
              Mean_Majority_Acc = ('Majority_Acc', 'mean'),
              Std_Majority_Acc  = ('Majority_Acc', 'std'),
              Mean_Medium_Acc   = ('Medium_Acc',   'mean'),
              Std_Medium_Acc    = ('Medium_Acc',   'std'),
              Mean_Minority_Acc = ('Minority_Acc', 'mean'),
              Std_Minority_Acc  = ('Minority_Acc', 'std'),
              Mean_Epochs       = ('N_epochs',     'mean'),
          )
          .round(4)
          .reset_index()
    )


# =============================================================================
# Main
# =============================================================================

def main():
    torch.backends.cudnn.benchmark     = True
    torch.backends.cudnn.deterministic = False
    print(f'Device: {DEVICE}')

    os.makedirs('weights_imbalanced',    exist_ok=True)
    os.makedirs('confusion_matrices',    exist_ok=True)

    gen_x, gen_y, ref_x, ref_y = load_test_sets()

    gen_results,  ref_results  = [], []
    gen_perclass, ref_perclass = [], []

    for domain in DOMAINS:
        for budget in BUDGETS:
            print(f'\nDomain: {domain}  |  Budget: {budget}')

            X_tr, y_tr, X_vl, y_vl = load_data(domain, budget)
            syn_x_maf,  syn_y_maf  = load_syn(domain, budget, 'MAF')
            syn_x_glow, syn_y_glow = load_syn(domain, budget, 'Glow')

            for aug in ['Baseline', 'Oversampling', 'MAF', 'Glow']:
                if aug == 'MAF'  and syn_x_maf  is None: continue
                if aug == 'Glow' and syn_x_glow is None: continue

                ratios = [0] if aug == 'Baseline' else \
                         [1] if aug == 'Oversampling' else [1, 5, 10]

                for ratio in ratios:
                    for seed in SEEDS:
                        tag = f'{domain}_n{budget}_{aug}_r{ratio}_s{seed}'
                        print(f'  {tag}', end=' ... ', flush=True)

                        X_final, y_final = build_augmented_set(
                            aug, ratio, budget, X_tr, y_tr,
                            syn_x_maf, syn_y_maf,
                            syn_x_glow, syn_y_glow,
                            rng_seed=seed)

                        w_path      = f'weights_imbalanced/SANet_{tag}.pt'
                        model       = SANet().to(DEVICE)
                        model, n_ep = train_model(model, X_final, y_final, X_vl, y_vl, seed, w_path)

                        g = evaluate(model, gen_x, gen_y)
                        r = evaluate(model, ref_x, ref_y)
                        print(f'ep={n_ep}  gen_acc={g["acc"]:.4f}  '
                              f'gen_min={g["minority_acc"]:.4f}  gen_f1={g["f1_macro"]:.4f}')

                        # Save CM images -- one per seed per condition
                        for test_label, metrics in [('GenTest', g), ('RefTest', r)]:
                            cm_title = (f'{domain.capitalize()} | n={budget} | '
                                        f'{aug} r={ratio} | Seed={seed} | {test_label}\n'
                                        f'Acc={metrics["acc"]:.4f}  '
                                        f'F1={metrics["f1_macro"]:.4f}  '
                                        f'MinAcc={metrics["minority_acc"]:.4f}')
                            save_cm_image(metrics['cm'], cm_title,
                                          f'confusion_matrices/CM_{tag}_{test_label}.png')

                        # Collect results
                        base_info = {'Domain': domain, 'Budget':   budget,
                                     'Method': aug,    'Ratio':    ratio,
                                     'Seed':   seed,   'N_epochs': n_ep}

                        for results_list, perclass_list, metrics in [
                            (gen_results, gen_perclass, g),
                            (ref_results, ref_perclass, r),
                        ]:
                            row = dict(base_info)
                            row.update({'Acc':          metrics['acc'],
                                        'F1_Macro':     metrics['f1_macro'],
                                        'F1_Weighted':  metrics['f1_weighted'],
                                        'Majority_Acc': metrics['majority_acc'],
                                        'Medium_Acc':   metrics['medium_acc'],
                                        'Minority_Acc': metrics['minority_acc']})
                            results_list.append(row)

                            pc_row = dict(base_info)
                            for c in range(NUM_CLASSES):
                                grp = ('Maj' if c < MAJ_END else
                                       ('Med' if c < MED_END else 'Min'))
                                pc_row[f'C{c:02d}_{grp}'] = round(float(metrics['per_class'][c]), 4)
                            perclass_list.append(pc_row)

                        del model
                        torch.cuda.empty_cache()

    # Save results
    gen_df = pd.DataFrame(gen_results)
    ref_df = pd.DataFrame(ref_results)
    gen_pc = pd.DataFrame(gen_perclass)
    ref_pc = pd.DataFrame(ref_perclass)

    for save_path, raw_df, pc_df, label in [
        ('results_gen_test.xlsx', gen_df, gen_pc, 'Gen (X_test)'),
        ('results_ref_test.xlsx', ref_df, ref_pc, 'Ref (X_ref_test)'),
    ]:
        with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
            raw_df.to_excel(writer, sheet_name='Raw',          index=False)
            make_agg(raw_df).to_excel(writer, sheet_name='Averages',     index=False)
            pc_df.to_excel(writer,  sheet_name='PerClass_Acc', index=False)
        print(f'\nSaved {label}: {save_path}')

    n_images = len(os.listdir('confusion_matrices'))
    print(f'\nCM images saved to: confusion_matrices/  ({n_images} total)')


if __name__ == '__main__':
    main()
