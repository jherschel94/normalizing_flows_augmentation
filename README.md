# Normalizing-Flow Augmentation for Bacterial Raman Spectra

Code for the paper "Synthetic Data Generation for Bacterial Raman Spectroscopy Using Advanced Normalizing Flow Models" (University of Koblenz).

It trains generative models (RealNVP-AN, MAF, NSF, WGAN-GP, DDPM) on spectra residuals, creates synthetic spectra, and tests whether they improve a SANet classifier on the 30-isolate Bacteria-ID dataset (Ho et al., 2019).

Note: `Glow` in the file names is the model called **RealNVP-AN** in the paper.

## Files

| File | What it does |
|---|---|
| `Preprocessing.ipynb` | Smooths spectra, splits data, creates train/validation index files |
| `train_glow.py`, `train_maf.py`, `train_nsf.py`, `train_wgan.py`, `train_ddpm.py` | Train one generative model and create synthetic spectra |
| `train_cnn.py` | Train SANet with and without synthetic spectra |
| `train_glow_imbalanced.py`, `train_maf_imbalanced.py` | Same as above for the 4:2:1 class-imbalance setting |
| `train_sanet_imbalanced.py` | Train and evaluate SANet under class imbalance |

## Requirements

```
pip install torch nflows numpy scipy scikit-learn pandas matplotlib openpyxl jupyter
```

Experiments were run on a dual NVIDIA T4 GPU.

## How to run

1. **Data:** download the Bacteria-ID dataset (Ho et al., 2019). Put `X_reference.npy`, `y_reference.npy`, `X_finetune.npy`, `y_finetune.npy`, `X_test.npy` and `y_test.npy` in one folder.
2. **Preprocessing:** open `Preprocessing.ipynb`, set `raw_dir` and `out_dir`, and run all cells.
3. **Generate synthetic spectra:** in a `train_*.py` generator script, set `DOMAIN` (`'reference'` or `'finetune'`) and `BUDGET` (10, 25 or 50) at the top, then run it, e.g. `python train_maf.py`.
4. **Classify:** in `train_cnn.py`, set `DOMAIN`, `BUDGET`, `SYNTHETIC_MODEL` and `AUG_RATIO` (1, 5 or 10), then run `python train_cnn.py`. Results are saved to `cnn_results.csv`.
5. **Class imbalance:** run `train_maf_imbalanced.py` and `train_glow_imbalanced.py`, then `train_sanet_imbalanced.py`. Results are saved to `results_gen_test.xlsx` and `results_ref_test.xlsx`.

## Things to know

- All scripts read and write files in the working folder. Copy the preprocessing outputs there, and **run one domain at a time**: copy that domain's `train_idx_n*.npy` and `val_idx_n*.npy` (from `reference_realdata/` or `finetune_realdata/`) next to the scripts. For the imbalanced scripts, also set `DOMAINS` to that one domain.
- Do not copy `labels_n*.npy` from the preprocessing folders. The generator scripts use the same file name for synthetic labels.
- Output file names do not contain the domain, so rename or move the outputs before running the other domain.
- `Gen_Acc` in the results is accuracy on the evaluation set `X_test`, and `Ref_Acc` is accuracy on the reference test set.
