"""
mutation_analysis_advanced.py
─────────────────────────────
Analyses the effect of amino-acid mutations on a quantitative phenotype
using one of three non-linear model families:

  • gp   – Gaussian Process regression (sklearn, RBF + noise kernel)
  • rf   – Random Forest / Gradient-Boosted Machine (sklearn RF or
           XGBoost/LightGBM if installed)
  • cnn  – 1-D Convolutional Neural Network over one-hot encoded sequences
           (PyTorch if installed, otherwise a numpy-based reference impl.)

All models output the same artefacts:
  • mutation_effects.csv   – per-mutation effect score + uncertainty (when
                             available) + SHAP-style importance
  • cv_results.csv         – cross-validation metrics
  • ideal_sequence.txt     – highest-scoring predicted sequence
  • plots (optional)       – effect bar chart, actual-vs-predicted, residuals

Usage examples
──────────────
  python mutation_analysis_advanced.py \\
      --model gp \\
      --file data.csv \\
      --fasta reference.fasta \\
      --seq-col sequence \\
      --perf-col fitness

  python mutation_analysis_advanced.py \\
      --model rf \\
      --file data.csv \\
      --fasta ref.fa \\
      --seq-col seq \\
      --perf-col score \\
      --n-estimators 500 \\
      --cv-folds 10 \\
      --output-dir results/

  python mutation_analysis_advanced.py \\
      --model cnn \\
      --file data.csv \\
      --fasta ref.fa \\
      --seq-col sequence \\
      --perf-col fitness \\
      --cnn-epochs 100 \\
      --cnn-lr 1e-3 \\
      --no-plots

  # Generate synthetic example data and quit
  python mutation_analysis_advanced.py --create-example
"""

# ── standard library ──────────────────────────────────────────────────────────
import argparse
import os
import sys
import warnings
import textwrap
from pathlib import Path

warnings.filterwarnings("ignore")

# ── third-party (always required) ─────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance

# ── optional heavy deps ────────────────────────────────────────────────────────
try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    import lightgbm as lgb
    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

# ── amino-acid alphabet (standard 20) ─────────────────────────────────────────
AA_ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")
AA_INDEX = {aa: i for i, aa in enumerate(AA_ALPHABET)}

# ══════════════════════════════════════════════════════════════════════════════
# FASTA parser
# ══════════════════════════════════════════════════════════════════════════════

def parse_fasta(path: str) -> tuple[str, str]:
    """Return (header, sequence) for the first record in a FASTA file."""
    header, seq_parts = None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    break          # stop after first record
                header = line[1:]
            else:
                seq_parts.append(line.upper())
    if not seq_parts:
        raise ValueError(f"No sequence found in FASTA file: {path}")
    return header or "", "".join(seq_parts)


# ══════════════════════════════════════════════════════════════════════════════
# Sequence encoding helpers
# ══════════════════════════════════════════════════════════════════════════════

def binary_mutation_matrix(sequences: list[str], reference: str) -> pd.DataFrame:
    """
    Build a binary indicator matrix (N × M) where each column is one
    observed mutation (e.g. 'A25G').  Value is 1 if that mutation is
    present in the sequence, 0 otherwise.
    """
    mutation_positions: set[tuple] = set()
    for seq in sequences:
        for pos, (ref_aa, seq_aa) in enumerate(zip(reference, seq)):
            if ref_aa != seq_aa:
                mutation_positions.add((pos, ref_aa, seq_aa))

    feature_names = sorted(mutation_positions)
    col_names = [f"{ref}{pos + 1}{mut}" for pos, ref, mut in feature_names]

    rows = []
    for seq in sequences:
        row = []
        for pos, ref_aa, mut_aa in feature_names:
            row.append(1 if (seq[pos] == mut_aa and reference[pos] == ref_aa) else 0)
        rows.append(row)

    return pd.DataFrame(rows, columns=col_names)


def one_hot_encode(sequences: list[str]) -> np.ndarray:
    """
    One-hot encode a list of equal-length amino-acid sequences.
    Returns array of shape (N, L, 20) where L is sequence length.
    Unknown amino acids are encoded as all-zeros.
    """
    L = len(sequences[0])
    N = len(sequences)
    X = np.zeros((N, L, 20), dtype=np.float32)
    for i, seq in enumerate(sequences):
        for j, aa in enumerate(seq):
            idx = AA_INDEX.get(aa, -1)
            if idx >= 0:
                X[i, j, idx] = 1.0
    return X


# ══════════════════════════════════════════════════════════════════════════════
# Effect extraction helpers (shared across models)
# ══════════════════════════════════════════════════════════════════════════════

def extract_effects_from_importance(
    importance: np.ndarray,
    columns: list[str],
    X_binary: pd.DataFrame,
    y: np.ndarray,
    model,
) -> pd.DataFrame:
    """
    Convert permutation / feature importance scores into signed mutation
    effects by correlating each mutation indicator with the residuals or
    directly using the linear direction from the data.
    """
    # Sign: positive correlation with phenotype → beneficial
    signs = np.array([np.sign(np.corrcoef(X_binary[col], y)[0, 1])
                      for col in columns])
    signed = importance * signs
    return pd.DataFrame({
        "Mutation": columns,
        "Effect": signed,
        "Importance": importance,
    }).sort_values("Effect", ascending=False).reset_index(drop=True)


def predict_ideal_sequence(
    reference: str,
    effects_df: pd.DataFrame,
    predict_fn,
    mutation_matrix: pd.DataFrame,
) -> dict:
    """
    Greedily apply all positively-scored mutations to the reference.
    Returns a dict with sequence, predicted performance, and gain.
    """
    positive = effects_df[effects_df["Effect"] > 0]
    ideal_seq = list(reference)
    applied = []

    for _, row in positive.iterrows():
        mut = row["Mutation"]          # e.g. "A25G"
        try:
            orig_aa = mut[0]
            pos = int(mut[1:-1]) - 1   # 0-based
            new_aa = mut[-1]
            if ideal_seq[pos] == orig_aa:
                ideal_seq[pos] = new_aa
                applied.append(mut)
        except (ValueError, IndexError):
            continue

    # Build binary feature vector for ideal sequence
    ideal_vec = []
    for col in mutation_matrix.columns:
        ideal_vec.append(1 if col in applied else 0)

    ideal_vector = pd.DataFrame([ideal_vec], columns=mutation_matrix.columns)
    pred_ideal = float(predict_fn(ideal_vector)[0])

    # Reference prediction
    ref_vec = pd.DataFrame(
        [np.zeros(len(mutation_matrix.columns))],
        columns=mutation_matrix.columns,
    )
    pred_ref = float(predict_fn(ref_vec)[0])

    return {
        "sequence": "".join(ideal_seq),
        "predicted_performance": pred_ideal,
        "reference_performance": pred_ref,
        "performance_gain": pred_ideal - pred_ref,
        "mutations_applied": applied,
        "n_mutations": len(applied),
    }


# ══════════════════════════════════════════════════════════════════════════════
# MODEL: Gaussian Process
# ══════════════════════════════════════════════════════════════════════════════

class GPAnalyzer:
    """
    Gaussian process regression on the binary mutation matrix.
    Provides per-mutation effects (signed permutation importance) and
    per-prediction uncertainty (std dev from posterior).
    """

    def __init__(self, length_scale: float = 1.0, noise_level: float = 0.1,
                 n_restarts: int = 5):
        kernel = (
            ConstantKernel(1.0)
            * RBF(length_scale=length_scale)
            + WhiteKernel(noise_level=noise_level)
        )
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=n_restarts,
            normalize_y=True,
            random_state=42,
        )
        self.scaler = StandardScaler()
        self.X_binary: pd.DataFrame | None = None
        self.y: np.ndarray | None = None
        self.effects_df: pd.DataFrame | None = None

    def fit(self, X_binary: pd.DataFrame, y: np.ndarray):
        self.X_binary = X_binary
        self.y = y
        X_scaled = self.scaler.fit_transform(X_binary)
        print("  Fitting Gaussian Process (this may take a moment)...")
        self.gp.fit(X_scaled, y)
        print(f"  Optimised kernel: {self.gp.kernel_}")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.gp.predict(self.scaler.transform(X))

    def predict_with_std(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.gp.predict(self.scaler.transform(X), return_std=True)

    def compute_effects(self, n_repeats: int = 10) -> pd.DataFrame:
        print("  Computing permutation importance for GP...")
        X_scaled = self.scaler.transform(self.X_binary)
        perm = permutation_importance(
            self.gp, X_scaled, self.y,
            n_repeats=n_repeats, random_state=42, scoring="r2"
        )
        importance = np.maximum(perm.importances_mean, 0)
        self.effects_df = extract_effects_from_importance(
            importance, list(self.X_binary.columns),
            self.X_binary, self.y, self
        )
        # Add std uncertainty from GP predictions
        _, std = self.predict_with_std(self.X_binary)
        self.effects_df["Prediction_Std"] = std.mean()
        return self.effects_df

    def cross_validate(self, cv_folds: int = 5) -> dict:
        X_scaled = self.scaler.transform(self.X_binary)
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        y_pred = cross_val_predict(self.gp, X_scaled, self.y, cv=kf)
        return _cv_metrics(self.y, y_pred, cv_folds, "GP")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL: Random Forest / GBM
# ══════════════════════════════════════════════════════════════════════════════

class RFGBMAnalyzer:
    """
    Ensemble tree model (RF, GBM, XGBoost, or LightGBM) on the binary
    mutation matrix.  Effect = signed feature importance.
    """

    def __init__(self, variant: str = "rf", n_estimators: int = 300,
                 max_depth: int | None = None, learning_rate: float = 0.05,
                 subsample: float = 0.8):
        self.variant = variant.lower()
        self.model = self._build_model(n_estimators, max_depth,
                                       learning_rate, subsample)
        self.X_binary: pd.DataFrame | None = None
        self.y: np.ndarray | None = None
        self.effects_df: pd.DataFrame | None = None

    def _build_model(self, n_est, max_depth, lr, subsample):
        if self.variant == "xgb":
            if not _HAS_XGB:
                raise ImportError("xgboost not installed. Use --rf-variant gbm.")
            return xgb.XGBRegressor(
                n_estimators=n_est, max_depth=max_depth or 5,
                learning_rate=lr, subsample=subsample,
                random_state=42, verbosity=0,
            )
        if self.variant == "lgb":
            if not _HAS_LGB:
                raise ImportError("lightgbm not installed. Use --rf-variant gbm.")
            return lgb.LGBMRegressor(
                n_estimators=n_est, max_depth=max_depth or -1,
                learning_rate=lr, subsample=subsample,
                random_state=42, verbose=-1,
            )
        if self.variant == "gbm":
            return GradientBoostingRegressor(
                n_estimators=n_est, max_depth=max_depth or 4,
                learning_rate=lr, subsample=subsample,
                random_state=42,
            )
        # Default: random forest
        return RandomForestRegressor(
            n_estimators=n_est, max_depth=max_depth,
            random_state=42, n_jobs=-1,
        )

    def fit(self, X_binary: pd.DataFrame, y: np.ndarray):
        self.X_binary = X_binary
        self.y = y
        print(f"  Fitting {self.variant.upper()} model...")
        self.model.fit(X_binary, y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def compute_effects(self, n_repeats: int = 10) -> pd.DataFrame:
        print("  Computing permutation importance for RF/GBM...")
        perm = permutation_importance(
            self.model, self.X_binary, self.y,
            n_repeats=n_repeats, random_state=42, scoring="r2"
        )
        importance = np.maximum(perm.importances_mean, 0)
        self.effects_df = extract_effects_from_importance(
            importance, list(self.X_binary.columns),
            self.X_binary, self.y, self
        )
        self.effects_df["Importance_Std"] = perm.importances_std
        return self.effects_df

    def cross_validate(self, cv_folds: int = 5) -> dict:
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        y_pred = cross_val_predict(self.model, self.X_binary, self.y, cv=kf)
        return _cv_metrics(self.y, y_pred, cv_folds, self.variant.upper())


# ══════════════════════════════════════════════════════════════════════════════
# MODEL: 1-D CNN (PyTorch or numpy fallback)
# ══════════════════════════════════════════════════════════════════════════════

# ── PyTorch CNN ────────────────────────────────────────────────────────────────

if _HAS_TORCH:
    class _CNN1D(nn.Module):
        def __init__(self, seq_len: int, n_filters: int, kernel_size: int,
                     n_conv_layers: int, dropout: float):
            super().__init__()
            layers = []
            in_ch = 20
            for i in range(n_conv_layers):
                out_ch = n_filters * (2 ** i)
                layers += [
                    nn.Conv1d(in_ch, out_ch, kernel_size,
                              padding=kernel_size // 2),
                    nn.BatchNorm1d(out_ch),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
                in_ch = out_ch
            self.conv = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.fc = nn.Sequential(
                nn.Linear(in_ch, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

        def forward(self, x):             # x: (B, L, 20)
            x = x.permute(0, 2, 1)       # → (B, 20, L)
            x = self.conv(x)              # → (B, C, L)
            x = self.pool(x).squeeze(-1) # → (B, C)
            return self.fc(x).squeeze(-1)


class CNNAnalyzer:
    """
    1-D CNN over one-hot encoded sequences.
    Effect per mutation estimated by in-silico mutagenesis: for each
    observed mutation, compare the model's prediction on a sequence
    carrying only that mutation vs. the reference sequence.
    """

    def __init__(self, n_filters: int = 32, kernel_size: int = 5,
                 n_conv_layers: int = 2, dropout: float = 0.2,
                 epochs: int = 80, lr: float = 1e-3, batch_size: int = 32,
                 patience: int = 15):
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.n_conv_layers = n_conv_layers
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.patience = patience
        self.model = None
        self.reference: str | None = None
        self.X_oh: np.ndarray | None = None
        self.X_binary: pd.DataFrame | None = None
        self.y: np.ndarray | None = None
        self.effects_df: pd.DataFrame | None = None
        self.seq_len: int | None = None
        self._use_torch = _HAS_TORCH

    # ── training ─────────────────────────────────────────────────────────────

    def fit(self, sequences: list[str], y: np.ndarray,
            reference: str, X_binary: pd.DataFrame):
        self.reference = reference
        self.seq_len = len(reference)
        self.X_oh = one_hot_encode(sequences)
        self.X_binary = X_binary
        self.y = y

        if self._use_torch:
            self._fit_torch()
        else:
            self._fit_numpy()

    def _fit_torch(self):
        print("  Training PyTorch CNN...")
        self.model = _CNN1D(
            self.seq_len, self.n_filters, self.kernel_size,
            self.n_conv_layers, self.dropout,
        )
        X_t = torch.tensor(self.X_oh)
        y_t = torch.tensor(self.y.astype(np.float32))
        dataset = TensorDataset(X_t, y_t)

        # 80/20 train-val split for early stopping
        n_val = max(1, int(0.2 * len(dataset)))
        n_train = len(dataset) - n_val
        train_ds, val_ds = torch.utils.data.random_split(
            dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(42),
        )
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=self.batch_size)

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr,
                               weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5)
        criterion = nn.MSELoss()

        best_val, patience_cnt, best_state = np.inf, 0, None
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for xb, yb in train_dl:
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()
            # validation
            self.model.eval()
            with torch.no_grad():
                val_losses = [criterion(self.model(xb), yb).item()
                              for xb, yb in val_dl]
            val_loss = np.mean(val_losses)
            scheduler.step(val_loss)
            if epoch % 10 == 0:
                print(f"    Epoch {epoch:4d} | val MSE {val_loss:.4f}")
            if val_loss < best_val - 1e-5:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in
                              self.model.state_dict().items()}
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= self.patience:
                    print(f"    Early stopping at epoch {epoch}.")
                    break
        if best_state:
            self.model.load_state_dict(best_state)

    def _fit_numpy(self):
        """
        Lightweight numpy CNN fallback (uses sklearn MLPRegressor on
        flattened one-hot; not a true conv net but a reasonable proxy
        when PyTorch is unavailable).
        """
        from sklearn.neural_network import MLPRegressor
        print("  PyTorch not available — using MLPRegressor on flattened "
              "one-hot (numpy fallback).")
        X_flat = self.X_oh.reshape(len(self.X_oh), -1)
        self.model = MLPRegressor(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.15,
        )
        self.model.fit(X_flat, self.y)

    # ── prediction ───────────────────────────────────────────────────────────

    def predict(self, X: pd.DataFrame | None = None,
                seqs: list[str] | None = None) -> np.ndarray:
        """
        Predict from either a binary mutation matrix (maps back to one-hot)
        or directly from a list of sequences.
        """
        if seqs is not None:
            oh = one_hot_encode(seqs)
        elif X is not None:
            # Reconstruct sequences from binary mutation indicators
            seqs_rec = self._binary_to_seqs(X)
            oh = one_hot_encode(seqs_rec)
        else:
            raise ValueError("Provide either seqs or X")

        if self._use_torch and _HAS_TORCH:
            self.model.eval()
            with torch.no_grad():
                t = torch.tensor(oh)
                return self.model(t).numpy().astype(np.float64)
        else:
            return self.model.predict(oh.reshape(len(oh), -1))

    def _binary_to_seqs(self, X_bin: pd.DataFrame) -> list[str]:
        """Reconstruct amino-acid sequences from binary mutation vectors."""
        ref = self.reference
        seqs = []
        for _, row in X_bin.iterrows():
            seq = list(ref)
            for col, val in row.items():
                if val == 1:
                    try:
                        orig = col[0]
                        pos = int(col[1:-1]) - 1
                        new = col[-1]
                        if seq[pos] == orig:
                            seq[pos] = new
                    except (ValueError, IndexError):
                        pass
            seqs.append("".join(seq))
        return seqs

    # ── in-silico mutagenesis for effect estimation ───────────────────────────

    def compute_effects(self) -> pd.DataFrame:
        """
        For every observed mutation, build a sequence that differs from
        reference only at that position and compare its predicted value
        to the reference prediction.
        """
        print("  Computing in-silico mutagenesis effects for CNN...")
        ref_pred = float(self.predict(seqs=[self.reference])[0])

        mutations = list(self.X_binary.columns)
        effects, importances = [], []

        for mut in mutations:
            try:
                orig_aa = mut[0]
                pos = int(mut[1:-1]) - 1
                new_aa = mut[-1]
                seq = list(self.reference)
                if seq[pos] == orig_aa:
                    seq[pos] = new_aa
                mut_seq = "".join(seq)
                mut_pred = float(self.predict(seqs=[mut_seq])[0])
                effect = mut_pred - ref_pred
            except (ValueError, IndexError):
                effect = 0.0
            effects.append(effect)
            importances.append(abs(effect))

        self.effects_df = pd.DataFrame({
            "Mutation": mutations,
            "Effect": effects,
            "Importance": importances,
        }).sort_values("Effect", ascending=False).reset_index(drop=True)
        return self.effects_df

    def cross_validate(self, cv_folds: int = 5) -> dict:
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        sequences = self._binary_to_seqs(self.X_binary)
        y_pred = np.zeros_like(self.y)
        for train_idx, test_idx in kf.split(self.X_oh):
            train_seqs = [sequences[i] for i in train_idx]
            test_seqs = [sequences[i] for i in test_idx]
            fold_analyzer = CNNAnalyzer(
                self.n_filters, self.kernel_size, self.n_conv_layers,
                self.dropout, self.epochs // 2, self.lr, self.batch_size,
                self.patience,
            )
            fold_analyzer.fit(train_seqs, self.y[train_idx],
                              self.reference, self.X_binary.iloc[train_idx])
            y_pred[test_idx] = fold_analyzer.predict(seqs=test_seqs)
        return _cv_metrics(self.y, y_pred, cv_folds, "CNN")


# ══════════════════════════════════════════════════════════════════════════════
# Shared CV metric helper
# ══════════════════════════════════════════════════════════════════════════════

def _cv_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                cv_folds: int, label: str) -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"\n  [{label}] {cv_folds}-fold CV  |  RMSE: {rmse:.4f}  |  R²: {r2:.4f}")
    return {
        "model": label,
        "cv_folds": cv_folds,
        "cv_rmse": rmse,
        "cv_r2": r2,
        "y_pred": y_pred,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════

def plot_effects(effects_df: pd.DataFrame, top_n: int, model_label: str,
                 output_dir: str):
    n_pos = top_n // 2
    n_neg = top_n - n_pos
    top = pd.concat([
        effects_df.head(n_pos),
        effects_df.tail(n_neg),
    ]).drop_duplicates()

    fig, ax = plt.subplots(figsize=(10, max(6, len(top) * 0.4)))
    colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in top["Effect"]]
    bars = ax.barh(range(len(top)), top["Effect"], color=colors, alpha=0.8)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["Mutation"], fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8, alpha=0.4)
    ax.set_xlabel("Estimated effect on performance")
    ax.set_title(f"Top {top_n} mutation effects — {model_label}", fontsize=12)
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, top["Effect"]):
        offset = 0.002 * (top["Effect"].abs().max() or 1)
        ax.text(val + (offset if val >= 0 else -offset), bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center",
                ha="left" if val >= 0 else "right", fontsize=7)
    plt.tight_layout()
    path = os.path.join(output_dir, "mutation_effects.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray,
                             model_label: str, output_dir: str):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Actual vs predicted
    axes[0].scatter(y_true, y_pred, alpha=0.6, color="#3498db", edgecolors="none")
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    axes[0].plot([lo, hi], [lo, hi], "r--", lw=1.5)
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title(f"Actual vs Predicted — {model_label}")
    axes[0].text(0.05, 0.93,
                 f"R² = {r2:.3f}\nRMSE = {rmse:.3f}",
                 transform=axes[0].transAxes,
                 bbox=dict(facecolor="white", alpha=0.7, boxstyle="round"))
    axes[0].grid(alpha=0.3)

    # Residuals
    axes[1].scatter(y_pred, residuals, alpha=0.6, color="#9b59b6", edgecolors="none")
    axes[1].axhline(0, color="red", lw=1.2, linestyle="--")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residuals")
    axes[1].set_title("Residual plot")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "actual_vs_predicted.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Synthetic data generator
# ══════════════════════════════════════════════════════════════════════════════

def create_example_data():
    np.random.seed(42)
    reference = (
        "MKLLHVDHGKTTLSAITTVLAEKGMAIKAGYTPEELFVYDVTGDPVIGRGHKGQIKDTRS"
        "RRIREVSAIPLDKRMGSENLLHIRHVGHKLAFETGLLAKFDKDDDEAAREELSALEKTHGR"
        "YIPGMVYPKIGKIDDAIEHHRLEEGVDTVAALGLRKDKTSLGRMLRNAGKTTQTDLDQIKD"
        "TKVDKLGLITGRTPESTKQMIPGLLGAPEIAAAVTMSGEIALRVEGGEAAI"
    )
    beneficial = {10, 25, 45, 67, 89, 123, 156, 178}
    detrimental = {5, 34, 78, 98, 134, 167, 189}
    aas = list("ACDEFGHIKLMNPQRSTVWY")

    sequences, performances = [], []
    for _ in range(250):
        seq = list(reference)
        perf = 1.0
        n_mut = np.random.randint(5, 18)
        positions = np.random.choice(len(reference), n_mut, replace=False)
        for p in positions:
            orig = seq[p]
            new = np.random.choice([a for a in aas if a != orig])
            seq[p] = new
            if p in beneficial:
                perf += np.random.normal(0.2, 0.05)
            elif p in detrimental:
                perf += np.random.normal(-0.15, 0.05)
            else:
                perf += np.random.normal(0, 0.03)
        perf += np.random.normal(0, 0.1)
        sequences.append("".join(seq))
        performances.append(perf)

    df = pd.DataFrame({"sequence": sequences, "fitness": performances})
    df.to_csv("example_data.csv", index=False)

    with open("example_reference.fasta", "w") as f:
        f.write(">reference_protein\n")
        # wrap at 60 chars
        for i in range(0, len(reference), 60):
            f.write(reference[i:i + 60] + "\n")

    print("Created example files:")
    print("  example_data.csv          (250 sequences)")
    print("  example_reference.fasta   (reference in FASTA format)")
    print()
    print("To run analysis:")
    print("  python mutation_analysis_advanced.py \\")
    print("      --model rf \\")
    print("      --file example_data.csv \\")
    print("      --fasta example_reference.fasta \\")
    print("      --seq-col sequence \\")
    print("      --perf-col fitness")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mutation_analysis_advanced.py",
        description=textwrap.dedent("""\
            Analyse mutation effects using Gaussian Process (gp),
            Random Forest / GBM (rf), or 1-D CNN (cnn).
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              # Gaussian Process
              python mutation_analysis_advanced.py --model gp \\
                  --file data.csv --fasta ref.fasta \\
                  --seq-col sequence --perf-col fitness

              # Random Forest
              python mutation_analysis_advanced.py --model rf \\
                  --file data.csv --fasta ref.fasta \\
                  --seq-col sequence --perf-col fitness \\
                  --n-estimators 500 --rf-variant rf

              # GBM variant
              python mutation_analysis_advanced.py --model rf \\
                  --rf-variant gbm --file data.csv --fasta ref.fasta \\
                  --seq-col sequence --perf-col fitness

              # 1-D CNN (requires PyTorch; falls back to MLP otherwise)
              python mutation_analysis_advanced.py --model cnn \\
                  --file data.csv --fasta ref.fasta \\
                  --seq-col sequence --perf-col fitness \\
                  --cnn-epochs 100 --cnn-filters 64

              # Generate synthetic example data
              python mutation_analysis_advanced.py --create-example
        """),
    )

    # ── data inputs ───────────────────────────────────────────────────────────
    io = p.add_argument_group("Data I/O")
    io.add_argument("--file", "-f", metavar="CSV",
                    help="CSV file with sequences and performance values")
    io.add_argument("--fasta", metavar="FASTA",
                    help="FASTA file containing the reference sequence")
    io.add_argument("--seq-col", "-s", default="sequence", metavar="COL",
                    help="Column name for sequences (default: sequence)")
    io.add_argument("--perf-col", "-p", default="fitness", metavar="COL",
                    help="Column name for performance/fitness (default: fitness)")
    io.add_argument("--output-dir", "-o", default=".", metavar="DIR",
                    help="Output directory (default: current directory)")

    # ── model selection ────────────────────────────────────────────────────────
    m = p.add_argument_group("Model selection")
    m.add_argument("--model", choices=["gp", "rf", "cnn"], default="rf",
                   help="Model to use: gp | rf | cnn  (default: rf)")

    # ── GP options ─────────────────────────────────────────────────────────────
    gp_g = p.add_argument_group("Gaussian Process options (--model gp)")
    gp_g.add_argument("--gp-length-scale", type=float, default=1.0, metavar="F",
                      help="Initial RBF length scale (default: 1.0)")
    gp_g.add_argument("--gp-noise", type=float, default=0.1, metavar="F",
                      help="Initial noise level (default: 0.1)")
    gp_g.add_argument("--gp-restarts", type=int, default=5, metavar="N",
                      help="Optimizer restarts for kernel hyperparams (default: 5)")

    # ── RF / GBM options ───────────────────────────────────────────────────────
    rf_g = p.add_argument_group("RF / GBM options (--model rf)")
    rf_g.add_argument("--rf-variant",
                      choices=["rf", "gbm", "xgb", "lgb"], default="rf",
                      metavar="VARIANT",
                      help="Tree variant: rf | gbm | xgb | lgb  (default: rf)")
    rf_g.add_argument("--n-estimators", type=int, default=300, metavar="N",
                      help="Number of trees / boosting rounds (default: 300)")
    rf_g.add_argument("--max-depth", type=int, default=None, metavar="N",
                      help="Max tree depth; None = unlimited for RF (default: None)")
    rf_g.add_argument("--learning-rate", type=float, default=0.05, metavar="F",
                      help="Learning rate for GBM/XGB/LGB (default: 0.05)")
    rf_g.add_argument("--subsample", type=float, default=0.8, metavar="F",
                      help="Row subsample ratio for GBM (default: 0.8)")

    # ── CNN options ────────────────────────────────────────────────────────────
    cnn_g = p.add_argument_group("CNN options (--model cnn)")
    cnn_g.add_argument("--cnn-filters", type=int, default=32, metavar="N",
                       help="Base number of convolutional filters (default: 32)")
    cnn_g.add_argument("--cnn-kernel", type=int, default=5, metavar="N",
                       help="Convolutional kernel size (default: 5)")
    cnn_g.add_argument("--cnn-layers", type=int, default=2, metavar="N",
                       help="Number of conv layers (default: 2)")
    cnn_g.add_argument("--cnn-dropout", type=float, default=0.2, metavar="F",
                       help="Dropout rate (default: 0.2)")
    cnn_g.add_argument("--cnn-epochs", type=int, default=80, metavar="N",
                       help="Max training epochs (default: 80)")
    cnn_g.add_argument("--cnn-lr", type=float, default=1e-3, metavar="F",
                       help="Adam learning rate (default: 1e-3)")
    cnn_g.add_argument("--cnn-batch", type=int, default=32, metavar="N",
                       help="Batch size (default: 32)")
    cnn_g.add_argument("--cnn-patience", type=int, default=15, metavar="N",
                       help="Early-stopping patience in epochs (default: 15)")

    # ── shared options ─────────────────────────────────────────────────────────
    sh = p.add_argument_group("Shared options")
    sh.add_argument("--cv-folds", type=int, default=5, metavar="N",
                    help="Cross-validation folds (default: 5)")
    sh.add_argument("--perm-repeats", type=int, default=10, metavar="N",
                    help="Permutation importance repeats for GP/RF (default: 10)")
    sh.add_argument("--top-mutations", type=int, default=30, metavar="N",
                    help="Top N mutations shown in the bar chart (default: 30)")
    sh.add_argument("--no-plots", action="store_true",
                    help="Skip all plots (useful for headless / batch runs)")
    sh.add_argument("--create-example", action="store_true",
                    help="Create synthetic example data and exit")

    return p


# ══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.create_example:
        create_example_data()
        return

    # ── validate required inputs ───────────────────────────────────────────────
    if not args.file or not args.fasta:
        parser.error("--file and --fasta are required (or use --create-example)")

    if not os.path.isfile(args.file):
        sys.exit(f"ERROR: CSV file not found: {args.file}")
    if not os.path.isfile(args.fasta):
        sys.exit(f"ERROR: FASTA file not found: {args.fasta}")

    os.makedirs(args.output_dir, exist_ok=True)

    # ── load reference ─────────────────────────────────────────────────────────
    print(f"\nLoading reference sequence from: {args.fasta}")
    fasta_header, reference = parse_fasta(args.fasta)
    print(f"  Header : {fasta_header}")
    print(f"  Length : {len(reference)} residues")

    # ── load data ──────────────────────────────────────────────────────────────
    print(f"\nLoading data from: {args.file}")
    df = pd.read_csv(args.file)
    print(f"  Rows: {len(df)}")

    for col in (args.seq_col, args.perf_col):
        if col not in df.columns:
            sys.exit(f"ERROR: Column '{col}' not found. "
                     f"Available: {list(df.columns)}")

    df = df.dropna(subset=[args.seq_col, args.perf_col])
    df[args.perf_col] = pd.to_numeric(df[args.perf_col], errors="coerce")
    df = df.dropna(subset=[args.perf_col])

    sequences = df[args.seq_col].tolist()
    y = df[args.perf_col].values.astype(np.float64)

    # validate lengths
    bad = [i for i, s in enumerate(sequences) if len(s) != len(reference)]
    if bad:
        print(f"  WARNING: {len(bad)} sequences with wrong length — skipping.")
        sequences = [s for i, s in enumerate(sequences) if i not in bad]
        y = np.delete(y, bad)
    print(f"  Using {len(sequences)} sequences after filtering")

    # ── build binary mutation matrix (shared by GP & RF) ──────────────────────
    print("\nBuilding mutation feature matrix...")
    X_binary = binary_mutation_matrix(sequences, reference)
    print(f"  Unique mutations observed: {X_binary.shape[1]}")

    # ── initialise and fit chosen model ───────────────────────────────────────
    model_label = args.model.upper()
    print(f"\n{'─'*60}")
    print(f"  Model: {model_label}")
    print(f"{'─'*60}")

    if args.model == "gp":
        analyzer = GPAnalyzer(
            length_scale=args.gp_length_scale,
            noise_level=args.gp_noise,
            n_restarts=args.gp_restarts,
        )
        analyzer.fit(X_binary, y)
        effects_df = analyzer.compute_effects(n_repeats=args.perm_repeats)
        cv_results = analyzer.cross_validate(cv_folds=args.cv_folds)
        predict_fn = analyzer.predict

    elif args.model == "rf":
        analyzer = RFGBMAnalyzer(
            variant=args.rf_variant,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
            subsample=args.subsample,
        )
        analyzer.fit(X_binary, y)
        effects_df = analyzer.compute_effects(n_repeats=args.perm_repeats)
        cv_results = analyzer.cross_validate(cv_folds=args.cv_folds)
        predict_fn = analyzer.predict

    else:  # cnn
        analyzer = CNNAnalyzer(
            n_filters=args.cnn_filters,
            kernel_size=args.cnn_kernel,
            n_conv_layers=args.cnn_layers,
            dropout=args.cnn_dropout,
            epochs=args.cnn_epochs,
            lr=args.cnn_lr,
            batch_size=args.cnn_batch,
            patience=args.cnn_patience,
        )
        analyzer.fit(sequences, y, reference, X_binary)
        effects_df = analyzer.compute_effects()
        cv_results = analyzer.cross_validate(cv_folds=args.cv_folds)
        predict_fn = lambda X: analyzer.predict(X=X)

    # ── ideal sequence ─────────────────────────────────────────────────────────
    print("\nPredicting ideal sequence...")
    ideal = predict_ideal_sequence(reference, effects_df, predict_fn, X_binary)

    print(f"\n{'─'*60}")
    print(f"  Ideal sequence analysis")
    print(f"{'─'*60}")
    print(f"  Reference (first 60):  {reference[:60]}...")
    print(f"  Ideal     (first 60):  {ideal['sequence'][:60]}...")
    print(f"  Mutations applied   :  {ideal['n_mutations']}")
    print(f"  Predicted fitness   :  {ideal['predicted_performance']:.4f}")
    print(f"  Reference fitness   :  {ideal['reference_performance']:.4f}")
    print(f"  Performance gain    :  {ideal['performance_gain']:.4f}")
    if ideal["mutations_applied"]:
        shown = ideal["mutations_applied"][:15]
        print(f"  Top mutations       :  {', '.join(shown)}"
              + (f" … +{ideal['n_mutations']-15} more"
                 if ideal['n_mutations'] > 15 else ""))

    # ── display top effects ────────────────────────────────────────────────────
    n_show = min(25, len(effects_df))
    print(f"\nTop {n_show} mutation effects:")
    print(effects_df.head(n_show).to_string(index=False))

    # ── save outputs ───────────────────────────────────────────────────────────
    print(f"\nSaving results to: {args.output_dir}")

    eff_path = os.path.join(args.output_dir, "mutation_effects.csv")
    effects_df.to_csv(eff_path, index=False)
    print(f"  {eff_path}")

    cv_path = os.path.join(args.output_dir, "cv_results.csv")
    pd.DataFrame([{
        "model": cv_results["model"],
        "cv_folds": cv_results["cv_folds"],
        "cv_rmse": cv_results["cv_rmse"],
        "cv_r2": cv_results["cv_r2"],
    }]).to_csv(cv_path, index=False)
    print(f"  {cv_path}")

    ideal_path = os.path.join(args.output_dir, "ideal_sequence.txt")
    with open(ideal_path, "w") as fh:
        fh.write(f"Model               : {model_label}\n")
        fh.write(f"Reference sequence  : {reference}\n")
        fh.write(f"Ideal sequence      : {ideal['sequence']}\n")
        fh.write(f"Predicted fitness   : {ideal['predicted_performance']:.6f}\n")
        fh.write(f"Reference fitness   : {ideal['reference_performance']:.6f}\n")
        fh.write(f"Performance gain    : {ideal['performance_gain']:.6f}\n")
        fh.write(f"N mutations         : {ideal['n_mutations']}\n")
        fh.write(f"Mutations applied   : {', '.join(ideal['mutations_applied'])}\n")
    print(f"  {ideal_path}")

    # ── plots ──────────────────────────────────────────────────────────────────
    if not args.no_plots:
        print("\nGenerating plots...")
        plot_effects(effects_df, args.top_mutations, model_label, args.output_dir)
        y_pred_cv = cv_results["y_pred"]
        plot_actual_vs_predicted(y, y_pred_cv, model_label, args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(0)
    except Exception as exc:
        print(f"\nERROR: {exc}")
        raise
