"""Model definitions and calibration helpers for 30-day hospital readmission risk."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


class ResidualBlock(nn.Module):
    """Pre-norm style residual MLP block for tabular clinical data."""

    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(x + self.block(x)))


class TabularReadmissionMLP(nn.Module):
    """PyTorch residual MLP for binary 30-day readmission risk prediction."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.30) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = ResidualBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.res_block(h)
        return self.head(h).squeeze(-1)


@dataclass
class PyTorchTrainResult:
    model: TabularReadmissionMLP
    best_epoch: int
    best_val_auc: float
    history: list[dict[str, float]]


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 6,
    seed: int = 42,
) -> PyTorchTrainResult:
    """Train TabularReadmissionMLP with early stopping on validation ROC-AUC."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TabularReadmissionMLP(input_dim=X_train.shape[1], hidden_dim=128, dropout=0.30).to(
        device
    )

    # Mild positive class weighting to preserve gradient signal under ~11% prevalence
    pos_count = float(y_train.sum())
    neg_count = float(len(y_train) - pos_count)
    pos_weight = torch.tensor([min(neg_count / max(pos_count, 1.0), 4.0)], device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)

    best_auc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)

        scheduler.step()
        train_loss = running_loss / len(X_train)

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy()

        val_auc = float(roc_auc_score(y_val, val_probs))
        val_ap = float(average_precision_score(y_val, val_probs))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_roc_auc": round(val_auc, 5),
                "val_pr_auc": round(val_ap, 5),
            }
        )

        if val_auc > best_auc + 1e-4:
            best_auc = val_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return PyTorchTrainResult(
        model=model,
        best_epoch=best_epoch,
        best_val_auc=best_auc,
        history=history,
    )


def predict_pytorch_proba(model: TabularReadmissionMLP, X: np.ndarray) -> np.ndarray:
    """Predict raw probabilities from a trained TabularReadmissionMLP."""
    device = next(model.parameters()).device
    model.eval()
    probs_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), 2048):
            bx = torch.tensor(X[start : start + 2048], dtype=torch.float32, device=device)
            probs_chunks.append(torch.sigmoid(model(bx)).cpu().numpy())
    return np.concatenate(probs_chunks)


def fit_isotonic_calibrator(val_probs: np.ndarray, y_val: np.ndarray) -> IsotonicRegression:
    """Fit post-hoc isotonic probability calibration strictly on the validation fold."""
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(val_probs, y_val)
    return iso


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute discrimination, calibration, and top-decile clinical triage metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    base_rate = float(np.mean(y_true))

    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    n = len(y_true)

    def top_k_stats(frac: float) -> tuple[float, float, float]:
        k = max(1, int(round(n * frac)))
        hits = int(y_sorted[:k].sum())
        prec = hits / k
        rec = hits / max(int(y_true.sum()), 1)
        lift = prec / max(base_rate, 1e-9)
        return prec, rec, lift

    p10, r10, lift10 = top_k_stats(0.10)
    p20, r20, lift20 = top_k_stats(0.20)

    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece": round(expected_calibration_error(y_true, y_prob), 4),
        "precision_at_10pct": round(p10, 4),
        "recall_at_10pct": round(r10, 4),
        "lift_at_10pct": round(lift10, 2),
        "precision_at_20pct": round(p20, 4),
        "recall_at_20pct": round(r20, 4),
        "lift_at_20pct": round(lift20, 2),
    }
