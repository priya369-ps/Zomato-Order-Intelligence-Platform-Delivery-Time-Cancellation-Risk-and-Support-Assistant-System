"""Stage 3: PyTorch cancellation-risk challenger."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_score, recall_score, confusion_matrix

from src.partb import join_order_dimensions


SEED = 42


class CancellationMLP(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_size, 64),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.BatchNorm1d(32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            torch.nn.init.zeros_(module.bias)

    def forward(self, inputs):
        return self.network(inputs)


def join(frame):
    rest = pd.read_csv(ROOT / "data/restaurants.csv")
    cust = pd.read_csv(ROOT / "data/customers.csv")
    frame = join_order_dimensions(frame, rest, cust)
    return frame.rename(columns={
        "rating": "restaurant_rating", "avg_prep_min": "restaurant_avg_prep_min",
        "price_tier": "restaurant_price_tier", "monthly_orders": "customer_monthly_orders",
        "avg_order_value_inr": "customer_avg_order_value_inr",
        "promo_share": "customer_promo_share", "late_night_share": "customer_late_night_share",
    })


def cost_per_1000(y, probability, threshold):
    pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    cost = (120 * fn + 15 * fp) / len(y) * 1000
    return cost, precision, recall


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train = join(pd.read_csv(ROOT / "data/train_imputed.csv"))
    test = join(pd.read_csv(ROOT / "data/test_imputed.csv"))
    cancel = joblib.load(ROOT / "models/cancel_pipeline.joblib")
    features = list(cancel.named_steps["preprocessor"].feature_names_in_)
    preprocessor = copy.deepcopy(cancel.named_steps["preprocessor"])
    x_train = preprocessor.fit_transform(train[features])
    x_test = preprocessor.transform(test[features])
    if hasattr(x_train, "toarray"):
        x_train, x_test = x_train.toarray(), x_test.toarray()
    x_train, x_test = x_train.astype("float32"), x_test.astype("float32")
    y_train = train["cancelled"].to_numpy(dtype="float32")
    split = int(len(x_train) * 0.85)
    x_fit, x_val = x_train[:split], x_train[split:]
    y_fit, y_val = y_train[:split], y_train[split:]
    model = CancellationMLP(x_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.7)
    pos_weight = torch.tensor([(len(y_fit) - y_fit.sum()) / max(y_fit.sum(), 1)])
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    rows = []
    best_ap, best_state, stale = -1, None, 0
    for epoch in range(1, 51):
        model.train()
        optimizer.zero_grad()
        logits = model(torch.tensor(x_fit))
        loss = loss_fn(logits.ravel(), torch.tensor(y_fit))
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_prob = torch.sigmoid(model(torch.tensor(x_val))).numpy().ravel()
        ap = average_precision_score(y_val, val_prob)
        lr = optimizer.param_groups[0]["lr"]
        rows.append((epoch, float(loss), ap, lr))
        if ap > best_ap:
            best_ap, best_state, stale = ap, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
        scheduler.step()
        if stale >= 8:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_prob = torch.sigmoid(model(torch.tensor(x_test))).numpy().ravel()
    torch.save(best_state, ROOT / "models/cancel_mlp.pt")
    reload = CancellationMLP(x_train.shape[1])
    reload.load_state_dict(torch.load(ROOT / "models/cancel_mlp.pt", weights_only=True))
    reload.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x_val)).numpy()
        reloaded_logits = reload(torch.tensor(x_val)).numpy()
    assert np.max(np.abs(logits - reloaded_logits)) <= 1e-6
    threshold = float(__import__("json").loads((ROOT / "models/cancel_threshold.json").read_text())["threshold"])
    cost, precision, recall = cost_per_1000(test["cancelled"], test_prob, threshold)
    table = "| Epoch | Loss | Validation PR-AUC | Learning rate |\n|---:|---:|---:|---:|\n"
    table += "\n".join(f"| {e} | {loss:.6f} | {ap:.6f} | {lr:.8f} |" for e, loss, ap, lr in rows)
    (ROOT / "reports/partB_neural_challenger.md").write_text(
        "# Stage 3 — Neural cancellation challenger\n\n"
        "Architecture: input -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). "
        "The output has no batch normalisation. Hidden Linear weights use He/Kaiming initialisation.\n\n"
        f"Checkpoint reload assertion: passed (max logit difference <= 1e-6).\n\n"
        f"{table}\n\n"
        "## Test comparison\n"
        f"- Neural PR-AUC: {average_precision_score(test['cancelled'], test_prob):.4f}\n"
        f"- Neural precision/recall/cost: {precision:.4f} / {recall:.4f} / {cost:.2f} INR per 1,000 orders\n"
        "- Serve the tree model unless the cost-recall comparison favors the network; the tree is preferable "
        "when close because it is more interpretable and easier to operate. This provisional recommendation "
        "uses the fixed Stage 2 cost threshold and does not tune on test.\n",
        encoding="utf-8",
    )
    print(f"Neural PR-AUC={average_precision_score(test['cancelled'], test_prob):.4f}")


if __name__ == "__main__":
    main()
