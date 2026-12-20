"""Train the PyTorch cancellation-risk challenger."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.partb import join_order_dimensions


SEED = 42


def main() -> None:
    torch.manual_seed(SEED)
    train = pd.read_csv(ROOT / "data/train_imputed.csv")
    test = pd.read_csv(ROOT / "data/test_imputed.csv")
    restaurants = pd.read_csv(ROOT / "data/restaurants.csv")
    customers = pd.read_csv(ROOT / "data/customers.csv")
    train = join_order_dimensions(train, restaurants, customers)
    test = join_order_dimensions(test, restaurants, customers)
    renames = {
        "rating": "restaurant_rating",
        "avg_prep_min": "restaurant_avg_prep_min",
        "price_tier": "restaurant_price_tier",
        "monthly_orders": "customer_monthly_orders",
        "avg_order_value_inr": "customer_avg_order_value_inr",
        "promo_share": "customer_promo_share",
        "late_night_share": "customer_late_night_share",
    }
    train = train.rename(columns=renames)
    test = test.rename(columns=renames)
    pipeline = joblib.load(ROOT / "models/cancellation_model.joblib")
    features = list(pipeline.named_steps["preprocessor"].feature_names_in_)
    preprocessor = copy.deepcopy(pipeline.named_steps["preprocessor"])
    x_train = preprocessor.fit_transform(train[features])
    x_test = preprocessor.transform(test[features])
    if hasattr(x_train, "toarray"):
        x_train = x_train.toarray()
        x_test = x_test.toarray()
    x_train = x_train.astype("float32")
    x_test = x_test.astype("float32")
    y_train = torch.tensor(train["cancelled"].to_numpy(), dtype=torch.float32).view(-1, 1)
    y_test = test["cancelled"].to_numpy()
    model = torch.nn.Sequential(
        torch.nn.Linear(x_train.shape[1], 32),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.1),
        torch.nn.Linear(32, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y_train) - y_train.sum()) / y_train.sum()]))
    x_tensor = torch.tensor(x_train, dtype=torch.float32)
    model.train()
    for _ in range(40):
        optimizer.zero_grad()
        loss = loss_fn(model(x_tensor), y_train)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(model(torch.tensor(x_test, dtype=torch.float32))).numpy().ravel()
    torch.save({"state_dict": model.state_dict(), "input_size": x_train.shape[1]}, ROOT / "models/cancel_mlp.pt")
    print(
        "Neural cancellation challenger:",
        f"ROC-AUC={roc_auc_score(y_test, probabilities):.4f}",
        f"PR-AUC={average_precision_score(y_test, probabilities):.4f}",
    )


if __name__ == "__main__":
    main()
