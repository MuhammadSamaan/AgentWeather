import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch import nn

from src.modeling.baseline import NAIVE_SOURCE
from src.modeling.data import feature_columns, load_features, time_split
from src.modeling.metrics import regression_metrics
from src.modeling.ml_models import LOWER_BOUND, UPPER_BOUND, predict_regression
from src.modeling.nn_model import predict_mlp

OUTPUT = Path("reports/model_families.csv")
TARGETS = [
    "target_us_aqi",
    "target_temperature_2m",
    "target_relative_humidity_2m",
    "target_uv_index",
    "target_wind_speed_10m",
]
HORIZON = 24
HISTORY_HOURS = 336
FIT_DAYS = 90
WINDOW = 48
SEEDS = (0, 1, 2)
MAX_EPOCHS = 25
PATIENCE = 4
BATCH_SIZE = 256
HIDDEN_SIZE = 64

FAMILIES = {
    "naive": "Baseline",
    "sarimax": "Statistical",
    "ridge_res": "Classical ML",
    "hgb_res": "Classical ML",
    "mlp": "Neural network (scikit-learn)",
    "lstm": "Deep learning (PyTorch)",
}


def hourly_grid(df):
    index = pd.date_range(df["time"].min(), df["time"].max(), freq="h")
    return df.set_index("time").reindex(index)


def positions(grid, times):
    return ((times - grid.index[0]) / pd.Timedelta(hours=1)).round().astype(int).to_numpy()


def clip_target(values, target):
    return np.clip(values, LOWER_BOUND, UPPER_BOUND.get(target))


def sarimax_predictions(grid, dev_end, rows):
    origin = positions(grid, rows["time"])
    end = int((dev_end - grid.index[0]) / pd.Timedelta(hours=1))
    preds = {}
    for target in TARGETS:
        started = time.time()
        source = NAIVE_SOURCE[target]
        series = grid[source].interpolate(limit_direction="both").to_numpy(float)
        fit_data = series[end - FIT_DAYS * 24 + 1:end + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(fit_data, order=(2, 0, 1), seasonal_order=(1, 0, 1, 24), trend="c",
                            enforce_stationarity=False, enforce_invertibility=False)
            fitted = model.fit(disp=False, maxiter=100)
            out, failed = [], 0
            for p in origin:
                window = series[p - HISTORY_HOURS + 1:p + 1]
                try:
                    out.append(fitted.apply(window, refit=False).forecast(HORIZON)[-1])
                except Exception:
                    out.append(series[p])
                    failed += 1
        preds[target] = clip_target(np.array(out), target)
        print(f"  sarimax {target}: {len(origin)} forecasts, {failed} fallbacks, "
              f"{time.time() - started:.0f}s")
    return preds


class LstmNet(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.lstm = nn.LSTM(n_in, HIDDEN_SIZE, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(HIDDEN_SIZE, n_out))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def lstm_inputs(grid):
    hour = grid.index.hour.to_numpy()
    day = grid.index.dayofyear.to_numpy()
    channels = [grid[NAIVE_SOURCE[t]].interpolate(limit_direction="both").to_numpy(float)
                for t in TARGETS]
    channels += [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                 np.sin(2 * np.pi * day / 365.25), np.cos(2 * np.pi * day / 365.25)]
    return np.column_stack(channels)


def train_lstm(x_train, y_train, x_stop, y_stop, seed):
    torch.manual_seed(seed)
    net = LstmNet(x_train.shape[2], y_train.shape[1])
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    best_loss, best_state, waited = np.inf, None, 0
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(MAX_EPOCHS):
        net.train()
        order = torch.randperm(len(x_train), generator=generator)
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            loss_fn(net(x_train[batch]), y_train[batch]).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            stop_loss = loss_fn(net(x_stop), y_stop).item()
        if stop_loss < best_loss - 1e-4:
            best_loss, waited = stop_loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    print(f"  lstm seed {seed}: {epoch + 1} epochs, best validation loss {best_loss:.4f}")
    return net


def lstm_predictions(grid, dev, rows):
    data = lstm_inputs(grid)
    dev_pos = positions(grid, dev["time"])
    mean = data[dev_pos].mean(axis=0)
    std = data[dev_pos].std(axis=0) + 1e-6
    scaled = ((data - mean) / std).astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(scaled, WINDOW, axis=0)

    def build(pos):
        return torch.from_numpy(np.ascontiguousarray(windows[pos - WINDOW + 1].transpose(0, 2, 1)))

    sources = np.column_stack([grid[NAIVE_SOURCE[t]].interpolate(limit_direction="both").to_numpy(float)
                               for t in TARGETS])
    actual = np.column_stack([grid[t].to_numpy(float) for t in TARGETS])
    residual = actual - sources

    usable = dev_pos[(dev_pos >= WINDOW - 1) & np.isfinite(residual[dev_pos]).all(axis=1)]
    cut = int(len(usable) * 0.85)
    fit_pos, stop_pos = usable[:cut], usable[cut + HORIZON:]
    res_mean = residual[fit_pos].mean(axis=0)
    res_std = residual[fit_pos].std(axis=0) + 1e-6

    def target_tensor(pos):
        return torch.from_numpy(((residual[pos] - res_mean) / res_std).astype(np.float32))

    x_fit, y_fit = build(fit_pos), target_tensor(fit_pos)
    x_stop, y_stop = build(stop_pos), target_tensor(stop_pos)
    eval_pos = positions(grid, rows["time"])
    x_eval = build(eval_pos)

    outputs = []
    for seed in SEEDS:
        net = train_lstm(x_fit, y_fit, x_stop, y_stop, seed)
        with torch.no_grad():
            outputs.append(net(x_eval).numpy())
    delta = np.mean(outputs, axis=0) * res_std + res_mean
    return {t: clip_target(sources[eval_pos, i] + delta[:, i], t) for i, t in enumerate(TARGETS)}


def collect(rows, preds_by_model):
    records = []
    for target in TARGETS:
        actual = rows[target].to_numpy(float)
        naive_rmse = regression_metrics(actual, rows[NAIVE_SOURCE[target]].to_numpy(float))["RMSE"]
        for model, preds in preds_by_model.items():
            metrics = regression_metrics(actual, preds[target])
            records.append({
                "family": FAMILIES[model],
                "model": model,
                "target": target.replace("target_", ""),
                "RMSE": metrics["RMSE"],
                "MAE": metrics["MAE"],
                "R2": metrics["R2"],
                "naive_RMSE": naive_rmse,
                "vs_naive_pct": (1 - metrics["RMSE"] / naive_rmse) * 100,
                "n": len(actual),
            })
    return pd.DataFrame(records).round(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--origin-every", type=int, default=6)
    parser.add_argument("--skip-sarimax", action="store_true")
    parser.add_argument("--skip-lstm", action="store_true")
    args = parser.parse_args()

    df = load_features()
    train, val, test = time_split(df)
    dev = pd.concat([train, val])
    features = feature_columns(df)
    rows = test[test["time"].dt.hour % args.origin_every == 0].dropna(subset=TARGETS)
    grid = hourly_grid(df)
    print(f"development rows {len(dev)}, test forecasts {len(rows)} (every {args.origin_every} h)")

    preds_by_model = {"naive": {t: rows[NAIVE_SOURCE[t]].to_numpy(float) for t in TARGETS}}
    for name in ("ridge_res", "hgb_res"):
        print(f"fitting {name}")
        preds_by_model[name] = {t: np.asarray(v) for t, v in
                                predict_regression(name, TARGETS, dev, rows, features).items()}
    print("fitting mlp")
    preds_by_model["mlp"] = predict_mlp(TARGETS, dev, rows, features)
    if not args.skip_sarimax:
        print("fitting sarimax")
        preds_by_model["sarimax"] = sarimax_predictions(grid, dev["time"].max(), rows)
    if not args.skip_lstm:
        print("fitting lstm")
        preds_by_model["lstm"] = lstm_predictions(grid, dev, rows)

    result = collect(rows, preds_by_model)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    print(result.pivot(index="model", columns="target", values="RMSE")
          .reindex(list(preds_by_model)).to_string())
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()