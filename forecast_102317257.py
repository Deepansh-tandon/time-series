import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

digits = [1,0,2,3,1,7,2,5,7]
window_size        = sum(digits) % 10 + 8
prediction_horizon = 57 % 3 + 1
hidden_size        = 102 % 16 + 8

print(f"window={window_size}, horizon={prediction_horizon}, hidden={hidden_size}")

torch.manual_seed(42)
np.random.seed(42)

series = np.genfromtxt("Electric_Production.csv", delimiter=',', skip_header=1, usecols=1, dtype=np.float32)

airpass = np.array([
    112,118,132,129,121,135,148,148,136,119,104,118,
    115,126,141,135,125,149,170,170,158,133,114,140,
    145,150,178,163,172,178,199,199,184,162,146,166,
    171,180,193,181,183,218,230,242,209,191,172,194,
    196,196,236,235,229,243,264,272,237,211,180,201,
    204,188,235,227,234,264,302,293,259,229,203,229,
    242,233,267,269,270,315,364,347,312,274,237,278,
    284,277,317,313,318,374,413,405,355,306,271,306,
    315,301,356,348,355,422,465,467,404,347,305,336,
    340,318,362,348,363,435,491,505,404,359,310,337,
    360,342,406,396,420,472,548,559,463,407,362,405,
    417,391,419,461,472,535,622,606,508,461,390,432,
], dtype=np.float32)


def make_windows(series, w, h):
    X, y = [], []
    for i in range(len(series) - w - h + 1):
        X.append(series[i:i+w])
        y.append(series[i+w:i+w+h])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def chrono_split(X, y, ratio=0.8):
    n = int(len(X) * ratio)
    return X[:n], y[:n], X[n:], y[n:]


def get_metrics(true, pred):
    mse  = mean_squared_error(true, pred)
    mae  = mean_absolute_error(true, pred)
    rmse = np.sqrt(mse)
    return mse, mae, rmse


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(window_size, 32), nn.ReLU(),
            nn.Linear(32, prediction_horizon)
        )
    def forward(self, x):
        return self.net(x)


class GRUCell(nn.Module):
    def __init__(self):
        super().__init__()
        sz = hidden_size
        self.Wr = nn.Linear(1 + sz, sz)
        self.Wz = nn.Linear(1 + sz, sz)
        self.Wh = nn.Linear(1 + sz, sz)

    def forward(self, x_t, h):
        c  = torch.cat([x_t, h], dim=-1)
        r  = torch.sigmoid(self.Wr(c))
        z  = torch.sigmoid(self.Wz(c))
        h_ = torch.tanh(self.Wh(torch.cat([x_t, r*h], dim=-1)))
        return (1 - z) * h + z * h_


class CustomGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = GRUCell()
        self.fc   = nn.Linear(hidden_size, prediction_horizon)

    def forward(self, x):
        B, W = x.shape
        h = torch.zeros(B, hidden_size)
        for t in range(W):
            h = self.cell(x[:, t:t+1], h)
        return self.fc(h)


class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, batch_first=True)
        self.fc   = nn.Linear(hidden_size, prediction_horizon)

    def forward(self, x):
        out, _ = self.lstm(x.unsqueeze(-1))
        return self.fc(out[:, -1, :])


class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(1, hidden_size)
        enc = nn.TransformerEncoderLayer(hidden_size, nhead=2, dim_feedforward=32, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=1)
        self.fc  = nn.Linear(hidden_size, prediction_horizon)

    def forward(self, x):
        e = self.embed(x.unsqueeze(-1))
        return self.fc(self.enc(e)[:, -1, :])


def train(model, Xtr, ytr, epochs=50):
    opt  = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    losses = []
    Xtr_t = torch.tensor(Xtr)
    ytr_t = torch.tensor(ytr)
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(Xtr_t), ytr_t)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def predict(model, Xte):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(Xte)).numpy()


def run(raw, name):
    print(f"\n-- {name} --")
    scaler = MinMaxScaler()
    s = scaler.fit_transform(raw.reshape(-1,1)).flatten().astype(np.float32)

    X, y = make_windows(s, window_size, prediction_horizon)
    Xtr, ytr, Xte, yte = chrono_split(X, y)

    models = {
        "MLP":         MLP(),
        "Custom GRU":  CustomGRU(),
        "LSTM":        LSTMModel(),
        "Transformer": TransformerModel(),
    }

    loss_curves, all_preds = {}, {}
    for mname, model in models.items():
        lc = train(model, Xtr, ytr)
        pred = predict(model, Xte)
        pred_inv = scaler.inverse_transform(pred)
        true_inv = scaler.inverse_transform(yte)
        mse, mae, rmse = get_metrics(true_inv, pred_inv)
        print(f"  {mname:<15} MSE={mse:.3f}  MAE={mae:.3f}  RMSE={rmse:.3f}")
        loss_curves[mname] = lc
        all_preds[mname]   = (true_inv, pred_inv)

    return loss_curves, all_preds


lc_e, preds_e = run(series,  "Electric Production")
lc_a, preds_a = run(airpass, "AirPassengers")


print("\n-- Ablation (Custom GRU, Electric Production) --")
scaler = MinMaxScaler()
s = scaler.fit_transform(series.reshape(-1,1)).flatten().astype(np.float32)

for label, w in [("half", window_size//2), ("original", window_size), ("double", window_size*2)]:
    X, y = make_windows(s, w, prediction_horizon)
    Xtr, ytr, Xte, yte = chrono_split(X, y)

    class _GRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.cell = GRUCell()
            self.fc   = nn.Linear(hidden_size, prediction_horizon)
        def forward(self, x):
            B, W = x.shape
            h = torch.zeros(B, hidden_size)
            for t in range(W):
                h = self.cell(x[:, t:t+1], h)
            return self.fc(h)

    m = _GRU()
    train(m, Xtr, ytr)
    pred = scaler.inverse_transform(predict(m, Xte))
    true = scaler.inverse_transform(yte)
    _, _, rmse = get_metrics(true, pred)
    print(f"  w={w:3d} ({label:8s})  RMSE={rmse:.3f}")


fig, axes = plt.subplots(3, 4, figsize=(18, 10))
fig.suptitle("Roll: 102317257 | Custom GRU | w=16, h=1, hidden=14", fontsize=11)

colors = {"MLP":"red", "Custom GRU":"green", "LSTM":"blue", "Transformer":"orange"}

for col, (lc, preds, dname) in enumerate([(lc_e, preds_e, "Electricity"), (lc_a, preds_a, "AirPass")]):
    ax = axes[0][col*2]
    for m, c in lc.items():
        ax.plot(c, label=m, color=colors[m])
    ax.set_title(f"Loss — {dname}"); ax.legend(fontsize=6)

    for i, (mname, (true, pred)) in enumerate(preds.items()):
        r, c = divmod(i, 2)
        ax = axes[r+1][col*2 + c] if col == 0 else axes[r+1][col*2 + c]
        n = min(100, len(true))
        ax.plot(true[:n, 0], label="Actual", color="gray")
        ax.plot(pred[:n, 0], label="Pred",   color=colors[mname])
        ax.set_title(f"{mname} | {dname}", fontsize=8)
        ax.legend(fontsize=6)

plt.tight_layout()
plt.savefig("results.png", dpi=120)
print("\nPlot saved: results.png")
