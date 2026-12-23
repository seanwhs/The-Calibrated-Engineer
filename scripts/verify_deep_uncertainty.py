"""Tiny numpy demo: deep ensembles + MC dropout on 1-D regression.

Produces the exact outputs quoted in Main Book Chapter 10:
- ensemble disagreement (spread) inside vs outside the data range
- MC dropout interval widths inside vs outside
"""
import numpy as np

rng = np.random.default_rng(7)


def f(x):
    return np.sin(x) * 1.2 + 2.0


# Sparse training data, clustered in [0, 3]
xd = np.sort(rng.uniform(0, 3, 26))
yd = f(xd) + rng.normal(0, 0.12, xd.size)


def make_net(seed):
    r = np.random.default_rng(seed)
    W1 = r.normal(0, 0.8, (1, 16))
    b1 = np.zeros(16)
    W2 = r.normal(0, 0.5, 16)
    b2 = 0.0
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "r": r}


def forward(net, x, dropout_p=0.0, train=False):
    r = net["r"]
    h = np.tanh(x[:, None] * net["W1"] + net["b1"])          # (n, 16)
    if train and dropout_p > 0:
        mask = (r.random(h.shape) > dropout_p) / (1 - dropout_p)
        h = h * mask
    return h @ net["W2"] + net["b2"] + net["shift"]


def train_net(seed, dropout_p=0.0, iters=4000, lr=0.008):
    net = make_net(seed)
    y_c = yd - yd.mean()                       # centre targets: helps optimisation
    for _ in range(iters):
        h_pre = xd[:, None] * net["W1"] + net["b1"]
        h = np.tanh(h_pre)
        if dropout_p > 0:
            mask = (net["r"].random(h.shape) > dropout_p) / (1 - dropout_p)
            h = h * mask
        pred = h @ net["W2"] + net["b2"]
        err = pred - y_c
        grad_W2 = h.T @ err / len(xd)
        grad_b2 = err.mean()
        grad_h = np.outer(err, net["W2"]) / len(xd)
        grad_W1 = (xd[:, None] * grad_h * (1 - np.clip(h_pre, -4, 4) ** 2)).sum(0, keepdims=True)
        grad_b1 = (grad_h * (1 - np.clip(h_pre, -4, 4) ** 2)).sum(0)
        for p, g in (("W2", grad_W2), ("b2", grad_b2), ("W1", grad_W1), ("b1", grad_b1)):
            net[p] -= lr * np.clip(g, -5, 5)   # gradient clip keeps GD stable
    net["shift"] = yd.mean()
    return net


xg = np.linspace(0, 6, 200)
inside = (xg >= 0) & (xg <= 3)
outside = ~inside

# --- Deep ensemble: 5 members, different seeds ---
members = [train_net(seed) for seed in range(5)]
ens_preds = np.array([forward(m, xg) for m in members])
ens_spread = ens_preds.std(axis=0)
print(f"ensemble mean spread inside  data range: {ens_spread[inside].mean():.3f}")
print(f"ensemble mean spread outside data range: {ens_spread[outside].mean():.3f}")

# --- MC dropout: one member trained with dropout; at inference we KEEP
# sampling dropout masks (train=True is what activates them) ---
dropnet = train_net(seed=99, dropout_p=0.2)
passes = np.array([forward(dropnet, xg, dropout_p=0.2, train=True)
                   for _ in range(40)])
lo, hi = np.quantile(passes, [0.05, 0.95], axis=0)
print(f"MC-dropout 90% band width inside : {(hi[inside] - lo[inside]).mean():.3f}")
print(f"MC-dropout 90% band width outside: {(hi[outside] - lo[outside]).mean():.3f}")
print(f"ens mean |err vs truth| inside : {np.abs(ens_preds.mean(0) - f(xg))[inside].mean():.3f}")
print(f"ens mean |err vs truth| outside: {np.abs(ens_preds.mean(0) - f(xg))[outside].mean():.3f}")
