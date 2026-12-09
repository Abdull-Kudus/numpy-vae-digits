"""Train the NumPy VAE on scikit-learn digits and write all README artefacts.

    python train.py               # ~1 minute on a laptop CPU
    python train.py --latent 8    # higher-dimensional latent (explorer page needs 2)

Outputs:
    vae.npz              trained parameters
    vae_model.js         decoder weights + encoded test set for the explorer (index.html)
    assets/*.png         loss curves, samples, reconstructions, latent map, manifold
    assets/metrics.json  final numbers quoted in the README
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from vae import VAE, Adam, load_splits

ROOT = Path(__file__).parent
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def evaluate(model, X, n_draws=10, seed=123):
    """Average (loss, recon, kl) over several reparameterisation draws."""
    rng = np.random.default_rng(seed)
    vals = [model.loss(X, rng.standard_normal((len(X), model.latent)).astype(np.float32)) for _ in range(n_draws)]
    return [float(v) for v in np.mean(vals, axis=0)]


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def tile(images, rows, cols, pad=1):
    """images: (n, 8, 8) -> one big array with white gutters."""
    H = rows * (8 + pad) + pad
    W = cols * (8 + pad) + pad
    out = np.zeros((H, W))
    for k, im in enumerate(images[: rows * cols]):
        r, c = divmod(k, cols)
        out[pad + r * (8 + pad): pad + r * (8 + pad) + 8, pad + c * (8 + pad): pad + c * (8 + pad) + 8] = im
    return out


def make_plots(hist, model, X_te, y_te, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # --- loss curves -------------------------------------------------------
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), dpi=130)
    for ax, key, title in zip(axes, ("loss", "recon", "kl"),
                              ("Negative ELBO (nats / digit)", "Reconstruction (BCE)", "KL divergence")):
        tr, te = hist[f"train_{key}"], hist[f"test_{key}"]
        ax.plot(ep, tr, color=BLUE, lw=2)
        ax.plot(ep, te, color=ORANGE, lw=2)
        lo, hi = ax.get_ylim()
        gap = 0.04 * (hi - lo)
        up = 1 if te[-1] >= tr[-1] else -1
        ax.annotate("train", (ep[-1], tr[-1] - up * gap), xytext=(4, 0), textcoords="offset points", color=INK, va="center", fontsize=9)
        ax.annotate("test", (ep[-1], te[-1] + up * gap), xytext=(4, 0), textcoords="offset points", color=INK, va="center", fontsize=9)
        ax.set_title(title, color=INK, loc="left", fontsize=11)
        ax.set_xlabel("epoch", color=INK2)
        ax.set_xlim(0, ep[-1] * 1.13)
        style_axes(ax)
    axes[0].set_ylim(top=np.percentile(hist["test_loss"], 99))
    axes[1].set_ylim(top=np.percentile(hist["test_recon"], 99))
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png")
    plt.close(fig)

    # --- new digits sampled from the prior -----------------------------------
    rng = np.random.default_rng(7)
    samples = model.sample(80, rng).reshape(-1, 8, 8)
    fig, ax = plt.subplots(figsize=(8, 2.9), dpi=130)
    ax.imshow(tile(samples, 5, 16), cmap="gray_r", vmin=0, vmax=1)
    ax.set_axis_off()
    ax.set_title("80 new digits: z ~ N(0, I), decoded", color=INK, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "samples.png")
    plt.close(fig)

    # --- reconstructions ---------------------------------------------------
    idx = np.concatenate([np.nonzero(y_te == d)[0][:2] for d in range(10)])
    mu, _ = model.encode(X_te[idx])
    rec = model.decode(mu)
    fig, axes2 = plt.subplots(2, 1, figsize=(8, 2.5), dpi=130)
    for ax, ims, lab in zip(axes2, (X_te[idx], rec), ("test input", "reconstruction")):
        ax.imshow(tile(ims.reshape(-1, 8, 8), 1, 20), cmap="gray_r", vmin=0, vmax=1)
        ax.set_axis_off()
        ax.set_title(lab, color=INK2, loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "reconstructions.png")
    plt.close(fig)

    if model.latent != 2:
        return

    # --- latent map of the test set ---------------------------------------
    mu, _ = model.encode(X_te)
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=130)
    for d in range(10):
        pts = mu[y_te == d]
        for x, y in pts:
            ax.text(x, y, str(d), color=BLUE, alpha=0.55, fontsize=8, ha="center", va="center")
        cx, cy = np.median(pts, axis=0)
        ax.text(cx, cy, str(d), color=INK, fontsize=16, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=INK2, lw=0.6))
    lim = 3.0
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("z₁", color=INK2); ax.set_ylabel("z₂", color=INK2)
    ax.set_title(f"Test digits encoded to the 2-D latent space (n={len(y_te)})\nsmall: each digit's mean μ · boxed: class median",
                 color=INK, loc="left", fontsize=10)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out / "latent_space.png")
    plt.close(fig)

    # --- decoded manifold ---------------------------------------------------
    n = 15
    grid = np.linspace(-2.5, 2.5, n)
    zz = np.array([[x, y] for y in grid[::-1] for x in grid], dtype=np.float32)
    ims = model.decode(zz).reshape(-1, 8, 8)
    fig, ax = plt.subplots(figsize=(5.6, 5.6), dpi=130)
    ax.imshow(tile(ims, n, n, pad=2), cmap="gray_r", vmin=0, vmax=1)
    ticks = [2 + k * 10 + 4 for k in range(0, n, 7)]
    ax.set_xticks(ticks, [f"{grid[k]:.1f}" for k in range(0, n, 7)])
    ax.set_yticks(ticks, [f"{grid[::-1][k]:.1f}" for k in range(0, n, 7)])
    ax.set_xlabel("z₁", color=INK2); ax.set_ylabel("z₂", color=INK2)
    ax.tick_params(colors=INK2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Decoder output over a 15×15 grid of z", color=INK, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "manifold.png")
    plt.close(fig)


def export_js(model, path, X_te, y_te, meta):
    mu, _ = model.encode(X_te)
    r = lambda a: np.round(np.asarray(a, dtype=np.float64), 6).tolist()
    payload = {
        "config": model.config(),
        "decoder": [{"W": r(l.W), "b": r(l.b)} for l in model.dec.layers],
        "points": {"z": np.round(mu.astype(np.float64), 3).tolist(), "y": y_te.tolist()},
        "meta": meta,
    }
    with open(path, "w") as f:
        f.write("// Generated by train.py -- VAE decoder weights and encoded test digits for index.html.\n")
        f.write("window.VAE_MODEL = " + json.dumps(payload, separators=(",", ":")) + ";\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--latent", type=int, default=2)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=40, help="epochs of linear KL annealing 0 -> beta")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    (X_tr, y_tr), (X_te, y_te) = load_splits(seed=args.seed)
    model = VAE(latent=args.latent, beta=args.beta, seed=args.seed)
    opt = Adam(model, lr=args.lr)
    rng = np.random.default_rng(args.seed)
    print(f"train {len(X_tr)}  test {len(X_te)}  params {model.n_params():,}  latent {args.latent}")

    hist = {f"{s}_{k}": [] for s in ("train", "test") for k in ("loss", "recon", "kl")}
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.beta = args.beta * min(1.0, epoch / max(1, args.warmup))
        opt.lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (epoch - 1) / args.epochs)))
        perm = rng.permutation(len(X_tr))
        for i in range(0, len(perm), args.batch):
            model.loss(X_tr[perm[i:i + args.batch]])
            model.backward()
            opt.step()
        # always report the true (beta = target) objective so curves are comparable
        b = model.beta; model.beta = args.beta
        for split, X in (("train", X_tr), ("test", X_te)):
            for k, v in zip(("loss", "recon", "kl"), evaluate(model, X)):
                hist[f"{split}_{k}"].append(v)
        model.beta = b
        if epoch % 25 == 0 or epoch == 1:
            print(f"epoch {epoch:4d}  train -ELBO {hist['train_loss'][-1]:.2f}  "
                  f"test -ELBO {hist['test_loss'][-1]:.2f} (recon {hist['test_recon'][-1]:.2f}, KL {hist['test_kl'][-1]:.2f})")
    secs = time.time() - t0
    model.beta = args.beta

    model.save(ROOT / "vae.npz")
    metrics = {
        "params": int(model.n_params()), "latent": args.latent, "epochs": args.epochs,
        "train_seconds": round(secs, 1),
        "test_neg_elbo": round(hist["test_loss"][-1], 2), "test_recon": round(hist["test_recon"][-1], 2),
        "test_kl": round(hist["test_kl"][-1], 2), "train_neg_elbo": round(hist["train_loss"][-1], 2),
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
    }
    print(json.dumps(metrics))
    out = ROOT / "assets"
    out.mkdir(exist_ok=True)
    make_plots(hist, model, X_te, y_te, out)
    (out / "metrics.json").write_text(json.dumps({**metrics, "history": hist}, indent=1))
    if args.latent == 2:
        export_js(model, ROOT / "vae_model.js", X_te, y_te, metrics)


if __name__ == "__main__":
    main()
