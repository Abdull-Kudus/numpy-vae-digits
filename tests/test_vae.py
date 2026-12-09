"""Gradient check and behavioural tests for the NumPy VAE."""
import numpy as np
import pytest

from vae import VAE, Adam, load_splits, sigmoid


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    model = VAE(n_in=12, hidden=(10, 7), latent=3, beta=0.7, seed=3, dtype=np.float64)
    x = rng.random((5, 12))
    eps = rng.standard_normal((5, 3))          # fixed noise -> deterministic loss
    model.loss(x, eps)
    model.backward()
    worst = 0.0
    for (name, p), g in zip(model.params(), model.grads()):
        num = np.zeros_like(p)
        flat, nflat = p.reshape(-1), num.reshape(-1)
        for i in range(flat.size):
            old = flat[i]
            flat[i] = old + 1e-6; lp = model.loss(x, eps)[0]
            flat[i] = old - 1e-6; lm = model.loss(x, eps)[0]
            flat[i] = old
            nflat[i] = (lp - lm) / 2e-6
        rel = np.linalg.norm(num - g) / max(1e-12, np.linalg.norm(num) + np.linalg.norm(g))
        worst = max(worst, rel)
        assert rel < 1e-6, (name, rel)


def test_kl_is_zero_at_the_prior():
    m = VAE(latent=2, dtype=np.float64)
    x = np.random.default_rng(0).random((4, 64))
    # force the encoder output to exactly (mu=0, logvar=0)
    last = m.enc.layers[-1]
    last.W[...] = 0; last.b[...] = 0
    _, _, kl = m.loss(x, eps=np.zeros((4, 2)))
    assert kl == pytest.approx(0.0, abs=1e-12)


def test_sigmoid_is_stable():
    z = np.array([-1000.0, 0.0, 1000.0])
    np.testing.assert_allclose(sigmoid(z), [0.0, 0.5, 1.0])


def test_training_reduces_loss():
    (X, _), _ = load_splits()
    m = VAE(latent=2, seed=0)
    opt = Adam(m, lr=2e-3)
    rng = np.random.default_rng(0)
    first = np.mean([m.loss(X[:256])[0] for _ in range(3)])
    for _ in range(150):
        b = rng.choice(len(X), 64, replace=False)
        m.loss(X[b]); m.backward(); opt.step()
    last = np.mean([m.loss(X[:256])[0] for _ in range(3)])
    assert last < 0.7 * first


def test_save_load_roundtrip(tmp_path):
    a = VAE(latent=2, seed=0)
    a.save(tmp_path / "vae.npz")
    b = VAE.load(tmp_path / "vae.npz")
    z = np.random.default_rng(0).standard_normal((3, 2)).astype(np.float32)
    np.testing.assert_array_equal(a.decode(z), b.decode(z))
    assert b.config() == a.config()
