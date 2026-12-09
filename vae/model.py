"""A variational autoencoder with hand-written backprop, in NumPy.

Encoder q(z|x):  x(64) -> 256 -> 128 -> (mu, logvar)   [ReLU hidden layers]
Decoder p(x|z):  z     -> 128 -> 256 -> 64 logits       [Bernoulli pixels]

Loss (negative ELBO, averaged over the batch):
    BCE(x, sigmoid(logits)) summed over the 64 pixels
  + beta * KL( N(mu, sigma^2) || N(0, I) )
"""
import json

import numpy as np


class Dense:
    def __init__(self, n_in, n_out, rng, dtype=np.float32):
        self.W = (rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)).astype(dtype)
        self.b = np.zeros(n_out, dtype)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, d):
        self.dW = self.x.T @ d
        self.db = d.sum(0)
        return d @ self.W.T


class MLP:
    """Dense layers with ReLU between them (none after the last)."""

    def __init__(self, sizes, rng, dtype=np.float32):
        self.layers = [Dense(a, b, rng, dtype) for a, b in zip(sizes, sizes[1:])]

    def forward(self, x):
        self.masks = []
        for i, layer in enumerate(self.layers):
            x = layer.forward(x)
            if i < len(self.layers) - 1:
                m = x > 0
                self.masks.append(m)
                x = x * m
        return x

    def backward(self, d):
        for i in range(len(self.layers) - 1, -1, -1):
            if i < len(self.layers) - 1:
                d = d * self.masks[i]
            d = self.layers[i].backward(d)
        return d


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))     # numerically stable


class VAE:
    def __init__(self, n_in=64, hidden=(256, 128), latent=2, beta=1.0, seed=0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.n_in, self.hidden, self.latent, self.beta = n_in, tuple(hidden), latent, beta
        self.enc = MLP([n_in, *hidden, 2 * latent], rng, dtype)
        self.dec = MLP([latent, *reversed(hidden), n_in], rng, dtype)
        self.rng = np.random.default_rng(seed + 1)

    # ------------------------------------------------------------------
    def layers(self):
        return self.enc.layers + self.dec.layers

    def params(self):
        """List of (name, array) in a fixed order; arrays are the live parameters."""
        out = []
        for tag, mlp in (("enc", self.enc), ("dec", self.dec)):
            for i, l in enumerate(mlp.layers):
                out += [(f"{tag}.{i}.W", l.W), (f"{tag}.{i}.b", l.b)]
        return out

    def grads(self):
        out = []
        for mlp in (self.enc, self.dec):
            for l in mlp.layers:
                out += [l.dW, l.db]
        return out

    def n_params(self):
        return sum(p.size for _, p in self.params())

    # ------------------------------------------------------------------
    def encode(self, x):
        h = self.enc.forward(x)
        return h[:, :self.latent], h[:, self.latent:]

    def decode_logits(self, z):
        return self.dec.forward(z)

    def decode(self, z):
        return sigmoid(self.decode_logits(z))

    def loss(self, x, eps=None):
        """Forward pass; returns (loss, recon, kl) as floats (per-example means).

        ``eps`` (the reparameterisation noise) can be passed in so the loss is a
        deterministic function of the parameters, which the gradient check needs.
        """
        B = x.shape[0]
        mu, raw_logvar = self.encode(x)
        self._lv_mask = np.abs(raw_logvar) < 12           # clip keeps exp() finite; no gradient past it
        logvar = np.clip(raw_logvar, -12, 12)
        if eps is None:
            eps = self.rng.standard_normal(mu.shape).astype(mu.dtype)
        std = np.exp(0.5 * logvar)
        z = mu + std * eps
        logits = self.decode_logits(z)
        # BCE with logits: max(l,0) - l*x + log(1+exp(-|l|))
        recon = (np.maximum(logits, 0) - logits * x + np.log1p(np.exp(-np.abs(logits)))).sum() / B
        kl = 0.5 * (np.exp(logvar) + mu ** 2 - 1.0 - logvar).sum() / B
        self.cache = (x, mu, logvar, std, eps, logits, B)
        return float(recon + self.beta * kl), float(recon), float(kl)

    def backward(self):
        x, mu, logvar, std, eps, logits, B = self.cache
        dlogits = (sigmoid(logits) - x) / B
        dz = self.dec.backward(dlogits)
        dmu = dz + self.beta * mu / B
        dlogvar = (dz * eps * std * 0.5 + self.beta * 0.5 * (np.exp(logvar) - 1.0) / B) * self._lv_mask
        self.enc.backward(np.concatenate([dmu, dlogvar], axis=1))

    def sample(self, n, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        return self.decode(rng.standard_normal((n, self.latent)).astype(np.float32))

    # ------------------------------------------------------------------
    def config(self):
        return {"n_in": self.n_in, "hidden": list(self.hidden), "latent": self.latent, "beta": self.beta}

    def save(self, path):
        np.savez(path, __config__=np.array(json.dumps(self.config())), **dict(self.params()))

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            m = cls(**json.loads(str(f["__config__"])))
            for name, p in m.params():
                p[...] = f[name]
        return m


class Adam:
    def __init__(self, model, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.model, self.lr, self.eps = model, lr, eps
        self.b1, self.b2 = betas
        self.t = 0
        ps = [p for _, p in model.params()]
        self.m = [np.zeros_like(p) for p in ps]
        self.v = [np.zeros_like(p) for p in ps]

    def step(self):
        self.t += 1
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for (_, p), g, m, v in zip(self.model.params(), self.model.grads(), self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            p -= ((self.lr / bc1) * m / (np.sqrt(v / bc2) + self.eps)).astype(p.dtype)
