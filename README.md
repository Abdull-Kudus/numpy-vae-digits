# numpy-vae-digits

A variational autoencoder written from scratch in NumPy (no PyTorch, no TensorFlow), trained on CPU on scikit-learn's 8×8 handwritten digits. It compresses each digit into a 2-D latent code, generates new digits by decoding random points, and comes with an interactive latent-space explorer you can host on GitHub Pages.

![New digits sampled from the prior](assets/samples.png)

## Results

| | |
|---|---|
| Parameters | 99,908 |
| Latent dimensions | 2 |
| Held-out negative ELBO | **24.46 nats / digit** (reconstruction 21.17 + KL 3.29) |
| Training negative ELBO | 23.35 nats / digit |
| Training time | 38 s on 2 CPU cores (400 epochs) |

The model trains on 1,527 digits and is evaluated on a stratified held-out set of 270. Each figure is an average over 10 reparameterisation draws. The reconstruction term is binary cross-entropy against the grey-level targets, so it has a non-zero floor: even a perfect decoder could not drive it to 0.

![Loss curves](assets/loss_curve.png)

**Reconstructions** of two held-out examples per class, decoded from the encoder mean μ:

![Reconstructions](assets/reconstructions.png)

Most classes come back clearly. The two-number bottleneck shows on some 1s and 8s, which sit in a crowded part of the latent space and can decode as a neighbouring class.

**The latent space.** With only two latent dimensions the classes still separate into neighbourhoods: 0s on the left, 3s bottom-left, 6s top-right, and 1s, 4s and 7s on the right. The decoder sweeps smoothly between them.

<p float="left">
  <img src="assets/latent_space.png" width="48%" alt="Test digits in latent space">
  <img src="assets/manifold.png" width="50%" alt="Decoded latent grid">
</p>

## Latent-space explorer

![Explorer screenshot](assets/explorer.png)

`index.html` is a static page. It loads `vae_model.js` (decoder weights plus the encoded test set, written by `train.py`) and `vae.js`, a plain-JavaScript copy of the decoder.

- **Hover or drag** over the map to decode any point z. **Click** pins a point.
- **Sample z ~ N(0, I)** generates a brand-new digit from the prior, which is exactly how the README samples were made.
- **Tour** animates a path through the populated region.
- **Class chips** highlight where the encoder puts every test digit of one class.
- **Decoded grid behind** paints the decoder's output under the map.
- **Interpolate** decodes ten evenly spaced points on the straight line between two classes' median latent codes.

There is no build step or server, and the page also works when opened straight from disk.

**GitHub Pages:** push the repo, go to *Settings → Pages*, choose *Deploy from a branch*, pick `main` and `/ (root)`.

## Model

```
encoder  x(64) → Dense 256 → ReLU → Dense 128 → ReLU → Dense 4 → (μ, log σ²)
sample   z = μ + σ · ε,  ε ~ N(0, I)                       (reparameterisation trick)
decoder  z(2)  → Dense 128 → ReLU → Dense 256 → ReLU → Dense 64 → sigmoid
loss     Σ BCE(x, x̂)  +  β · KL(N(μ, σ²) ‖ N(0, I)),   averaged over the batch
```

The backward pass is written out by hand in [`vae/model.py`](vae/model.py). That includes the gradients through the sampling step and the closed-form KL term:

- ∂KL/∂μ = μ
- ∂KL/∂log σ² = ½(σ² − 1)

Training settings: Adam with learning rate 1e-3 on cosine decay (to 10%), batch size 64. The KL weight β is annealed linearly from 0 to 1 over the first 40 epochs to avoid posterior collapse. Curves always report the full β = 1 objective.

## Quick start

```bash
pip install -r requirements.txt
python train.py               # retrains, rewrites vae.npz, vae_model.js and assets/
python train.py --latent 8    # a bigger latent (figures only; the explorer needs 2-D)
python -m pytest              # 6 tests, about 1 s
```

Training is deterministic for a given `--seed`.

## Tests

| File | What it checks |
|---|---|
| `tests/test_vae.py` | Central-difference gradient check in float64 of the full negative ELBO, with noise ε held fixed, for every weight and bias (relative error < 1e-6). Also: KL is 0 at the prior; the sigmoid is stable at ±1000; 150 training steps cut the loss by more than 30%; save and load round-trips |
| `tests/test_js_parity.py` | `vae.js` + `vae_model.js` decode exactly like NumPy, to 1e-4 (skipped if Node.js is not installed) |

`scripts/check_page.py` is an optional end-to-end check. It opens `index.html` in headless Chromium (via Playwright, not in `requirements.txt`), decodes each class centre, reports any page errors and can save a screenshot.

## Layout

```
vae/                   NumPy model, Adam, data split
tests/                 pytest suite
train.py               training, evaluation, figures, JS export
index.html             latent-space explorer (GitHub Pages)
vae.js  vae_model.js   JS decoder + exported weights and encoded test set
vae.npz                trained NumPy weights
assets/                README figures and metrics.json (full training history)
```

## Licence

MIT. See [LICENSE](LICENSE).
