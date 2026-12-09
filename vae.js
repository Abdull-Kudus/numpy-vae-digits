// VAE decoder forward pass in plain JavaScript (mirrors vae/model.py).
// Browser: window.VAEJS.decode(model, [z1, z2]); Node: require("./vae.js").decode(...)
(function (root) {
  "use strict";

  function dense(x, W, b) {
    const out = Float64Array.from(b);
    for (let i = 0; i < x.length; i++) {
      const xi = x[i];
      if (xi === 0) continue;
      const row = W[i];
      for (let j = 0; j < out.length; j++) out[j] += xi * row[j];
    }
    return out;
  }

  // z: latent vector -> 64 pixel intensities in [0, 1]
  function decode(model, z) {
    const layers = model.decoder;
    let x = Float64Array.from(z);
    layers.forEach((l, i) => {
      x = dense(x, l.W, l.b);
      if (i < layers.length - 1) for (let k = 0; k < x.length; k++) if (x[k] < 0) x[k] = 0;
    });
    return Array.from(x, (v) => 0.5 * (1 + Math.tanh(0.5 * v)));   // sigmoid
  }

  const api = { decode, dense };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.VAEJS = api;
})(typeof window !== "undefined" ? window : this);
