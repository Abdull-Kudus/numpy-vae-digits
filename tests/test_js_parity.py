"""The browser decoder (vae.js + vae_model.js) must match NumPy.

Skipped when Node.js is not installed or the model has not been trained yet.
"""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from vae import VAE

ROOT = Path(__file__).resolve().parent.parent

NODE_SCRIPT = r"""
const fs = require("fs"), vm = require("vm");
const ctx = { window: {} };
vm.runInNewContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
const V = require(process.argv[2]);
const zs = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(zs.map((z) => V.decode(ctx.window.VAE_MODEL, z))));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.skipif(not (ROOT / "vae_model.js").exists(), reason="run train.py first")
def test_js_decoder_matches_numpy():
    model = VAE.load(ROOT / "vae.npz")
    z = np.random.default_rng(0).standard_normal((50, 2)).astype(np.float32) * 1.5
    res = subprocess.run(
        ["node", "-e", NODE_SCRIPT, str(ROOT / "vae_model.js"), str(ROOT / "vae.js")],
        input=json.dumps(z.tolist()), capture_output=True, text=True, check=True,
    )
    np.testing.assert_allclose(np.array(json.loads(res.stdout)), model.decode(z), atol=1e-4)
