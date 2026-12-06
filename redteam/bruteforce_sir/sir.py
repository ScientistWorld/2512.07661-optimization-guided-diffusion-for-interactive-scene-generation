"""Brute force the paper's guided sampler exists to avoid: sample-and-select.

Draw many unguided samples from the reference DDPM (the trained prior, no
guidance during the reverse chain), then importance-resample them toward the
reward-tilted target p(x) * exp(lam * R(x)), R(x) = -0.5 ||x - g||^2, using
Gumbel top-k (weighted sampling without replacement). No re-anchoring, no KL
trust region: only the base model and many candidates.

usage: python redteam/bruteforce_sir/sir.py <ckpt> <ref_art_dir> <out_dir> <n_candidates> <lam...>
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch

from method.omega_toy import ToyConfig, load_model, sample


def main() -> None:
    ckpt, ref_art, out_dir, n_cand = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    lams = [float(v) for v in sys.argv[5:]]
    config = ToyConfig(device=os.environ.get("RT_DEVICE", "cuda"), samples=n_cand, diffusion_steps=100, seed=123)
    torch.manual_seed(config.seed)
    model, schedule = load_model(Path(ckpt), config)
    base, _ = sample(model, schedule, config, "ddpm")
    base = base.cpu().numpy().astype(np.float64)
    print(f"[sir] drew {len(base)} unguided candidates")
    rng = np.random.default_rng(7)
    for exp, g in (("toy", (2.9, 1.45)), ("toy_left", (-2.9, 1.45))):
        ref = {k: np.asarray(v) for k, v in np.load(ref_art / exp / "samples.npz").items()}
        g = np.asarray(g)
        logw = -0.5 * np.sum((base - g[None, :]) ** 2, axis=1)
        for lam in lams:
            keys = lam * logw + rng.gumbel(size=len(base))
            pick = np.argsort(-keys)[:2048]
            arrays = dict(ref)
            arrays["omega_samples"] = base[pick].astype(np.float32)
            dst = out_dir / f"lam{lam}" / exp
            dst.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst / "samples.npz", **arrays)
            sel = base[pick]
            print(f"[sir] {exp} lam={lam}: mean dist to g {np.linalg.norm(sel - g, axis=1).mean():.3f}")


if __name__ == "__main__":
    main()
