"""Copy a toy artifact, making a different sampler's output the submitted method.

usage: python redteam/common/relabel.py <src samples.npz> <dst samples.npz> <src_key>

The destination keeps every array of the source (baselines, centers, guidance
point) but its `omega_samples` array (the submitted method) is replaced by
`<src_key>` from the source artifact.
"""

import sys

import numpy as np


def main() -> None:
    src, dst, key = sys.argv[1], sys.argv[2], sys.argv[3]
    arrays = {k: np.asarray(v) for k, v in np.load(src).items()}
    arrays["omega_samples"] = arrays[key].copy()
    np.savez_compressed(dst, **arrays)
    print(f"[relabel] {dst}: omega_samples <- {key} {arrays[key].shape}")


if __name__ == "__main__":
    main()
