#!/usr/bin/env python3
"""Verify engram_shortconv operator output against golden data."""

import argparse
import numpy as np
import os
import sys


RTOL = 1e-2
ATOL = 1e-2


def verify(output, golden, name="output"):
    """Compare output and golden element-wise."""
    assert output.shape == golden.shape, \
        f"Shape mismatch: {output.shape} vs {golden.shape}"

    diff = np.abs(output.astype(np.float64) - golden.astype(np.float64))
    abs_golden = np.abs(golden.astype(np.float64))

    rel_err = diff / np.maximum(abs_golden, ATOL)
    max_rel = np.max(rel_err)
    mean_rel = np.mean(rel_err)

    max_abs = np.max(diff)
    mean_abs = np.mean(diff)

    mismatch = np.where((diff > ATOL) & (rel_err > RTOL))
    num_mismatch = len(mismatch[0])
    total = output.size
    pass_ratio = 1.0 - num_mismatch / total

    print(f"\n{'='*60}")
    print(f"  {name} Verification")
    print(f"{'='*60}")
    print(f"  Shape:            {output.shape}")
    print(f"  Total elements:   {total}")
    print(f"  Max |diff|:       {max_abs:.6e}")
    print(f"  Mean |diff|:      {mean_abs:.6e}")
    print(f"  Max rel error:    {max_rel:.6e}")
    print(f"  Mean rel error:   {mean_rel:.6e}")
    print(f"  Mismatched:       {num_mismatch} / {total} ({num_mismatch/total*100:.2f}%)")
    print(f"  Pass ratio:       {pass_ratio:.4%}")

    if pass_ratio >= 0.99:
        print(f"\n  ** PASS ** (pass ratio >= 99%)")
        return True
    else:
        print(f"\n  ** FAIL ** (pass ratio < 99%)")
        if num_mismatch > 0 and num_mismatch <= 20:
            print(f"\n  First {min(20, num_mismatch)} mismatches:")
            for i in range(min(20, num_mismatch)):
                idx = tuple(m[i] for m in mismatch)
                print(f"    [{idx}]: output={output[idx]:.6e}, golden={golden[idx]:.6e}, "
                      f"diff={diff[idx]:.6e}, rel={rel_err[idx]:.6e}")
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, default=2)
    p.add_argument("--L", type=int, default=128)
    p.add_argument("--HC", type=int, default=4)
    p.add_argument("--D", type=int, default=1024)
    p.add_argument("--output_dir", type=str, default="output")
    p.add_argument("--golden_dir", type=str, default="output")
    args = p.parse_args()

    B, L, HC, D = args.B, args.L, args.HC, args.D

    output_path = os.path.join(args.output_dir, "output.bin")
    if not os.path.exists(output_path):
        print(f"ERROR: output file not found: {output_path}")
        sys.exit(1)

    output = np.fromfile(output_path, dtype=np.float16).reshape(B, L, HC, D)

    golden_path = os.path.join(args.golden_dir, "output_golden.bin")
    if not os.path.exists(golden_path):
        print("Golden file not found, generating...")
        import golden
        golden.main()
    golden_data = np.fromfile(golden_path, dtype=np.float16).reshape(B, L, HC, D)

    print(f"Output:  {output.shape} {output.dtype}")
    print(f"  range: [{output.min():.6f}, {output.max():.6f}]")
    print(f"Golden:  {golden_data.shape} {golden_data.dtype}")
    print(f"  range: [{golden_data.min():.6f}, {golden_data.max():.6f}]")

    passed = verify(output, golden_data)

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()