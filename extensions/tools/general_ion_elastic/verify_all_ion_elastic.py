#!/usr/bin/env python3
"""Audit elastic/recoil binary layout, physical values, Water_75eV consistency and isotope coverage."""
import argparse
import struct
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]


def read_recoil(path: Path, expected_magic: bytes):
    with path.open("rb") as f:
        assert f.read(8) == expected_magic, f"{path}: bad magic"
        np_, ns, ne = struct.unpack("<3I", f.read(12))
        assert ns == 26, f"{path}: expected 26 materials, got {ns}"
        keys = np.fromfile(f, "<i4", 2 * np_).reshape(np_, 2)
        se = np.fromfile(f, "<f4", ne)
        sp = np.fromfile(f, "<f4", np_ * 26 * ne).reshape(np_, 26, ne)
        assert not f.read(1), f"{path}: trailing bytes"
    assert len(set(map(tuple, keys))) == np_ and np.all(np.diff(se) > 0)
    assert np.all(np.isfinite(sp) & (sp > 0))
    return keys, se, sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=REPO / "data/medium")
    a = ap.parse_args()

    p = a.data / "nuclear_elastic_all_ion.bin"
    with p.open("rb") as f:
        assert f.read(8) == b"ELBANK01"
        version, np_, ns, nt, ne, nq = struct.unpack("<6I", f.read(24))
        assert (version, np_, ns, nt) == (1, 18, 26, 13)
        masses = np.fromfile(f, "<f8", 18)
        e = np.fromfile(f, "<f4", ne)
        r = np.fromfile(f, "<f4", 18 * 26 * 13 * ne).reshape(18, 26, 13, ne)
        samples = np.fromfile(
            f, dtype=[("fraction", "<f4"), ("mass", "<f4"), ("a", "<u4")], count=18 * 13 * ne * nq
        ).reshape(18, 13, ne, nq)
        assert not f.read(1)
    assert np.all(np.isfinite(masses) & (masses > 0)) and np.all(np.diff(e) > 0)
    assert np.all(np.isfinite(r) & (r >= 0))
    assert np.all(np.isfinite(samples["fraction"]) & (samples["fraction"] >= 0) & (samples["fraction"] <= 1))
    for i in range(18):
        for t in range(13):
            active = np.any(r[i, :, t, :] > 0, axis=0)
            assert np.all(samples["a"][i, t, active] > 0)

    kp, ep, vp = read_recoil(a.data / "recoil_stopping_total_proton.bin", b"ELRSP001")
    kc, ec, vc = read_recoil(a.data / "recoil_stopping_total_carbon.bin", b"ELRSP001")
    kl, el, vl = read_recoil(a.data / "recoil_stopping_electronic_let.bin", b"LERSP001")

    assert np.array_equal(kp, kc) and np.array_equal(kp, kl), "Recoil isotope key mismatch"
    assert np.array_equal(ep, ec) and np.array_equal(ep, el), "Recoil energy grid mismatch"
    max_pc = float(np.max(np.abs(vp - vc) / np.maximum(vp, vc)))
    assert max_pc <= 1.0e-5, f"Proton/carbon recoil total stopping mismatch: max_rel={max_pc}"
    assert np.all(vl <= vp * (1.0 + 1.0e-5)), "Electronic LET exceeds total_proton recoil stopping"
    assert np.all(vl <= vc * (1.0 + 1.0e-5)), "Electronic LET exceeds total_carbon recoil stopping"

    key_set = set(map(tuple, kp))
    for t, z in enumerate((1, 6, 7, 8, 12, 15, 16, 17, 18, 20, 11, 19, 22)):
        for A in np.unique(samples["a"][:, t]):
            if A:
                assert (z, int(A)) in key_set, (z, int(A))

    print(
        f"PASS: 18 elastic projectiles, 26 materials, 13 targets, {len(e)} energy nodes, {nq} samples/node; "
        f"{len(kp)} recoil isotopes; electronic<=total & Water_75eV consistency verified (max_pc_rel={max_pc:.2e})"
    )


if __name__ == "__main__":
    main()
