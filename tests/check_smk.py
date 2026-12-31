"""Verify the three SMK fields. For the constant fixture, also check against dose."""
from pathlib import Path
import argparse
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--constant", action="store_true", help="use tests/smk_constant.txt and dose.raw")
args = parser.parse_args()
smk = args.run / "smk"
weights = {"Ad": 4, "AdStar": 2, "An": .0625}
assert {p.name for p in smk.iterdir()} == {name + ext for name in weights for ext in (".mhd", ".raw")}
if args.constant:
    dose = np.fromfile(args.run / "dose.raw", dtype="<f4")
for name, weight in weights.items():
    header = (smk / (name + ".mhd")).read_text()
    assert "FieldUnits = Gy^2" in header
    field = np.fromfile(smk / (name + ".raw"), dtype="<f4")
    assert np.isfinite(field).all() and field.min() >= 0 and field.max() > 0
    if args.constant:
        np.testing.assert_allclose(field, weight * dose, rtol=1e-4, atol=0)
print(smk, "Ad, AdStar and An passed")
