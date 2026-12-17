"""Check NVN polygon state uses the byte layout used by the guest API.

The NVN state object is four bytes: cull, front-face, polygon mode, offset enables.
A C bit-field declaration put ``mode`` in bits 3..4 of byte zero, so the replay
read every guest FILL state as POINT and rendered regular dotted/wire patterns.
No game or GPU is needed.

How: python -I -B tests/test_nvn_polygon_layout.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
text = (ROOT / "gpu/render/rx_nvn.h").read_text(encoding="utf-8")
expected = "typedef struct { uint8_t cull, front, mode, offset_en; } nvn_poly_st;"
if expected not in text:
    raise SystemExit("FAIL: nvn_poly_st is not the NVN byte layout (cull, front, mode, offset)")
if "uint32_t cull : 2, front : 1, mode : 2, offset_en : 3" in text:
    raise SystemExit("FAIL: nvn_poly_st still uses the incompatible packed bit-field layout")

draw = (ROOT / "gpu/vk/vk_draw.cpp").read_text(encoding="utf-8")
if "constexpr uint32_t kNotesFormat = 2;" not in draw:
    raise SystemExit("FAIL: kNotesFormat was not raised after changing NvnState's held layout")
print("PASS: NVN polygon state byte layout and note format are updated")
