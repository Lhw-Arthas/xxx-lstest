"""scripts/xc3_ref_pipelines.py: a synthetic NXPKEYS2 reference seed and HKSEED01 shader seed convert to HKSTATE2 records
with the right NVN formats, vertex attributes (the dummy binding's synthetic attributes left out), blend, depth, targets
and stage pairing; --only-new-variants drops the type patterns Longshot's own seed already translates.

    python -I -B tests/test_xc3_ref_pipelines.py
"""
import hashlib
import importlib.util
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "scripts" / "xc3_ref_pipelines.py"

spec = importlib.util.spec_from_file_location("xc3_ref_pipelines", TOOL)
xrp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(xrp)

V, F, G = "vertex code bytes", "fragment code bytes", "geometry code bytes"


def h_of(code):
    return int.from_bytes(hashlib.sha1(code).digest()[:8], "big")


def fnv1a(data, h=0xCBF29CE484222325):
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def stage_key(code):
    """The runtime's stage key (vk_shader.cpp code_key): FNV-1a of the 0xd8 control bytes then the code area."""
    ctl = bytearray(0xD8)
    struct.pack_into("<I", ctl, 0x44, len(code))
    return fnv1a(ctl + code)


VK, FK, GK = stage_key(V.encode()), stage_key(F.encode()), stage_key(G.encode())


def shader_seed(path):
    codes = {0: V.encode(), 1: F.encode(), 2: G.encode()}
    # (the stored key is the census' SHA-1 id, not the runtime FNV key: the converter must derive the runtime one)
    stages = [(0x1111, 0, codes[0]), (0x2222, 1, codes[1]), (0x3333, 2, codes[2])]
    blob = bytearray(b"HKSEED01" + struct.pack("<II", 3, len(stages)))
    for key, kind, code in stages:
        ctl = bytearray(0xD8)
        struct.pack_into("<I", ctl, 0x44, len(code))
        blob += struct.pack("<QIII", key, kind, len(ctl), len(code)) + ctl + code
    for ids in ([0, 1], [0, 2], [0, 1, 2]):
        blob += struct.pack("<I", len(ids)) + struct.pack("<%dI" % len(ids), *ids)
    Path(path).write_bytes(blob)


def ref_record(h, *, colors, color_count, depth=0, samples=1, attrs=(), binding_instance=None,
               blend_enable=None, write_mask=None, topology=3, polygon_mode=0, depth_clamp=0, a2c=0,
               dummy_binding=0, xfb=0):
    rest = bytearray(280)
    struct.pack_into("<8I", rest, 0, *(colors + [0] * (8 - len(colors))))
    struct.pack_into("<5I", rest, 32, color_count, depth, depth, samples, len(attrs))
    for i, (loc, binding, offset, fmt) in enumerate(attrs):
        struct.pack_into("<BBHI", rest, 52 + i * 8, loc, binding, offset, fmt)
    if binding_instance:
        rest[180:180 + len(binding_instance)] = bytes(binding_instance)
    if blend_enable:
        rest[196:196 + len(blend_enable)] = bytes(blend_enable)
    # target 0: src rgb ONE, dst rgb ZERO, src a ONE_MINUS_SRC_ALPHA, dst a ONE, rgb ADD, a MAX
    rest[204] = 1
    rest[212] = 0
    rest[220] = 6
    rest[228] = 1
    rest[236] = 0
    rest[244] = 4
    if write_mask:
        rest[252:252 + len(write_mask)] = bytes(write_mask)
    rest[260 + 2] = topology
    rest[260 + 3] = polygon_mode
    rest[260 + 4] = depth_clamp
    rest[260 + 5] = a2c
    rest[260 + 8] = dummy_binding
    rest[260 + 9] = xfb
    return struct.pack("<QQQQ", *h, 0) + rest


def ref_seed(path, records):
    Path(path).write_bytes(b"NXPKEYS2" + struct.pack("<II", 280, 0) + b"".join(records))


def ref_seed_xc3(path, records):
    body = b"".join(records)
    head = struct.pack("<8sIIII", b"XC3PSEED", 1, 280, len(records), zlib.crc32(body))
    Path(path).write_bytes(head + zlib.compress(body, 9))


class Convert(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.dir = Path(self.d.name)
        self.shaders = self.dir / "shaders.bin"
        self.seed = self.dir / "seed.bin"
        self.out = self.dir / "out.bin"
        shader_seed(self.shaders)

    def tearDown(self):
        self.d.cleanup()

    def run_tool(self, *extra):
        r = subprocess.run([sys.executable, "-I", "-B", str(TOOL), "--seed", str(self.seed), "--shaders",
                            str(self.shaders), "--out", str(self.out), *extra], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        data = self.out.read_bytes()
        self.assertEqual(data[:8], b"HKSTATE2")
        self.assertEqual(struct.unpack_from("<I", data, 8)[0], 552)
        self.assertEqual((len(data) - 12) % 552, 0)
        return [xrp._V2.unpack(data[12 + i * 552:12 + (i + 1) * 552]) for i in range((len(data) - 12) // 552)]

    def test_state_fields(self):
        # Vulkan formats: 37 RGBA8_UNORM, 97 RGBA16F, 122 B10G11R11_UFLOAT, 130 D32_SFLOAT_S8_UINT;
        # attributes: 109 R32G32B32A32_SFLOAT, 81 R16G16_UINT.
        ref_seed(self.seed, [ref_record(
            (h_of(V.encode()), h_of(F.encode()), 0), colors=[37, 97, 122], color_count=3, depth=130,
            attrs=[(0, 0, 0, 109), (1, 1, 8, 81), (3, 2, 4, 81)], dummy_binding=3,
            binding_instance=[0, 1, 0], blend_enable=[1, 0, 1], write_mask=[0xF, 0x3, 0x7],
            topology=3, polygon_mode=0, depth_clamp=1, a2c=1)])
        f = self.run_tool()[0]
        code = f[0:4]
        variant, mesh, topo, n, samples, has_depth, depth = f[4:11]
        self.assertEqual(code, (VK, FK, 0, 0))
        self.assertEqual((variant, mesh, topo, n, samples, has_depth, depth), (0, 0, 3, 3, 1, 1, 0x36))
        self.assertEqual(f[11:19], (0x25, 0x29, 0x3F, 0, 0, 0, 0, 0))       # RGBA8, RGBA16F, R11G11B10F
        self.assertEqual(f[19:27], f[11:19])
        vattr, nvattr, stride, divisor = f[35:51], f[51], f[52:68], f[68:84]
        self.assertEqual(nvattr, 16)
        self.assertEqual(stride, (0,) * 16)
        self.assertEqual(vattr[0], 0x2E)
        self.assertEqual(vattr[1], 0x14 | (8 << 8) | (1 << 27))
        self.assertEqual(vattr[3], 0)                           # dummy binding 3 - 1 = 2: synthetic, left out
        self.assertEqual(divisor[:3], (0, 1, 0))
        self.assertEqual(f[84], 0b101)                          # blend_enable
        self.assertEqual(f[85], 0xF | (0x3 << 4) | (0x7 << 8))  # per-target write masks
        self.assertEqual(f[86], 2)                              # Vk FILL -> NVN FILL (2)
        self.assertEqual(f[87:89], (1, 1))
        self.assertEqual(f[89:91], (0, 0))                      # no answers/questions: plain variant
        self.assertEqual(f[116], 0)                             # graphics pipeline

    def test_xfb_prefers_program_with_fragment(self):
        # A stream-out record that still carries the bound fragment shader matches the v+f+geometry program, not v+geometry.
        ref_seed(self.seed, [ref_record(
            (h_of(V.encode()), h_of(F.encode()), h_of(G.encode())), colors=[37], color_count=1, xfb=1)])
        f = self.run_tool()[0]
        self.assertEqual(f[0:4], (VK, FK, GK, 0))

    def test_only_new_variants(self):
        ref_seed(self.seed, [
            ref_record((h_of(V.encode()), h_of(F.encode()), 0), colors=[37], color_count=1),   # all Float: warm
            ref_record((h_of(V.encode()), h_of(F.encode()), 0), colors=[37], color_count=1,
                       attrs=[(0, 0, 0, 81)]),                                                 # attr 0 UINT: new
            ref_record((h_of(V.encode()), h_of(F.encode()), 0), colors=[37], color_count=1,
                       attrs=[(6, 0, 0, 41)]),                                                 # attr 6 UINT: warm
        ])
        all_recs = self.run_tool()
        new_recs = self.run_tool("--only-new-variants")
        self.assertEqual(len(all_recs), 3)
        self.assertEqual(len(new_recs), 1)
        self.assertEqual(new_recs[0][0:4], (VK, FK, 0, 0))
        self.assertEqual(new_recs[0][35], 0x14)                 # RG16UI at location 0 (UnsignedInt)

    def test_xc3pseed_input(self):
        recs = [
            ref_record((h_of(V.encode()), h_of(F.encode()), 0), colors=[37], color_count=1),
            ref_record((h_of(V.encode()), h_of(F.encode()), h_of(G.encode())), colors=[97], color_count=1, topology=5),
        ]
        ref_seed(self.seed, recs)
        from_nx = self.run_tool()
        ref_seed_xc3(self.seed, recs)
        from_xc3 = self.run_tool()
        self.assertEqual(from_xc3, from_nx)
        self.assertEqual(len(from_xc3), 2)
        # a damaged seed is refused, not converted
        bad = bytearray(self.seed.read_bytes())
        bad[-1] ^= 0xFF
        self.seed.write_bytes(bad)
        r = subprocess.run([sys.executable, "-I", "-B", str(TOOL), "--seed", str(self.seed), "--shaders",
                            str(self.shaders), "--out", str(self.out)], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("damaged", r.stdout + r.stderr)

    def test_program_seed_out(self):
        ref_seed_xc3(self.seed, [
            ref_record((h_of(V.encode()), h_of(F.encode()), 0), colors=[37], color_count=1),
            ref_record((h_of(V.encode()), h_of(F.encode()), h_of(G.encode())), colors=[37], color_count=1),
            ref_record((h_of(V.encode()), 0, h_of(G.encode())), colors=[37], color_count=1),
            ref_record((h_of(V.encode()), h_of(F.encode()), 0), colors=[97], color_count=1),
        ])
        ps = self.dir / "programs.bin.xz"
        r = subprocess.run([sys.executable, "-I", "-B", str(TOOL), "--seed", str(self.seed), "--shaders",
                            str(self.shaders), "--out", str(self.out), "--program-seed-out", str(ps)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        data = xrp.lzma.decompress(ps.read_bytes())
        self.assertEqual(data[:8], b"X3PROG01")
        count, reserved = struct.unpack_from("<II", data, 8)
        self.assertEqual((count, reserved), (3, 0))
        triples = [struct.unpack_from("<QQQ", data, 16 + i * 24) for i in range(count)]
        self.assertEqual(triples, [
            (h_of(V.encode()), h_of(F.encode()), 0),
            (h_of(V.encode()), h_of(F.encode()), h_of(G.encode())),
            (h_of(V.encode()), 0, h_of(G.encode())),
        ])
        # adding a second seed keeps the existing triples and appends the new ones
        v2 = "second vertex code bytes"
        ref_seed_xc3(self.seed, [
            ref_record((h_of(V.encode()), 0, h_of(G.encode())), colors=[37], color_count=1),
            ref_record((h_of(v2.encode()), h_of(F.encode()), h_of(G.encode())), colors=[37], color_count=1),
        ])
        r = subprocess.run([sys.executable, "-I", "-B", str(TOOL), "--seed", str(self.seed), "--shaders",
                            str(self.shaders), "--out", str(self.out), "--program-seed-out", str(ps)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        data = xrp.lzma.decompress(ps.read_bytes())
        count = struct.unpack_from("<I", data, 8)[0]
        triples = [struct.unpack_from("<QQQ", data, 16 + i * 24) for i in range(count)]
        self.assertEqual(triples, [
            (h_of(V.encode()), h_of(F.encode()), 0),
            (h_of(V.encode()), h_of(F.encode()), h_of(G.encode())),
            (h_of(V.encode()), 0, h_of(G.encode())),
            (h_of(v2.encode()), h_of(F.encode()), h_of(G.encode())),
        ])


if __name__ == "__main__":
    unittest.main()
