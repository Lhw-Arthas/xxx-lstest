#!/usr/bin/env python3
"""Convert a reference XC3 pipeline seed (NXPKEYS2 or XC3PSEED) into Longshot HKSTATE2 graphics pipeline records.

The reference seed holds one record per pipeline its runtime drew: the three stage code hashes (SHA-1(code)'s first
eight bytes, big-endian: vertex, fragment, geometry), a uint-sampler mask and the raw `GraphicsKey` bytes after its
shader pointers. It holds no shader code and no shader texture answers. Longshot's own shader seed
(`longshot_shaders.bin`, HKSEED01) holds the game's stages and their program pairings; each stage code's SHA-1 matches
a reference hash, and Longshot keys a stage by FNV-1a(control) + FNV-1a(code).

Aionios-Native's tools/setup/pipelines.seed is the XC3PSEED form of the same records: an 8-byte magic, version, state
size, record count and CRC-32, then the zlib-compressed records. Both forms read the same.

`--program-seed-out` writes the seed's distinct (vertex, fragment, geometry) stage-hash triples as an X3PROG01 program
pairing seed (Longshot's assets/pipeline_states/xc3_program_seed.bin.xz), so the builder pairs stages whose `.ard`
program list does not name all of them. Triples an existing output file already holds are kept and new ones added.

This tool matches each reference record by its stage hashes to the Longshot programs that use those stages, converts
the formats and draw state back to Longshot's NVN form (attribute formats, colour/depth targets, blend, polygon mode),
and writes HKSTATE2 records with plain variants (variant 0, no texture answers or questions: the variant nothing bound
makes, each texture as its instruction declares it). Longshot's state list prepare then translates those program
variants (including input and colour output types its own three warm patterns do not cover) and notes their pipelines
before the first draw.

Only hashes, formats and draw state are converted: no shader code or game data. Inputs are read only.

    python -I scripts/xc3_ref_pipelines.py --seed <pipelines.seed> --shaders <longshot_shaders.bin> --out <list>
        [--program-seed-out <xc3_program_seed.bin.xz>] [--stats]
"""
import argparse
import collections
import hashlib
import lzma
import os
import struct
import zlib

MAGIC2 = b"HKSTATE2"
SIZE2 = 552
_V2 = struct.Struct("<4QQ6I8I8I8Q16II16I16I5III24I32s2I")
assert _V2.size == SIZE2

# NVN texture/attachment formats (gpu/render/nvn_api.h).
NVN_FORMAT = {
    "R8": 0x01, "R8SN": 0x02, "R8UI": 0x03, "R8I": 0x04,
    "R16F": 0x05, "R16": 0x06, "R16SN": 0x07, "R16UI": 0x08, "R16I": 0x09,
    "R32F": 0x0A, "R32UI": 0x0B, "R32I": 0x0C,
    "RG8": 0x0D, "RG8SN": 0x0E, "RG8UI": 0x0F, "RG8I": 0x10,
    "RG16F": 0x11, "RG16": 0x12, "RG16SN": 0x13, "RG16UI": 0x14, "RG16I": 0x15,
    "RG32F": 0x16, "RG32UI": 0x17, "RG32I": 0x18,
    "RGB8": 0x19, "RGB8SN": 0x1A, "RGB8UI": 0x1B, "RGB8I": 0x1C,
    "RGB16F": 0x1D, "RGB16": 0x1E, "RGB16SN": 0x1F, "RGB16UI": 0x20, "RGB16I": 0x21,
    "RGB32F": 0x22, "RGB32UI": 0x23, "RGB32I": 0x24,
    "RGBA8": 0x25, "RGBA8SN": 0x26, "RGBA8UI": 0x27, "RGBA8I": 0x28,
    "RGBA16F": 0x29, "RGBA16": 0x2A, "RGBA16SN": 0x2B, "RGBA16UI": 0x2C, "RGBA16I": 0x2D,
    "RGBA32F": 0x2E, "RGBA32UI": 0x2F, "RGBA32I": 0x30,
    "STENCIL8": 0x31, "DEPTH16": 0x32, "DEPTH24": 0x33, "DEPTH32F": 0x34,
    "DEPTH24_STENCIL8": 0x35, "DEPTH32F_STENCIL8": 0x36,
    "RGBX8_SRGB": 0x37, "RGBA8_SRGB": 0x38,
    "RGB10A2": 0x3D, "RGB10A2UI": 0x3E, "R11G11B10F": 0x3F, "RGB9E5F": 0x40,
    "RGB10A2SN": 0x69, "RGB10A2I": 0x6A, "RGB10A2_UI2F": 0x6B, "RGB10A2_I2F": 0x6C,
    "RGBX8": 0x6D, "RGBX8SN": 0x6E, "RGBX8UI": 0x6F, "RGBX8I": 0x70,
    "RGBX16F": 0x71, "RGBX16": 0x72, "RGBX16SN": 0x73, "RGBX16UI": 0x74, "RGBX16I": 0x75,
    "RGBX32F": 0x76, "RGBX32UI": 0x77, "RGBX32I": 0x78,
    "BGRX8": 0x99, "BGRA8": 0x9A, "BGRX8_SRGB": 0x9B, "BGRA8_SRGB": 0x9C,
}
# Vulkan VkFormat numeric values -> names (Vulkan 1.4.345 header; formats the seed can hold).
VK_FORMAT_NAME = {
    9: "R8_UNORM", 10: "R8_SNORM", 13: "R8_UINT", 14: "R8_SINT", 15: "R8_SRGB",
    16: "R8G8_UNORM", 17: "R8G8_SNORM", 20: "R8G8_UINT", 21: "R8G8_SINT", 22: "R8G8_SRGB",
    23: "R8G8B8_UNORM", 24: "R8G8B8_SNORM", 27: "R8G8B8_UINT", 28: "R8G8B8_SINT",
    37: "R8G8B8A8_UNORM", 38: "R8G8B8A8_SNORM", 41: "R8G8B8A8_UINT", 42: "R8G8B8A8_SINT", 43: "R8G8B8A8_SRGB",
    44: "B8G8R8A8_UNORM", 48: "B8G8R8A8_UINT", 49: "B8G8R8A8_SINT", 50: "B8G8R8A8_SRGB",
    64: "A2B10G10R10_UNORM_PACK32", 65: "A2B10G10R10_SNORM_PACK32", 68: "A2B10G10R10_UINT_PACK32",
    69: "A2B10G10R10_SINT_PACK32",
    70: "R16_UNORM", 71: "R16_SNORM", 74: "R16_UINT", 75: "R16_SINT", 76: "R16_SFLOAT",
    77: "R16G16_UNORM", 78: "R16G16_SNORM", 81: "R16G16_UINT", 82: "R16G16_SINT", 83: "R16G16_SFLOAT",
    84: "R16G16B16_UNORM", 85: "R16G16B16_SNORM", 88: "R16G16B16_UINT", 89: "R16G16B16_SINT", 90: "R16G16B16_SFLOAT",
    91: "R16G16B16A16_UNORM", 92: "R16G16B16A16_SNORM", 95: "R16G16B16A16_UINT", 96: "R16G16B16A16_SINT",
    97: "R16G16B16A16_SFLOAT",
    98: "R32_UINT", 99: "R32_SINT", 100: "R32_SFLOAT",
    101: "R32G32_UINT", 102: "R32G32_SINT", 103: "R32G32_SFLOAT",
    104: "R32G32B32_UINT", 105: "R32G32B32_SINT", 106: "R32G32B32_SFLOAT",
    107: "R32G32B32A32_UINT", 108: "R32G32B32A32_SINT", 109: "R32G32B32A32_SFLOAT",
    122: "B10G11R11_UFLOAT_PACK32", 123: "E5B9G9R9_UFLOAT_PACK32",
    124: "D16_UNORM", 125: "X8_D24_UNORM_PACK32", 126: "D32_SFLOAT", 127: "S8_UINT",
    129: "D24_UNORM_S8_UINT", 130: "D32_SFLOAT_S8_UINT",
}
VK_BY_NAME = {name: num for num, name in VK_FORMAT_NAME.items()}

# Vulkan vertex format -> NVN format (gpu/vk/draw_key.h vertex_format()). Where two NVN formats share a Vulkan format
# (RGBA8/RGBX8, RGBA16F/RGBX16F) the RGBA one is used; both have the same attribute_type_of and format.
VK_TO_NVN_VERTEX = {
    VK_BY_NAME["R8_UNORM"]: NVN_FORMAT["R8"], VK_BY_NAME["R8_SNORM"]: NVN_FORMAT["R8SN"],
    VK_BY_NAME["R8_UINT"]: NVN_FORMAT["R8UI"], VK_BY_NAME["R8_SINT"]: NVN_FORMAT["R8I"],
    VK_BY_NAME["R16_SFLOAT"]: NVN_FORMAT["R16F"], VK_BY_NAME["R16_UNORM"]: NVN_FORMAT["R16"],
    VK_BY_NAME["R16_SNORM"]: NVN_FORMAT["R16SN"], VK_BY_NAME["R16_UINT"]: NVN_FORMAT["R16UI"],
    VK_BY_NAME["R16_SINT"]: NVN_FORMAT["R16I"],
    VK_BY_NAME["R32_SFLOAT"]: NVN_FORMAT["R32F"], VK_BY_NAME["R32_UINT"]: NVN_FORMAT["R32UI"],
    VK_BY_NAME["R32_SINT"]: NVN_FORMAT["R32I"],
    VK_BY_NAME["R8G8_UNORM"]: NVN_FORMAT["RG8"], VK_BY_NAME["R8G8_SNORM"]: NVN_FORMAT["RG8SN"],
    VK_BY_NAME["R8G8_UINT"]: NVN_FORMAT["RG8UI"], VK_BY_NAME["R8G8_SINT"]: NVN_FORMAT["RG8I"],
    VK_BY_NAME["R16G16_SFLOAT"]: NVN_FORMAT["RG16F"], VK_BY_NAME["R16G16_UNORM"]: NVN_FORMAT["RG16"],
    VK_BY_NAME["R16G16_SNORM"]: NVN_FORMAT["RG16SN"], VK_BY_NAME["R16G16_UINT"]: NVN_FORMAT["RG16UI"],
    VK_BY_NAME["R16G16_SINT"]: NVN_FORMAT["RG16I"],
    VK_BY_NAME["R32G32_SFLOAT"]: NVN_FORMAT["RG32F"], VK_BY_NAME["R32G32_UINT"]: NVN_FORMAT["RG32UI"],
    VK_BY_NAME["R32G32_SINT"]: NVN_FORMAT["RG32I"],
    VK_BY_NAME["R8G8B8_UNORM"]: NVN_FORMAT["RGB8"], VK_BY_NAME["R8G8B8_SNORM"]: NVN_FORMAT["RGB8SN"],
    VK_BY_NAME["R8G8B8_UINT"]: NVN_FORMAT["RGB8UI"], VK_BY_NAME["R8G8B8_SINT"]: NVN_FORMAT["RGB8I"],
    VK_BY_NAME["R16G16B16_SFLOAT"]: NVN_FORMAT["RGB16F"], VK_BY_NAME["R16G16B16_UNORM"]: NVN_FORMAT["RGB16"],
    VK_BY_NAME["R16G16B16_SNORM"]: NVN_FORMAT["RGB16SN"], VK_BY_NAME["R16G16B16_UINT"]: NVN_FORMAT["RGB16UI"],
    VK_BY_NAME["R16G16B16_SINT"]: NVN_FORMAT["RGB16I"],
    VK_BY_NAME["R32G32B32_SFLOAT"]: NVN_FORMAT["RGB32F"], VK_BY_NAME["R32G32B32_UINT"]: NVN_FORMAT["RGB32UI"],
    VK_BY_NAME["R32G32B32_SINT"]: NVN_FORMAT["RGB32I"],
    VK_BY_NAME["R8G8B8A8_UNORM"]: NVN_FORMAT["RGBA8"], VK_BY_NAME["R8G8B8A8_SNORM"]: NVN_FORMAT["RGBA8SN"],
    VK_BY_NAME["R8G8B8A8_UINT"]: NVN_FORMAT["RGBA8UI"], VK_BY_NAME["R8G8B8A8_SINT"]: NVN_FORMAT["RGBA8I"],
    VK_BY_NAME["R16G16B16A16_SFLOAT"]: NVN_FORMAT["RGBA16F"], VK_BY_NAME["R16G16B16A16_UNORM"]: NVN_FORMAT["RGBA16"],
    VK_BY_NAME["R16G16B16A16_SNORM"]: NVN_FORMAT["RGBA16SN"], VK_BY_NAME["R16G16B16A16_UINT"]: NVN_FORMAT["RGBA16UI"],
    VK_BY_NAME["R16G16B16A16_SINT"]: NVN_FORMAT["RGBA16I"],
    VK_BY_NAME["R32G32B32A32_SFLOAT"]: NVN_FORMAT["RGBA32F"], VK_BY_NAME["R32G32B32A32_UINT"]: NVN_FORMAT["RGBA32UI"],
    VK_BY_NAME["R32G32B32A32_SINT"]: NVN_FORMAT["RGBA32I"],
    VK_BY_NAME["B10G11R11_UFLOAT_PACK32"]: NVN_FORMAT["R11G11B10F"],
    VK_BY_NAME["E5B9G9R9_UFLOAT_PACK32"]: NVN_FORMAT["RGB9E5F"],
    VK_BY_NAME["A2B10G10R10_UNORM_PACK32"]: NVN_FORMAT["RGB10A2"],
    VK_BY_NAME["A2B10G10R10_SNORM_PACK32"]: 0x69, VK_BY_NAME["A2B10G10R10_UINT_PACK32"]: NVN_FORMAT["RGB10A2UI"],
    VK_BY_NAME["A2B10G10R10_SINT_PACK32"]: 0x6A,
    VK_BY_NAME["B8G8R8A8_UNORM"]: NVN_FORMAT["BGRA8"], VK_BY_NAME["B8G8R8A8_SRGB"]: NVN_FORMAT["BGRA8_SRGB"],
}
# Vulkan format -> NVN target format (gpu/vk/vk_formats.cpp attachment_format()).
VK_TO_NVN_COLOR = dict(VK_TO_NVN_VERTEX)
VK_TO_NVN_COLOR.update({
    VK_BY_NAME["R8G8B8A8_SRGB"]: NVN_FORMAT["RGBA8_SRGB"],
    VK_BY_NAME["D16_UNORM"]: NVN_FORMAT["DEPTH16"], VK_BY_NAME["X8_D24_UNORM_PACK32"]: NVN_FORMAT["DEPTH24"],
    VK_BY_NAME["D32_SFLOAT"]: NVN_FORMAT["DEPTH32F"], VK_BY_NAME["S8_UINT"]: NVN_FORMAT["STENCIL8"],
    VK_BY_NAME["D24_UNORM_S8_UINT"]: NVN_FORMAT["DEPTH24_STENCIL8"],
    VK_BY_NAME["D32_SFLOAT_S8_UINT"]: NVN_FORMAT["DEPTH32F_STENCIL8"],
})
VK_TO_NVN_DEPTH = {
    VK_BY_NAME["D16_UNORM"]: NVN_FORMAT["DEPTH16"], VK_BY_NAME["X8_D24_UNORM_PACK32"]: NVN_FORMAT["DEPTH24"],
    VK_BY_NAME["D32_SFLOAT"]: NVN_FORMAT["DEPTH32F"], VK_BY_NAME["S8_UINT"]: NVN_FORMAT["STENCIL8"],
    VK_BY_NAME["D24_UNORM_S8_UINT"]: NVN_FORMAT["DEPTH24_STENCIL8"],
    VK_BY_NAME["D32_SFLOAT_S8_UINT"]: NVN_FORMAT["DEPTH32F_STENCIL8"],
}

# Shader::AttributeType (gpu/vk/vk_shader.cpp attribute_type_of): 0 Float, 1 SignedInt, 2 UnsignedInt, 3 SignedScaled,
# 4 UnsignedScaled.
NVN_ATTR_TYPE = {}
for _names, _type in (
        (("R8UI", "RG8UI", "RGB8UI", "RGBA8UI", "R16UI", "RG16UI", "RGB16UI", "RGBA16UI", "R32UI", "RG32UI",
          "RGB32UI", "RGBA32UI", "RGBX8UI", "RGBX16UI", "RGBX32UI", "RGB10A2UI"), 2),
        (("R8I", "RG8I", "RGB8I", "RGBA8I", "R16I", "RG16I", "RGB16I", "RGBA16I", "R32I", "RG32I", "RGB32I",
          "RGBA32I", "RGBX8I", "RGBX16I", "RGBX32I", "RGB10A2I"), 1)):
    for _n in _names:
        NVN_ATTR_TYPE[NVN_FORMAT[_n]] = _type
for _i in range(24):
    NVN_ATTR_TYPE[0x51 + _i] = 4 if _i % 2 == 0 else 3

# color_types_of()'s integer colour targets (VkFormat).
COLOR_UINT = {13, 20, 41, 74, 81, 95, 98, 101, 107, 68}
COLOR_SINT = {14, 21, 42, 75, 82, 96, 99, 102, 108}

# VkBlendFactor -> NVN_BLEND_FUNC (draw_key.h blend_factor()'s reverse), VkBlendOp -> NVN_BLEND_EQUATION,
# VkPolygonMode -> NVN polygon mode.
VK_TO_NVN_BLEND = {
    0: 0x01, 1: 0x02, 2: 0x03, 3: 0x04, 4: 0x09, 5: 0x0A, 6: 0x05, 7: 0x06, 8: 0x07, 9: 0x08,
    10: 0x61, 11: 0x62, 12: 0x63, 13: 0x64, 14: 0x0B, 15: 0x10, 16: 0x11, 17: 0x12, 18: 0x13,
}
VK_TO_NVN_EQ = {0: 0x01, 1: 0x02, 2: 0x03, 3: 0x04, 4: 0x05}
VK_TO_NVN_POLY = {0: 2, 1: 1, 2: 0}


def code_hash(code: bytes) -> int:
    """The reference's stage hash: SHA-1 of the code bytes, its first eight bytes big-endian."""
    return int.from_bytes(hashlib.sha1(code).digest()[:8], "big")


def code_key(ctl: bytes, code: bytes, end: int) -> int:
    """Longshot's runtime stage key (gpu/vk/vk_shader.cpp code_key): FNV-1a of the 0xd8 control bytes and the code area
    they size. The HKSEED01 stage header's stored u64 is the builder census' SHA-1 id instead, which the runtime never
    uses; state records must carry this key."""
    h = 0xCBF29CE484222325
    for b in ctl[:0xD8] + code[:end]:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def read_shader_seed(path):
    """Returns (by_kind_hash, programs): by_kind_hash[(kind, sha1)] = [fnv keys], programs = [(code triple, mesh)]."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"HKSEED01":
        raise SystemExit(f"{path}: not an HKSEED01 shader seed")
    nprograms, nstages = struct.unpack_from("<II", data, 8)
    at = 16
    stages = []
    by_kind_hash = collections.defaultdict(list)
    for _ in range(nstages):
        if at + 20 > len(data):
            raise SystemExit(f"{path}: stage table cut short")
        _stored_key, stage, csize, nbytes = struct.unpack_from("<QIII", data, at)
        at += 20
        ctl = data[at:at + csize]
        at += csize
        code = data[at:at + nbytes]
        at += nbytes
        if len(ctl) < 0xd8 or len(code) < nbytes:
            raise SystemExit(f"{path}: stage data cut short")
        end = struct.unpack_from("<I", ctl, 0x44)[0]
        if end > nbytes:
            continue
        kind = stage & 7
        key = code_key(ctl, code, end)
        stages.append((key, kind, code[:end]))
        by_kind_hash[(kind, code_hash(code[:end]))].append(key)
    programs = []
    for _ in range(nprograms):
        if at + 4 > len(data):
            raise SystemExit(f"{path}: program table cut short")
        n = struct.unpack_from("<I", data, at)[0]
        at += 4
        ids = struct.unpack_from("<%dI" % n, data, at)
        at += 4 * n
        kinds = set()
        triple = [0, 0, 0]
        header_only = False
        for idx in ids:
            key, kind, _code = stages[idx]
            kinds.add(kind)
            if kind in (0, 1, 2):
                triple[kind] = key
            elif kind == 5:
                header_only = True
        if kinds == {5} or header_only:
            continue   # compute (no graphics pipeline) / a header-only stage (made in play)
        programs.append((tuple(triple), 1 if (kinds & {3, 4, 6, 7}) else 0))
    return by_kind_hash, programs


REF_SEED_HEAD = struct.Struct("<8sIIII")   # XC3PSEED: magic, version, state bytes, records, crc32 of the records


def read_ref_seed(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] == b"XC3PSEED":
        if len(data) < REF_SEED_HEAD.size:
            raise SystemExit(f"{path}: the pipeline seed is damaged")
        magic, version, state, count, crc = REF_SEED_HEAD.unpack_from(data, 0)
        if magic != b"XC3PSEED" or version != 1 or state != 280:
            raise SystemExit(f"{path}: not a pipeline seed of this layout")
        rec_size = 32 + state
        try:
            d = zlib.decompressobj()
            body = d.decompress(data[REF_SEED_HEAD.size:], count * rec_size + 1)
        except zlib.error:
            raise SystemExit(f"{path}: the pipeline seed is damaged")
        if len(body) != count * rec_size or zlib.crc32(body) != crc:
            raise SystemExit(f"{path}: the pipeline seed is damaged")
        data = b"NXPKEYS2" + struct.pack("<II", state, 0) + body
    if data[:8] != b"NXPKEYS2":
        raise SystemExit(f"{path}: not an NXPKEYS2 pipeline key list or XC3PSEED pipeline seed")
    rest_size = struct.unpack_from("<I", data, 8)[0]
    if rest_size != 280:
        raise SystemExit(f"{path}: GraphicsKey layout is {rest_size} bytes, expected 280")
    rec_size = 32 + rest_size
    out = []
    for i in range((len(data) - 16) // rec_size):
        r = data[16 + i * rec_size:16 + (i + 1) * rec_size]
        h = list(struct.unpack_from("<QQQ", r, 0))   # vertex, fragment, geometry code hashes
        uint_samplers = struct.unpack_from("<Q", r, 24)[0]
        rest = r[32:]
        vals = struct.unpack_from("<8I5I", rest, 0)
        colors = list(vals[:8])
        color_count, depth_format, _stencil_format, samples, attr_count = vals[8:13]
        attrs = [struct.unpack_from("<BBHI", rest, 52 + k * 8) for k in range(min(attr_count, 16))]
        flags = list(rest[260:273])
        out.append(dict(
            h=tuple(h), colors=colors, color_count=color_count, depth=depth_format, samples=samples, attrs=attrs,
            binding_instance=list(rest[180:196]), blend_enable=list(rest[196:204]),
            blend_src_rgb=list(rest[204:212]), blend_dst_rgb=list(rest[212:220]),
            blend_src_a=list(rest[220:228]), blend_dst_a=list(rest[228:236]),
            blend_op_rgb=list(rest[236:244]), blend_op_a=list(rest[244:252]),
            write_mask=list(rest[252:260]),
            topology=flags[2], polygon_mode=flags[3], depth_clamp=flags[4], alpha_to_coverage=flags[5],
            dummy_binding=flags[8], xfb=flags[9], uint_samplers=uint_samplers,
        ))
    return out


def attr_type_of_vk(fmt):
    name = VK_FORMAT_NAME.get(fmt, "")
    if name.endswith("_UINT") or name.endswith("_UINT_PACK32"):
        return 2
    if name.endswith("_SINT") or name.endswith("_SINT_PACK32"):
        return 1
    return 0


def convert_record(r):
    """The reference record's draw state as Longshot StateRec2 fields, or (None, why it cannot be converted)."""
    color_nvn = [0] * 8
    n = 0
    for i in range(8):
        if i >= r['color_count']:
            break
        f = r['colors'][i]
        if not f:
            continue
        nvn = VK_TO_NVN_COLOR.get(f)
        if nvn is None:
            return None, f"color format {f}"
        color_nvn[i] = nvn
        n = i + 1
    has_depth = 1 if r['depth'] else 0
    depth_nvn = 0
    if has_depth:
        depth_nvn = VK_TO_NVN_DEPTH.get(r['depth'])
        if depth_nvn is None:
            return None, f"depth format {r['depth']}"
    samples = r['samples']
    if samples == 0:
        return None, "samples 0"
    topo = r['topology']
    if topo > 10:
        return None, f"topology {topo}"

    # The reference's attr array lists only the inputs the vertex shader reads, in the shader's input order; each names
    # its location and the game's binding/offset/format. Entries on the dummy binding were synthesised by the reference
    # for locations the game leaves unset: Longshot leaves those vattr words 0 (attribute_type_of(0) is Float), so they
    # are left out here too.
    vattr = [0] * 16
    dummy_binding = r['dummy_binding']
    for (loc, binding, offset, fmt) in r['attrs']:
        if loc >= 16 or (dummy_binding and binding == dummy_binding - 1):
            continue
        nvn = VK_TO_NVN_VERTEX.get(fmt)
        if nvn is None:
            # A format vertex_format() cannot map back (none in this seed) keeps its attribute type.
            nvn = {1: NVN_FORMAT["R32I"], 2: NVN_FORMAT["R32UI"], 0: NVN_FORMAT["R32F"]}[attr_type_of_vk(fmt)]
        vattr[loc] = (nvn & 0xFF) | ((offset & 0x7FFFF) << 8) | ((binding & 31) << 27)

    divisor = [1 if r['binding_instance'][b] else 0 for b in range(16)]
    blend = [0] * 8
    blend_en = 0
    chmask = 0
    for i in range(n):
        src_rgb = VK_TO_NVN_BLEND.get(r['blend_src_rgb'][i], 0x02)
        dst_rgb = VK_TO_NVN_BLEND.get(r['blend_dst_rgb'][i], 0x01)
        src_a = VK_TO_NVN_BLEND.get(r['blend_src_a'][i], src_rgb)
        dst_a = VK_TO_NVN_BLEND.get(r['blend_dst_a'][i], dst_rgb)
        eq_rgb = VK_TO_NVN_EQ.get(r['blend_op_rgb'][i], 0x01)
        eq_a = VK_TO_NVN_EQ.get(r['blend_op_a'][i], eq_rgb)
        blend[i] = ((i & 7) | ((src_rgb & 0x7F) << 3) | ((dst_rgb & 0x7F) << 10) |
                    ((src_a & 0x7F) << 17) | ((dst_a & 0x7F) << 24) |
                    ((eq_rgb & 7) << 31) | ((eq_a & 7) << 34))
        if r['blend_enable'][i]:
            blend_en |= 1 << i
        chmask |= (r['write_mask'][i] & 0xF) << (4 * i)
    return dict(
        n=n, samples=samples, has_depth=has_depth, depth_nvn=depth_nvn,
        color_nvn=color_nvn, view_nvn=list(color_nvn), blend=blend, vattr=vattr, nvattr=16,
        divisor=divisor, blend_en=blend_en, chmask=chmask,
        poly_mode=VK_TO_NVN_POLY.get(r['polygon_mode'], 2),
        depth_clamp=1 if r['depth_clamp'] else 0, a2c=1 if r['alpha_to_coverage'] else 0, topo=topo,
    ), None


def type_signature(state, r):
    """The program key's input and colour output types (attribute_type_of(vattr[i]) and color_types_of)."""
    attrs = tuple(NVN_ATTR_TYPE.get(w & 0xFF, 0) for w in state['vattr'])
    colors = []
    for i in range(8):
        if i >= state['n'] or not r['colors'][i]:
            colors.append(0)
        elif r['colors'][i] in COLOR_UINT:
            colors.append(2)
        elif r['colors'][i] in COLOR_SINT:
            colors.append(1)
        else:
            colors.append(0)
    return attrs, tuple(colors)


def pack_record(triple, mesh, state):
    code = [triple[0], triple[1], triple[2], 0]
    return _V2.pack(
        *code, 0, mesh, state['topo'], state['n'], state['samples'], state['has_depth'], state['depth_nvn'],
        *state['color_nvn'], *state['view_nvn'], *state['blend'], *state['vattr'], state['nvattr'],
        *([0] * 16), *state['divisor'], state['blend_en'], state['chmask'], state['poly_mode'],
        state['depth_clamp'], state['a2c'], 0, 0, *([0] * 24), b"\0" * 32, 0, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", required=True,
                    help="reference pipeline seed (Aionios-Native pipelines.seed, XC3PSEED, or an NXPKEYS2 key list)")
    ap.add_argument("--shaders", required=True, help="longshot_shaders.bin (HKSEED01) built from the game")
    ap.add_argument("--out", required=True, help="HKSTATE2 list to write (xz-compressed when the name ends .xz)")
    ap.add_argument("--program-seed-out",
                    help="X3PROG01 program pairing seed to write (or add to; xz-compressed when the name ends .xz)")
    ap.add_argument("--only-new-variants", action="store_true",
                    help="keep only records whose (attribute, colour) types are not among Longshot's own warm patterns")
    ap.add_argument("--stats", action="store_true", help="print matching and conversion counts")
    args = ap.parse_args()

    by_kind_hash, programs = read_shader_seed(args.shaders)
    refs = read_ref_seed(args.seed)
    if args.stats:
        print(f"shader seed: {sum(len(v) for v in by_kind_hash.values())} stage keys, {len(programs)} graphics programs; "
              f"reference: {len(refs)} records")

    if args.program_seed_out:
        triples = []
        seen_triples = set()
        def add_triple(t):
            if t[0] and t not in seen_triples:
                seen_triples.add(t)
                triples.append(t)
        if os.path.isfile(args.program_seed_out):
            with open(args.program_seed_out, "rb") as f:
                old = f.read()
            if old[:6] == b"\xfd7zXZ\x00":
                old = lzma.decompress(old)
            if old[:8] != b"X3PROG01" or len(old) < 16:
                raise SystemExit(f"{args.program_seed_out}: not an X3PROG01 program seed to add to")
            n, reserved = struct.unpack_from("<II", old, 8)
            if reserved or len(old) != 16 + n * 24:
                raise SystemExit(f"{args.program_seed_out}: not an X3PROG01 program seed to add to")
            for i in range(n):
                add_triple(struct.unpack_from("<QQQ", old, 16 + i * 24))
            if args.stats:
                print(f"program seed: kept {len(triples)} existing triples")
        for r in refs:
            add_triple(r['h'])
        blob = b"X3PROG01" + struct.pack("<II", len(triples), 0) + b"".join(struct.pack("<QQQ", *t) for t in triples)
        if args.program_seed_out.endswith(".xz"):
            blob = lzma.compress(blob, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64,
                                 preset=6 | lzma.PRESET_EXTREME)
        with open(args.program_seed_out, "wb") as f:
            f.write(blob)
        if args.stats:
            print(f"program seed: {len(triples)} distinct stage triples "
                  f"({sum(1 for t in triples if t[1])} with fragment, {sum(1 for t in triples if t[2])} with geometry)"
                  f" -> {args.program_seed_out}")

    # Reference stage hashes -> Longshot program code triples (more than one where a code has more than one control).
    hashes_of = {}
    for (kind, h), keys in by_kind_hash.items():
        for k in keys:
            hashes_of[(kind, k)] = h
    programs_by_h = collections.defaultdict(list)
    mesh_by_h = {}
    for triple, mesh in programs:
        if not triple[0]:
            continue
        h = tuple(hashes_of.get((i, triple[i]), 0) for i in range(3))
        programs_by_h[h].append(triple)
        mesh_by_h[h] = mesh

    # Longshot's own seed_program warm patterns: attribute types all Float, attribute 6 UnsignedInt, attributes 6 and 7
    # UnsignedInt; colour types all Float.
    warm = {((0,) * 16, (0,) * 8)}
    for upto in (6, 7):
        t = [0] * 16
        t[6] = 2
        if upto == 7:
            t[7] = 2
        warm.add((tuple(t), (0,) * 8))

    seen = set()
    out_recs = []
    stats = collections.Counter()
    skipped = collections.Counter()
    patterns = collections.Counter()
    color_patterns = collections.Counter()
    covered = set()
    not_in_seed = 0
    unmatched_hashes = set()
    for r in refs:
        # A stream-out ([xfb]) draw runs no fragment stage in the reference's key: records made before that rule still
        # carry the bound fragment shader. Prefer the Longshot program with that fragment (the program the game binds,
        # which Longshot's XFB pipeline is built from); otherwise try the reference's normalised key without it.
        h = r['h']
        plist = programs_by_h.get(h)
        mesh = mesh_by_h.get(h, 0)
        if not plist and r['xfb']:
            hn = (h[0], 0, h[2])
            plist = programs_by_h.get(hn)
            mesh = mesh_by_h.get(hn, 0)
        if not plist:
            not_in_seed += 1
            unmatched_hashes.add(h)
            continue
        state, why = convert_record(r)
        if state is None:
            skipped[why] += 1
            continue
        stats['ref_records'] += 1
        sig = type_signature(state, r)
        if sig in warm:
            stats['warm'] += 1
            if args.only_new_variants:
                continue
        else:
            stats['new_type_records'] += 1
        for triple in plist:
            rec = pack_record(triple, mesh, state)
            key = (triple, rec[32:])
            if key in seen:
                stats['dup'] += 1
                continue
            seen.add(key)
            covered.add(triple)
            out_recs.append(rec)
            patterns[sig[0]] += 1
            color_patterns[sig[1]] += 1
    if args.stats:
        print("converted reference records:", stats['ref_records'], "kept:", len(out_recs),
              "warm-type:", stats['warm'], "new-type:", stats['new_type_records'], "duplicates:", stats['dup'])
        print("programs covered:", len(covered), "of", len(programs))
        print("skipped:", dict(skipped))
        print("reference records without a Longshot program:", not_in_seed)
        print("attribute type patterns (top):", patterns.most_common(12))
        print("colour type patterns (top):", color_patterns.most_common(8))

    blob = MAGIC2 + struct.pack("<I", SIZE2) + b"".join(out_recs)
    if args.out.endswith(".xz"):
        with open(args.out, "wb") as f:
            f.write(lzma.compress(blob, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=6 | lzma.PRESET_EXTREME))
    else:
        with open(args.out, "wb") as f:
            f.write(blob)
    if args.stats:
        print(f"wrote {len(out_recs)} records ({len(blob)} bytes, {os.path.getsize(args.out)} on disk) to {args.out}")


if __name__ == "__main__":
    main()
