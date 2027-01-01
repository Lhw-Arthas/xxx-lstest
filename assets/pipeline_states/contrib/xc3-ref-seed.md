# xc3-ref-seed

Hashes, formats and draw state only: no game code or data (assets/pipeline_states/README.md).

- Who: Aionios-Native tools/setup/pipelines.seed (XC3PSEED) converted offline by scripts/xc3_ref_pipelines.py
- GPU and driver: reference pipeline records only (Vulkan formats and draw state; no shader code or texture answers)
- Build: XC3PSEED seed matched to longshot_shaders.bin (28,748 graphics programs)
- Settings: all recorded target formats and draw states; plain variants (variant 0)
- Route: 24,362 reference records converted to 27,146 HKSTATE2 graphics pipelines of 21,751 programs (including 7,079 type-variant records beyond Longshot's own warm patterns)
- Pipelines: 27146

Converted offline by `scripts/xc3_ref_pipelines.py` from the `pipelines.seed` (`XC3PSEED`) Aionios-Native ships
(GPL-3.0-or-later): each reference record's stage code hashes (the first eight bytes of SHA-1(code), big-endian) are
matched to Longshot's own `longshot_shaders.bin` seed programs, and its 280-byte `GraphicsKey` (formats and draw state;
no shader code or texture answers) is mapped back to Longshot's NVN state. Plain variants (variant 0) let the state
list prepare translate those programs' attribute and colour output types and note their pipelines. Synthetic attributes
on the reference's dummy binding are left out (Longshot leaves unset attributes at format 0 = Float); stream-out
records that carry a fragment shader match the Longshot program with that fragment when one exists.

Each record's stage code keys are Longshot's runtime keys (FNV-1a of the 0xd8 control bytes and the code area they
size, `vk_shader.cpp code_key`), not the SHA-1 ids the HKSEED01 stage table stores: the runtime derives its stage index
from the bytes, so records carrying the stored ids match no seed stage (the earlier conversion of this seed, 29,962
records, had those keys and is replaced here).

The `XC3PSEED` seed (2026-12-30 21:50, 494,799 bytes) has 24,362 records: 24,310 convert (52 have no Longshot program)
to 27,146 records covering 21,751 graphics programs, 7,079 of the records being attribute/colour type variants outside
Longshot's own warm patterns (all Float, attributes 6/7 UnsignedInt; the rest 17,231 warm-type records are kept too).
The 26,859 records of the earlier 24,048-record seed are all kept; the new seed adds 287.
