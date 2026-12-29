# xc3-ref-seed

Hashes, formats and draw state only: no game code or data (assets/pipeline_states/README.md).

- Who: Aionios-Native tools/setup/pipelines.seed (XC3PSEED) converted offline by scripts/xc3_ref_pipelines.py
- GPU and driver: reference pipeline records only (Vulkan formats and draw state; no shader code or texture answers)
- Build: XC3PSEED seed matched to longshot_shaders.bin (26,385 graphics programs)
- Settings: all recorded target formats and draw states; plain variants (variant 0)
- Route: 24,048 reference records converted to 24,361 HKSTATE2 graphics pipelines of 19,272 programs (including 6,861 type-variant records beyond Longshot's own warm patterns)
- Pipelines: 29962

Converted offline by `scripts/xc3_ref_pipelines.py` from the `pipelines.seed` (`XC3PSEED`) Aionios-Native ships
(GPL-3.0-or-later), added to the records converted earlier from xc3-ns2-recomp's `config/pipeline_keys.seed`
(`NXPKEYS2`, GPL-3.0-or-later): each reference record's stage code hashes (the first eight bytes of SHA-1(code),
big-endian) are matched to Longshot's own `longshot_shaders.bin` seed programs, and its 280-byte `GraphicsKey` (formats
and draw state; no shader code or texture answers) is mapped back to Longshot's NVN state. Plain variants (variant 0)
let the state list prepare translate those programs' attribute and colour output types and note their pipelines.
Synthetic attributes on the reference's dummy binding are left out (Longshot leaves unset attributes at format 0 =
Float); stream-out records that carry a fragment shader match the Longshot program with that fragment when one exists.

The `XC3PSEED` seed's 24,048 records convert to 24,361 records covering 19,272 graphics programs (2,341 reference
records have no Longshot program), 6,586 of them not in the earlier list; 6,861 of the converted records are
attribute/colour type variants outside Longshot's own warm patterns (all Float, attributes 6/7 UnsignedInt). The
earlier list's records are kept, giving 29,962 records of 21,950 graphics programs in all.
