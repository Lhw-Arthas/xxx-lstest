# xc3-ref-seed

Hashes, formats and draw state only: no game code or data (assets/pipeline_states/README.md).

- Who: xc3-ns2-recomp config/pipeline_keys.seed converted offline by scripts/xc3_ref_pipelines.py
- GPU and driver: reference pipeline records only (Vulkan formats and draw state; no shader code or texture answers)
- Build: NXPKEYS2 seed matched to longshot_shaders.bin (26,385 graphics programs)
- Settings: all recorded target formats and draw states; plain variants (variant 0)
- Route: 20,190 reference records converted to 23,376 HKSTATE2 graphics pipelines of 18,103 programs (including 6,774 programs' attribute/colour type variants beyond Longshot's own warm patterns)
- Pipelines: 23376

Converted offline by `scripts/xc3_ref_pipelines.py` from the `pipeline_keys.seed` (`NXPKEYS2`) xc3-ns2-recomp ships
(GPL-3.0-or-later): each reference record's stage code hashes (the first eight bytes of SHA-1(code), big-endian) are
matched to Longshot's own `longshot_shaders.bin` seed programs, and its 280-byte `GraphicsKey` (formats and draw
state; no shader code or texture answers) is mapped back to Longshot's NVN state. Plain variants (variant 0) let the
state list prepare translate those programs' attribute and colour output types and note their pipelines. Synthetic
attributes on the reference's dummy binding are left out (Longshot leaves unset attributes at format 0 = Float);
stream-out records that carry a fragment shader match the Longshot program with that fragment when one exists.
23,376 records cover 18,103 graphics programs: 7,910 records (from 6,274 reference records, 6,774 programs) are
attribute/colour type variants outside Longshot's own warm patterns (all Float, attributes 6/7 UnsignedInt), and
15,466 records add the reference's draw states for programs the warm patterns already translate.
