# XC3 shader program seed

Hashes only: no shader code or game data. This file names which of the game's shader stages xc3-ns2-recomp's and
Aionios-Native's play ran together, so Longshot's builder can pair stages across its `.ard` containers and prewarm
more programs.

- Source: `tools/setup/pipelines.seed` (`XC3PSEED`) from Aionios-Native (GPL-3.0-or-later), added to the earlier
  `config/pipeline_keys.seed` (`NXPKEYS2`) xc3-ns2-recomp seed (GPL-3.0-or-later).
- Converted: every distinct vertex / fragment / geometry stage code-hash triple in first-seen order, with the
  per-pipeline state bytes and sampler mask left out; the earlier seed's triples are kept first and the new seed's
  added after them. 21,767 triples: 20,625 have a fragment stage, 4,727 have a geometry stage. The latest
  `pipelines.seed` (2026-12-30 21:50) holds 19,742 triples (18,804 with fragment, 3,581 with geometry), 122 of them
  not in the earlier file; the earlier file's 21,645 triples are all kept (2,025 are not in the latest seed).
- Format (`X3PROG01`, little-endian):
  - 8 bytes magic `X3PROG01`
  - `u32` record count, `u32` reserved (0)
  - records of 3 x `u64`: vertex, fragment and geometry code hashes (the first 8 bytes of SHA-1(code), big-endian
    value; 0 = stage absent)
- Consumer: `builder/crates/build-assets/src/census.rs` (`add_pipeline_seed`). No shader bytes are stored here: the
  builder reads the game's own `.ard` archives for the stage control/code, finds each stage by its code hash, and
  adds only programs the archive containers did not already pair. `longshot_shaders.bin` is still made on the
  player's PC from the player's own game files.

`scripts/xc3_ref_pipelines.py --program-seed-out assets/pipeline_states/xc3_program_seed.bin.xz` extracts the triples
from an `XC3PSEED` or `NXPKEYS2` seed and adds them to the existing file.

The file is xz-compressed. `scripts/pipeline_states.py` and `builder/crates/build-assets/src/pipelines.rs` ignore it
(they merge only `tour.bin.xz` and `contrib/*.bin.xz`).
