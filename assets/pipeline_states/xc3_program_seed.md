# XC3 shader program seed

Hashes only: no shader code or game data. This file names which of the game's shader stages xc3-ns2-recomp's play ran
together, so Longshot's builder can pair stages across its `.ard` containers and prewarm more programs.

- Source: `config/pipeline_keys.seed` (`NXPKEYS2`) from xc3-ns2-recomp (GPL-3.0-or-later).
- Converted: every distinct vertex / fragment / geometry stage code-hash triple in first-seen order, with the
  per-pipeline state bytes and sampler mask left out. 15,723 triples: 15,012 have a fragment stage, 3,454 have a
  geometry stage.
- Format (`X3PROG01`, little-endian):
  - 8 bytes magic `X3PROG01`
  - `u32` record count, `u32` reserved (0)
  - records of 3 x `u64`: vertex, fragment and geometry code hashes (the first 8 bytes of SHA-1(code), big-endian
    value; 0 = stage absent)
- Consumer: `builder/crates/build-assets/src/census.rs` (`add_pipeline_seed`). No shader bytes are stored here: the
  builder reads the game's own `.ard` archives for the stage control/code, finds each stage by its code hash, and
  adds only programs the archive containers did not already pair. `longshot_shaders.bin` is still made on the
  player's PC from the player's own game files.

The file is xz-compressed. `scripts/pipeline_states.py` and `builder/crates/build-assets/src/pipelines.rs` ignore it
(they merge only `tour.bin.xz` and `contrib/*.bin.xz`).
