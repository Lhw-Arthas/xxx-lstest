//! Every shader program in the game's archives, for the precompile before the first start: the game folder's
//! `longshot_shaders.bin`, which `gpu/vk/vk_shader.cpp` translates (it is made from the player's own game, and stays
//! on their PC).
//!
//! The walk: `Shader/` (`.bfsha` programs, and `ApplicationPackage`'s agl archives), `Layout2Shader/`, `Lib/` (agl, gsys
//! and terrain archives, agl's networks), `Movie/` (the movie upscaler's networks) and `Effect/` (particle sets, each a
//! BNSH inside a byml), SARCs opened and zstd unpacked on the way. A BNSH's variations are programs: which stages go
//! together. agl's shader archives (BAHS), its networks (NDSR) and the upscaler's (NDVE) are read each in its own way
//! (below). XC3 keeps its shaders in the `xbc1` records of its `.ard` archives, embedded in HCPS/SLCT containers,
//! Firehawk `ARC\0`/`cmp\0` blocks, contiguous control runs and NDSR opcode streams (ported from xc3-ns2-recomp's
//! `tools/shader/cache/extract_embedded.py`, MIT): the `.ard` files are scanned for their `xbc1` streams (zlib or zstd),
//! each inflated record's shaders read the same way, and a stage paired with the program its container puts it in. A
//! stage is its control section (0xd8 bytes) and the code area it sizes, the bytes the game hands the GPU: what the
//! back end keys it by, so the same stage in two archives is one.
//!
//! After `tools/shader_census.py` of TotK Recomp (MIT), itself after MacNativeGames' `prepare_shader_seed.py` (MIT):
//! the BNSH layout and the walk of its variations, and for XC3 the embedded record layouts.
//!
//! ```text
//! "HKSEED01", u32 programs, u32 stages; then the stages, each once:
//!     u64 key, u32 stage, u32 control bytes, u32 code bytes, control, code
//! then the programs: u32 count, u32 stage indices
//! ```
//!
//! A file or container this cannot read is said and skipped; the programs found before it in the same file stay.
//!
//! XC3's archives pair the stages their containers put together, but the game also combines stages across containers.
//! The repository's `assets/pipeline_states/xc3_program_seed.bin.xz` (converted from Aionios-Native's
//! `tools/setup/pipelines.seed` and xc3-ns2-recomp's `config/pipeline_keys.seed`, hashes only) names the combinations
//! their play used, by the SHA-1 of each stage's code:
//! [`census_with_seed`] adds the ones the archives did not pair. [`XC3_PIPELINE_SEED_ENV`] optionally names another file
//! (an `X3PROG01` or `NXPKEYS2` list) in place of it.

use crate::romfs::Romfs;
use crate::zs::{DICTIONARY_PACK, Decoder, Dictionaries};
use build_core::Result;
use flate2::read::ZlibDecoder;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The shader list, in the game folder.
pub const FILE: &str = "longshot_shaders.bin";
/// The repository's XC3 program pairing seed (hashes only), from the tools' root.
pub const XC3_PROGRAM_SEED: &str = "assets/pipeline_states/xc3_program_seed.bin.xz";
/// The environment variable optionally naming another XC3 program pairing seed in place of [`XC3_PROGRAM_SEED`].
pub const XC3_PIPELINE_SEED_ENV: &str = "LONGSHOT_XC3_PIPELINE_SEED";
/// The most bytes a program pairing seed may unpack to (the repository's is ~507 KB).
pub const XC3_SEED_MAX: usize = 32 << 20;
/// The romfs folders the census walks.
pub const FOLDERS: [&str; 5] = ["Shader", "Layout2Shader", "Lib", "Movie", "Effect"];
const CONTROL_MAGIC: [u8; 4] = [0x34, 0x12, 0x76, 0x98];
/// The id a control section carries at +4 (XC3's embedded blocks).
const CONTROL_ID: u32 = 201;
/// The stages a variation's program points at (a 0 offset: none), as far as the structure reaches.
const SLOTS: [usize; 9] = [8, 16, 24, 32, 40, 48, 56, 64, 72];

/// The most bytes one XC3 `xbc1` stream or `cmp\0` block may unpack to (the largest measured record is 44 MB: a false
/// header naming more is refused, not given the memory).
const XC3_MAX_UNPACKED: usize = 256 << 20;
/// How many bytes of an `.ard` are read at once while it is scanned for `xbc1` streams (the next 3 overlap a magic cut
/// at the end of a chunk).
const XC3_CHUNK: usize = 8 << 20;
/// An `.ard` no larger than this is read whole (a zstd-stored one is decoded once, not once per range).
const XC3_WHOLE: u64 = 256 << 20;
/// How deep `xbc1` streams inside an inflated `xbc1` stream are followed (one: XC3's `.wismt` and like hold one more).
const XC3_NEST: usize = 1;
/// The `xbc1` header: magic, kind (1 zlib, 3 zstd), unpacked bytes, stored bytes, checksum, then 0x20 bytes of name.
const XBC1_HEADER: usize = 0x30;
/// xc3-ns2-recomp's pipeline key list: magic, u32 record bytes after the fixed part, u32 pad, then records of
/// three stage code hashes, a u64 sampler mask and the rest of the key.
const XC3_KEYS_MAGIC: &[u8; 8] = b"NXPKEYS2";
const XC3_KEYS_HEADER: usize = 16;
const XC3_KEYS_FIXED: usize = 32;
/// The repository's converted program pairing seed: magic, u32 count, u32 reserved, then 3 x u64 code hashes.
const XC3_TRIPLES_MAGIC: &[u8; 8] = b"X3PROG01";
const XC3_TRIPLES_HEADER: usize = 16;
const XC3_TRIPLES_RECORD: usize = 24;
/// The most programs one external pipeline key list may add (the game's seed adds ~6,400 after the archive walk).
const XC3_SEED_PROGRAM_LIMIT: usize = 100_000;

/// One stage: its kind (the control's +0x56), its control section and its code.
type Stage = (u16, Vec<u8>, Vec<u8>);

/// The most bytes one file of the romfs may unpack to in all, its archives' files together (a SARC holding itself, or
/// frames that unpack to many times their size, would otherwise grow without end).
const FILE_BUDGET: usize = 1 << 30;
/// How deep SARCs may nest in one file (the game's: one inside another at most).
const SARC_DEPTH: usize = 3;

/// A file's programs as they are found: each stage once, by where it is (a structure that names one stage many times
/// is not one copy each), and the programs as their stages' places in that list.
#[derive(Debug, Default)]
struct Found {
    stages: Vec<Stage>,
    at: HashMap<(usize, usize, usize, usize, usize), u32>,
    programs: Vec<Vec<u32>>,
    /// (the container now: a stage's place is in it)
    container: usize,
}

impl Found {
    /// The stage at (control, control bytes, code, code bytes) of the container, made by `make` the first time.
    fn stage(&mut self, place: (usize, usize, usize, usize), make: impl FnOnce() -> Stage) -> u32 {
        let key = (self.container, place.0, place.1, place.2, place.3);
        if let Some(&id) = self.at.get(&key) {
            return id;
        }
        self.stages.push(make());
        let id = (self.stages.len() - 1) as u32;
        self.at.insert(key, id);
        id
    }
}

/// A read past the data's end: the container is not one this reads.
#[derive(Debug)]
struct Short;

type Got<T> = std::result::Result<T, Short>;

fn u16_at(d: &[u8], at: usize) -> Got<u16> {
    Ok(u16::from_le_bytes(d.get(at..at.checked_add(2).ok_or(Short)?).ok_or(Short)?.try_into().map_err(|_| Short)?))
}

fn u32_at(d: &[u8], at: usize) -> Got<u32> {
    Ok(u32::from_le_bytes(d.get(at..at.checked_add(4).ok_or(Short)?).ok_or(Short)?.try_into().map_err(|_| Short)?))
}

fn i32_at(d: &[u8], at: usize) -> Got<i32> {
    Ok(u32_at(d, at)? as i32)
}

fn u64_at(d: &[u8], at: usize) -> Got<u64> {
    Ok(u64::from_le_bytes(d.get(at..at.checked_add(8).ok_or(Short)?).ok_or(Short)?.try_into().map_err(|_| Short)?))
}

/// `d[a..b]`, clamped to `d` as Python's slices are.
fn slice(d: &[u8], a: usize, b: usize) -> &[u8] {
    let a = a.min(d.len());
    &d[a..b.clamp(a, d.len())]
}

/// The first place `needle` is in `hay` at `from` or after.
fn find_from(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from.checked_add(needle.len())? > hay.len() {
        return None;
    }
    let last = hay.len() - needle.len();
    let mut at = from;
    while at <= last {
        match hay[at..=last].iter().position(|&b| b == needle[0]) {
            Some(i) => {
                let p = at + i;
                if &hay[p..p + needle.len()] == needle {
                    return Some(p);
                }
                at = p + 1;
            }
            None => return None,
        }
    }
    None
}

/// Each place `needle` is in `hay`, not overlapping (as `re.finditer`).
fn find_all(hay: &[u8], needle: &[u8]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(p) = find_from(hay, needle, at) {
        out.push(p);
        at = p + needle.len().max(1);
    }
    out
}

/// Each variation of a BNSH (its offsets are its own) as its stages.
fn bnsh_programs(data: &[u8], out: &mut Found) -> Got<()> {
    if data.get(..4) != Some(b"BNSH") || data.get(12..14) != Some(&[0xFF, 0xFE]) || data.get(96..100) != Some(b"grsc") {
        return Err(Short);
    }
    let size = u32_at(data, 28)? as usize;
    let data = slice(data, 0, size);
    let (count, variations) = (u32_at(data, 124)? as usize, u64_at(data, 128)? as usize);
    // (a variation's record is 64 bytes: no more of them than the data holds)
    for i in 0..count.min(data.len() / 64) {
        let program = u64_at(data, variations.checked_add(i * 64 + 16).ok_or(Short)?)? as usize;
        if program == 0 || program.checked_add(80).is_none_or(|e| e > size) {
            continue;
        }
        let mut stages = Vec::new();
        for rel in SLOTS {
            let offset = u64_at(data, program + rel)? as usize;
            if offset == 0 || offset.checked_add(32).is_none_or(|e| e > size) {
                continue;
            }
            let (control_off, code_off) = (u64_at(data, offset + 8)? as usize, u64_at(data, offset + 16)? as usize);
            let (code_size, control_size) = (u32_at(data, offset + 24)? as usize, u32_at(data, offset + 28)? as usize);
            if !(0x60..=0x1000).contains(&control_size)
                || control_off.checked_add(control_size).is_none_or(|e| e > size)
                || code_off.checked_add(code_size).is_none_or(|e| e > size)
            {
                continue;
            }
            let control = slice(data, control_off, control_off + control_size);
            if control.get(..4) != Some(&CONTROL_MAGIC) {
                continue;
            }
            let stage = u16_at(control, 0x56)?;
            let code = slice(data, code_off, code_off + code_size);
            stages.push(
                out.stage((control_off, control_size, code_off, code_size), || {
                    (stage, control.to_vec(), code.to_vec())
                }),
            );
        }
        if !stages.is_empty() {
            out.programs.push(stages);
        }
    }
    Ok(())
}

/// The 0xd8-byte NVN2 control section at `c`, and its code area's size (+0x44).
fn control_at(data: &[u8], c: usize) -> Option<(&[u8], usize)> {
    let control = data.get(c..c.checked_add(0xd8)?)?;
    if control[..4] != CONTROL_MAGIC || u16::from_le_bytes([control[0x56], control[0x57]]) > 7 {
        return None;
    }
    Some((control, u32::from_le_bytes(control[0x44..0x48].try_into().ok()?) as usize))
}

fn stage(control: &[u8], code: &[u8]) -> Stage {
    (u16::from_le_bytes([control[0x56], control[0x57]]), control.to_vec(), code.to_vec())
}

/// agl's shader archive (`.sharcb`, magic BAHS). Header +0x14 u32 the data start, +0x18 the code blob's size, +0x1c its
/// start. At data +0x150: u32 the program table (from there), u32 the stage count; the stages follow from data +0x158,
/// each {u32 bytes to the next, u32 kind, u32, u32, u64 its code area's offset in the blob, u32 control bytes, s32 its
/// control section from there}. The program table: u32 bytes, u32 programs, each {u32 bytes, u32 name bytes, u32 its
/// kinds (a bit each), u32 its first stage, name, options}; a program's variations are its run of stages up to the
/// next program's first, one stage of each of its kinds per variation.
fn bahs_programs(data: &[u8], out: &mut Found) -> Got<()> {
    let add = |a: usize, b: usize| a.checked_add(b).ok_or(Short);
    let (base, blob) = (u32_at(data, 0x14)? as usize, u32_at(data, 0x1c)? as usize);
    let (table, count) = (u32_at(data, add(base, 0x150)?)? as usize, u32_at(data, add(base, 0x154)?)? as usize);
    let mut at = add(base, 0x158)?;
    // (a stage's record is 32 bytes at least: no more of them than the data holds)
    let count = count.min(data.len() / 32);
    let mut stages = Vec::with_capacity(count.min(1 << 16));
    for _ in 0..count {
        let step = u32_at(data, at)? as usize;
        if step < 32 {
            return Err(Short);
        }
        let offset = u64_at(data, add(at, 16)?)? as usize;
        let rel = i32_at(data, add(at, 28)?)? as isize;
        let c = (at as isize).checked_add(16 + rel).ok_or(Short)?.max(0) as usize;
        let (control, end) = control_at(data, c).ok_or(Short)?;
        let code = add(blob, offset)?;
        if add(code, end)? > data.len() {
            return Err(Short);
        }
        stages.push(out.stage((c, 0xd8, code, end), || stage(control, &data[code..code + end])));
        at = add(at, step)?;
    }
    let table = add(add(table, base)?, 0x150)?;
    let mut at = add(table, 8)?;
    let mut heads = Vec::new();
    // (a program's head is 16 bytes at least: one shorter is not one, and no more of them than the data holds)
    for _ in 0..(u32_at(data, add(table, 4)?)? as usize).min(data.len() / 16) {
        let (size, kinds, first) =
            (u32_at(data, at)? as usize, u32_at(data, add(at, 8)?)?, u32_at(data, add(at, 12)?)? as usize);
        if size < 16 {
            return Err(Short);
        }
        heads.push((first, kinds.count_ones() as usize));
        at = add(at, size)?;
    }
    heads.sort();
    for (i, &(first, width)) in heads.iter().enumerate() {
        let last = heads.get(i + 1).map_or(count, |h| h.0);
        let mut v = first;
        while v < last {
            out.programs.push(stages[v.min(stages.len())..v.saturating_add(width).min(stages.len())].to_vec());
            if v >= stages.len() {
                break; // (past the stages every one is the same empty program: one is all of them)
            }
            v = v.saturating_add(width.max(1));
        }
    }
    Ok(())
}

/// agl's networks (`agl_ndsr*.pck`, magic NDSR; also inside NDVE at +0x28): u32 +0x0c the item count, from +0x14 each
/// item {u32 offset from the NDSR, u32 bytes << 4 | type}. Types 0 / 3 / 6 are a vertex / fragment / compute control
/// section, the item after each (1 / 4 / 7) its code; a vertex and the fragment after it are a program, a compute
/// stage is one alone.
fn ndsr_programs(data: &[u8], base: usize, out: &mut Found) -> Got<()> {
    let n = (u32_at(data, base + 0x0c)? as usize).min(data.len() / 8);
    let mut items = Vec::with_capacity(n.min(1 << 16));
    for i in 0..n {
        items.push((u32_at(data, base + 0x14 + 8 * i)? as usize, u32_at(data, base + 0x18 + 8 * i)?));
    }
    let mut graphics: Vec<u32> = Vec::new();
    for w in items.windows(2) {
        let ((c, ct), (x, xt)) = (w[0], w[1]);
        if ![0, 3, 6].contains(&(ct & 15)) || xt & 15 != (ct & 15) + 1 {
            continue;
        }
        let Some((control, end)) = control_at(data, base + c) else { continue };
        if (base + x).checked_add(end).is_none_or(|e| e > data.len()) {
            continue;
        }
        let s = out.stage((base + c, 0xd8, base + x, end), || stage(control, &data[base + x..base + x + end]));
        match ct & 15 {
            6 => out.programs.push(vec![s]),
            0 => {
                if !graphics.is_empty() {
                    out.programs.push(std::mem::take(&mut graphics));
                }
                graphics = vec![s];
            }
            _ if !graphics.is_empty() => graphics.push(s),
            _ => {}
        }
    }
    if !graphics.is_empty() {
        out.programs.push(graphics);
    }
    Ok(())
}

/// The movie upscaler's networks (`Movie/Ndve`, magic NDVE): an NDSR at +0x28, then tables {u32 stages, u32 blobs,
/// blobs x {u32 offset, u32 bytes}, stages x {u32 control section from the table, u32 code from the control, u32 code
/// bytes, u32 0}}. Each control's entry is found from its code bytes (the pair "bytes, 0") and checked against its
/// table's header.
fn ndve_programs(data: &[u8], out: &mut Found) -> Got<()> {
    if data.get(0x28..0x2c) == Some(b"NDSR") {
        ndsr_programs(data, 0x28, out)?;
    }
    let controls: Vec<(usize, &[u8], usize)> = find_all(data, &CONTROL_MAGIC)
        .into_iter()
        .filter_map(|c| control_at(data, c).map(|(control, end)| (c, control, end)))
        .collect();
    // (every place of each pair "bytes, 0" the controls look for, found in one pass: one search a control was
    // the data's size times the controls)
    let pairs = pairs_of(data, controls.iter().map(|&(_, _, end)| end as u32).collect());
    for (c, control, end) in controls {
        for &e in pairs.get(&(end as u32)).map_or(&[][..], |v| v.as_slice()) {
            let Some(entry) = e.checked_sub(8) else { continue };
            if entry % 4 != 0 {
                continue;
            }
            let (to_control, to_code) = (u32_at(data, entry)? as usize, u32_at(data, entry + 4)? as usize);
            if to_control == 0
                || to_control > c
                || (c - to_control) % 4 != 0
                || c.checked_add(to_code).and_then(|x| x.checked_add(end)).is_none_or(|x| x > data.len())
            {
                continue;
            }
            let table = c - to_control;
            let (n, blobs) = (u32_at(data, table)? as usize, u32_at(data, table + 4)? as usize);
            let first = table + 8 + 8 * blobs.min(16);
            if 0 < n && n < 256 && blobs < 16 && entry >= first && (entry - first) % 16 == 0 && (entry - first) / 16 < n
            {
                let s =
                    out.stage((c, 0xd8, c + to_code, end), || stage(control, &data[c + to_code..c + to_code + end]));
                out.programs.push(vec![s]);
                break;
            }
        }
    }
    Ok(())
}

/// Each place of the 8 bytes "w, 0" (u32s, little-endian) in `data`, for each w of `wanted`, not overlapping (as
/// [`find_all`] finds each).
fn pairs_of(data: &[u8], wanted: HashSet<u32>) -> HashMap<u32, Vec<usize>> {
    let mut out: HashMap<u32, Vec<usize>> = HashMap::new();
    if data.len() < 8 {
        return out;
    }
    for at in 0..=data.len() - 8 {
        if data[at + 4..at + 8] != [0; 4] {
            continue;
        }
        let w = u32::from_le_bytes(data[at..at + 4].try_into().expect("4 bytes"));
        if !wanted.contains(&w) {
            continue;
        }
        let places = out.entry(w).or_default();
        if places.last().is_none_or(|&last| at >= last + 8) {
            places.push(at);
        }
    }
    out
}

/// Each BNSH inside the data (`.bfsha`, and Effect's particle sets: a BNSH inside a byml).
fn bnsh_all(data: &[u8], out: &mut Found) -> Got<()> {
    for at in find_all(data, b"BNSH") {
        if data.get(at + 96..at + 100) == Some(b"grsc") {
            let size = u32_at(data, at + 28)? as usize;
            bnsh_programs(slice(data, at, at.saturating_add(size)), out)?;
            out.container += 1; // (each BNSH's places are its own)
        }
    }
    Ok(())
}

/// The 32-bit little-endian word at `at`, when it is in `d`.
fn u32_of(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(d.get(at..at.checked_add(4)?)?.try_into().ok()?))
}

/// The 64-bit little-endian word at `at`, when it is in `d`.
fn u64_of(d: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(d.get(at..at.checked_add(8)?)?.try_into().ok()?))
}

/// A stage's code hash as xc3-ns2-recomp's `ShaderInfo::hash` makes it: the SHA-1's first eight bytes, big-endian
/// (its 16 hex digits read as a number).
fn code_hash(code: &[u8]) -> u64 {
    let mut h = sha1_smol::Sha1::new();
    h.update(code);
    u64::from_be_bytes(h.digest().bytes()[..8].try_into().expect("8 bytes"))
}

/// The records of a program pairing seed: the repository's `X3PROG01` (three u64 code hashes a record) or an
/// `NXPKEYS2` pipeline key list (its first 24 bytes are the same three hashes).
fn pipeline_seed_triples(seed: &[u8]) -> std::result::Result<Vec<[u64; 3]>, &'static str> {
    let read = |at: usize| -> std::result::Result<[u64; 3], &'static str> {
        Ok([
            u64_of(seed, at).ok_or("a record cut short")?,
            u64_of(seed, at + 8).ok_or("a record cut short")?,
            u64_of(seed, at + 16).ok_or("a record cut short")?,
        ])
    };
    if seed.len() >= XC3_TRIPLES_HEADER && seed.starts_with(XC3_TRIPLES_MAGIC) {
        let count = u32_of(seed, 8).ok_or("no record count")? as usize;
        if count == 0 {
            return Err("no complete records");
        }
        let end = count
            .checked_mul(XC3_TRIPLES_RECORD)
            .and_then(|n| n.checked_add(XC3_TRIPLES_HEADER))
            .ok_or("a record count too large")?;
        if end > seed.len() {
            return Err("a record cut short");
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(read(XC3_TRIPLES_HEADER + i * XC3_TRIPLES_RECORD)?);
        }
        return Ok(out);
    }
    if seed.len() < XC3_KEYS_HEADER || !seed.starts_with(XC3_KEYS_MAGIC) {
        return Err("not an X3PROG01 or NXPKEYS2 file");
    }
    let size = u64::from(u32_of(seed, 8).ok_or("no record size")?);
    if size > (1 << 20) {
        return Err("a record size too large");
    }
    let record = XC3_KEYS_FIXED + size as usize;
    let count = (seed.len() - XC3_KEYS_HEADER) / record;
    if count == 0 {
        return Err("no complete records");
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(read(XC3_KEYS_HEADER + i * record)?);
    }
    Ok(out)
}

/// The programs a pairing seed names that the archive walk did not pair: each record's vertex, fragment and geometry
/// stage code hashes. A combination the archives paired already is left as it is; a record without a vertex stage is
/// skipped. Each unnamed stage is absent; the named ones are expanded to every FNV stage variant with that code.
fn add_pipeline_seed(
    seed: &[u8],
    out: &mut Census,
    seen: &mut HashSet<Vec<u32>>,
) -> std::result::Result<usize, &'static str> {
    let records = pipeline_seed_triples(seed)?;
    let hashes: Vec<u64> = out.stages.iter().map(|(_, _, _, code)| code_hash(code)).collect();
    let mut by_code: HashMap<(u16, u64), Vec<u32>> = HashMap::new();
    for (i, (_, stage, _, _)) in out.stages.iter().enumerate() {
        let kind = stage & 7;
        if kind <= 2 {
            by_code.entry((kind, hashes[i])).or_default().push(i as u32);
        }
    }
    // (the stage hash combos the archives paired already: a seed record for one of them adds nothing)
    let mut paired: HashSet<[u64; 3]> = HashSet::new();
    for programs in &out.programs {
        let mut roles = [0u64; 3];
        let mut ok = true;
        for &id in programs {
            let Some((_, stage, _, _)) = out.stages.get(id as usize) else {
                ok = false;
                break;
            };
            let kind = stage & 7;
            if kind > 2 || roles[kind as usize] != 0 {
                ok = false;
                break;
            }
            roles[kind as usize] = hashes[id as usize];
        }
        if ok && roles != [0; 3] {
            paired.insert(roles);
        }
    }
    let mut triples: HashSet<[u64; 3]> = HashSet::new();
    let mut extra: Vec<Vec<u32>> = Vec::new();
    for h in records {
        if !triples.insert(h) || h[0] == 0 || paired.contains(&h) {
            continue;
        }
        let Some(vs) = by_code.get(&(0, h[0])) else { continue };
        let fs_list: &[u32] = if h[1] == 0 {
            &[]
        } else {
            let Some(fs) = by_code.get(&(1, h[1])) else { continue };
            fs
        };
        let gs_list: &[u32] = if h[2] == 0 {
            &[]
        } else {
            let Some(gs) = by_code.get(&(2, h[2])) else { continue };
            gs
        };
        let nfs = fs_list.len().max(1);
        let ngs = gs_list.len().max(1);
        for &v in vs {
            for fi in 0..nfs {
                for gi in 0..ngs {
                    let mut ids = Vec::with_capacity(3);
                    ids.push(v);
                    if let Some(&f) = fs_list.get(fi) {
                        ids.push(f);
                    }
                    if let Some(&g) = gs_list.get(gi) {
                        ids.push(g);
                    }
                    ids.sort_unstable();
                    ids.dedup();
                    if seen.insert(ids.clone()) {
                        extra.push(ids);
                        if extra.len() > XC3_SEED_PROGRAM_LIMIT {
                            return Err("more programs than the census takes from a pipeline key list");
                        }
                    }
                }
            }
        }
    }
    let added = extra.len();
    out.programs.extend(extra);
    Ok(added)
}

/// The stage at control `c` (its 0xd8 bytes) and code `k` (of `size` bytes, cut to the control's own size) of the
/// container, as the seed holds it: only a control the runtime would read (`control_end` in gpu/vk/vk_shader.cpp)
/// with all its code there.
fn xc3_stage(data: &[u8], c: usize, k: usize, size: usize, out: &mut Found) -> Option<(u16, u32)> {
    let control = data.get(c..c.checked_add(0xd8)?)?;
    if control[..4] != CONTROL_MAGIC {
        return None;
    }
    let len = u32_at(control, 0x38).ok()? as usize;
    let c1o = u32_at(control, 0x40).ok()? as usize;
    let end = u32_at(control, 0x44).ok()? as usize;
    let st = u16_at(control, 0x56).ok()?;
    if len == 0 || end == 0 || end > (16 << 20) || c1o > end || len > end || st > 7 || end > size {
        return None;
    }
    let code = data.get(k..k.checked_add(end)?)?;
    let id = out.stage((c, 0xd8, k, end), || (st, control.to_vec(), code.to_vec()));
    Some((st, id))
}

/// The programs of an ordered run of stages, as xc3-ns2-recomp's `pair_programs_from_stages`: vertex + (geometry) +
/// fragment, vertex + fragment, or fragment + vertex (a run of compute or lone stages makes none; the census makes a
/// compute stage a program by itself).
fn xc3_pair(items: &[(u16, u32)], out: &mut Found) {
    let mut i = 0;
    while i < items.len() {
        let (st, h) = items[i];
        if st == 0 && i + 2 < items.len() && items[i + 1].0 == 2 && items[i + 2].0 == 1 {
            out.programs.push(vec![h, items[i + 2].1, items[i + 1].1]);
            i += 3;
        } else if st == 0 && i + 1 < items.len() && items[i + 1].0 == 1 {
            out.programs.push(vec![h, items[i + 1].1]);
            i += 2;
        } else if st == 1 && i + 1 < items.len() && items[i + 1].0 == 0 {
            out.programs.push(vec![items[i + 1].1, h]);
            i += 2;
        } else {
            i += 1;
        }
    }
}

/// Firehawk `ARC\0` blocks (`.wipac`, `.wiefxa`): each control names its code by the sum of the two words after it,
/// rounded up to 8 (`rel`), when that is 0xe0..=0x2000.
fn xc3_firehawk(buf: &[u8], out: &mut Found, mut tracked: Option<&mut HashSet<usize>>) {
    let mut items = Vec::new();
    let mut j = 0;
    while let Some(pos) = find_from(buf, &CONTROL_MAGIC, j) {
        j = pos + 4;
        if tracked.as_deref().is_some_and(|c| c.contains(&pos)) || pos.checked_add(0xe0).is_none_or(|e| e > buf.len()) {
            continue;
        }
        if u32_of(buf, pos + 4) != Some(CONTROL_ID) {
            continue;
        }
        let cs = u32_of(buf, pos + 0x44).unwrap_or(0) as usize;
        let f0 = u32_of(buf, pos + 0xd8).unwrap_or(0) as usize;
        let f1 = u32_of(buf, pos + 0xdc).unwrap_or(0) as usize;
        let Some(rel) = f0.checked_add(f1).and_then(|v| v.checked_add(7)).map(|v| v & !7) else { continue };
        if !(0xe0..=0x2000).contains(&rel) || cs == 0 {
            continue;
        }
        let Some(kpos) = pos.checked_add(rel) else { continue };
        if kpos.checked_add(cs).is_none_or(|e| e > buf.len()) {
            continue;
        }
        if let Some((st, id)) = xc3_stage(buf, pos, kpos, cs, out) {
            items.push((st, id));
        }
        if let Some(c) = tracked.as_deref_mut() {
            c.insert(pos);
        }
    }
    if !items.is_empty() {
        xc3_pair(&items, out);
    }
}

/// One HCPS (SPCH) container at `j`: its SLCT table gives each group's control and code sections; controls step by
/// 0xd8, code areas by 0x100 from the end of each control's own size.
fn xc3_hcps_at(data: &[u8], j: usize, out: &mut Found, covered: &mut HashSet<usize>) {
    if j.checked_add(0x38).is_none_or(|e| e > data.len()) {
        return;
    }
    let mut h = [0u32; 12];
    for (k, v) in h.iter_mut().enumerate() {
        *v = u32_of(data, j + 4 * k).unwrap_or(0);
    }
    let (slct_tbl, slct_cnt, slct_sec, slct_sz) = (h[2] as usize, h[3] as usize, h[6] as usize, h[7] as usize);
    let (code_sec, code_sz, ctrl_sec, ctrl_sz) = (h[8] as usize, h[9] as usize, h[10] as usize, h[11] as usize);
    let fits =
        |off: usize, sz: usize| j.checked_add(off).and_then(|x| x.checked_add(sz)).is_some_and(|e| e <= data.len());
    let table_fits = slct_cnt
        .checked_mul(8)
        .and_then(|n| j.checked_add(slct_tbl)?.checked_add(n))
        .is_some_and(|e| e <= data.len());
    if !(slct_cnt > 0
        && slct_cnt < 100000
        && table_fits
        && fits(slct_sec, slct_sz)
        && fits(ctrl_sec, ctrl_sz)
        && fits(code_sec, code_sz)
        && slct_sz > 0
        && ctrl_sz > 0
        && code_sz > 0)
    {
        return;
    }
    for i in 0..slct_cnt {
        let Some(so) = u32_at(data, j + slct_tbl + i * 8).ok().map(|v| v as usize) else { continue };
        let Some(sp) = j.checked_add(slct_sec).and_then(|x| x.checked_add(so)) else { continue };
        if sp.checked_add(0x38).is_none_or(|e| e > data.len()) || !data[sp..].starts_with(b"SLCT") {
            continue;
        }
        let (Some(s_ctrl_off), Some(s_ctrl_sz), Some(s_code_off), Some(s_code_sz)) = (
            u32_of(data, sp + 0x28).map(|v| v as usize),
            u32_of(data, sp + 0x2c).map(|v| v as usize),
            u32_of(data, sp + 0x30).map(|v| v as usize),
            u32_of(data, sp + 0x34).map(|v| v as usize),
        ) else {
            continue;
        };
        let (Some(mut cpos), Some(mut kpos)) = (
            j.checked_add(ctrl_sec).and_then(|x| x.checked_add(s_ctrl_off)),
            j.checked_add(code_sec).and_then(|x| x.checked_add(s_code_off)),
        ) else {
            continue;
        };
        let (Some(cend), Some(kend)) = (cpos.checked_add(s_ctrl_sz), kpos.checked_add(s_code_sz)) else { continue };
        if cend > data.len() || kend > data.len() {
            continue;
        }
        let mut items = Vec::new();
        while cpos.checked_add(0xd8).is_some_and(|e| e <= cend) {
            if data[cpos..cpos + 4] != CONTROL_MAGIC || u32_of(data, cpos + 4) != Some(CONTROL_ID) {
                break;
            }
            let Some(cs) = u32_of(data, cpos + 0x44).map(|v| v as usize) else { break };
            if cs == 0 || kpos.checked_add(cs).is_none_or(|e| e > kend) {
                break;
            }
            if let Some((st, id)) = xc3_stage(data, cpos, kpos, cs, out) {
                items.push((st, id));
            }
            covered.insert(cpos);
            cpos += 0xd8;
            match kpos.checked_add((cs + 0xff) & !0xff) {
                Some(v) => kpos = v,
                None => break,
            }
        }
        if !items.is_empty() {
            xc3_pair(&items, out);
        }
    }
}

/// The xbc1 header at the start of `buf`: kind (1 zlib or 3 zstd), unpacked bytes, stored bytes.
fn xbc1_header(buf: &[u8]) -> Option<(u32, usize, usize)> {
    if buf.len() < 16 || !buf.starts_with(b"xbc1") {
        return None;
    }
    let kind = u32_of(buf, 4)?;
    if kind != 1 && kind != 3 {
        return None;
    }
    let unc = u32_of(buf, 8)? as usize;
    let comp = u32_of(buf, 12)? as usize;
    if unc == 0 || comp == 0 || unc > XC3_MAX_UNPACKED || comp > XC3_MAX_UNPACKED {
        return None;
    }
    Some((kind, unc, comp))
}

/// A zlib stream unpacked, refusing one that would grow past `limit`.
fn inflate_zlib(payload: &[u8], limit: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    ZlibDecoder::new(payload).take(limit as u64 + 1).read_to_end(&mut out).ok()?;
    (out.len() <= limit).then_some(out)
}

/// One xbc1 payload (kind 1 zlib or 3 zstd), unpacked to exactly `unc` bytes.
fn inflate_xbc1(payload: &[u8], kind: u32, unc: usize, decoder: &mut Decoder) -> Option<Vec<u8>> {
    let out = match kind {
        1 => inflate_zlib(payload, unc)?,
        3 => decoder.decompress(payload, "an xbc1 stream").ok()?,
        _ => return None,
    };
    (out.len() == unc).then_some(out)
}

/// XC3's embedded shader records in `data`: HCPS/SLCT containers, Firehawk `ARC\0` blocks and their nested `cmp\0`
/// streams, contiguous control runs, and NDSR opcode streams.
fn xc3_programs(data: &[u8], out: &mut Found, decoder: &mut Decoder) {
    let mut covered: HashSet<usize> = HashSet::new();
    // 1. HCPS (SPCH) containers.
    let mut j = 0;
    while let Some(pos) = find_from(data, b"HCPS", j) {
        j = pos + 4;
        xc3_hcps_at(data, pos, out, &mut covered);
    }
    // 2. Firehawk ARC\0 records and nested cmp\0zlib/zstd streams.
    if data.starts_with(b"ARC\0") {
        if find_from(data, &CONTROL_MAGIC, 0).is_some() {
            xc3_firehawk(data, out, Some(&mut covered));
        }
        let mut p = 0;
        while let Some(pos) = find_from(data, b"cmp\0", p) {
            p = pos + 4;
            let Some(end16) = pos.checked_add(16) else { continue };
            if end16 > data.len() {
                continue;
            }
            let codec = &data[pos + 4..pos + 8];
            if codec != &b"zlib"[..] && codec != &b"zstd"[..] {
                continue;
            }
            let csz = u32_of(data, pos + 8).unwrap_or(0) as usize;
            let usz = u32_of(data, pos + 12).unwrap_or(0) as usize;
            if csz == 0 {
                continue;
            }
            let Some(end) = end16.checked_add(csz) else { continue };
            if end > data.len() {
                continue;
            }
            let payload = &data[end16..end];
            let sub = if codec == &b"zstd"[..] {
                decoder
                    .decompress(payload, "a cmp block")
                    .ok()
                    .filter(|d| d.len() <= XC3_MAX_UNPACKED && (usz == 0 || d.len() <= usz))
            } else {
                inflate_zlib(payload, XC3_MAX_UNPACKED)
            };
            let Some(sub) = sub else { continue };
            if find_from(&sub, &CONTROL_MAGIC, 0).is_none() {
                continue;
            }
            out.container += 1;
            xc3_firehawk(&sub, out, None);
        }
    }
    // 3. Remaining control blocks not handled by HCPS / Firehawk (contiguous runs, and NDSR).
    let mut ctrls = Vec::new();
    for pos in find_all(data, &CONTROL_MAGIC) {
        if !covered.contains(&pos)
            && pos.checked_add(0xd8).is_some_and(|e| e <= data.len())
            && u32_of(data, pos + 4) == Some(CONTROL_ID)
        {
            ctrls.push(pos);
        }
    }
    if ctrls.is_empty() {
        return;
    }
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut cur = vec![ctrls[0]];
    for &c in &ctrls[1..] {
        if c == cur[cur.len() - 1] + 0xd8 {
            cur.push(c);
        } else {
            runs.push(std::mem::take(&mut cur));
            cur.push(c);
        }
    }
    runs.push(cur);
    for run in runs {
        let Some(last) = run.last() else { continue };
        let Some(pos) = last.checked_add(0xd8).and_then(|v| v.checked_add(0xfff)).map(|v| v & !0xfff) else { continue };
        if pos >= data.len() {
            continue;
        }
        let mut pos = pos;
        let mut items = Vec::new();
        for &c in &run {
            let cs = u32_of(data, c + 0x44).unwrap_or(0) as usize;
            if cs == 0 || pos.checked_add(cs).is_none_or(|e| e > data.len()) {
                break;
            }
            if let Some((st, id)) = xc3_stage(data, c, pos, cs, out) {
                items.push((st, id));
            }
            match pos.checked_add((cs + 0xff) & !0xff) {
                Some(v) => pos = v,
                None => break,
            }
        }
        xc3_pair(&items, out);
    }
    if data.starts_with(b"NDSR") {
        let lo = ctrls[0];
        let hi = ctrls[ctrls.len() - 1] + 0xd8;
        let mut items = Vec::new();
        let mut k = 0;
        while k + 16 < data.len() {
            let ctrl = u32_of(data, k).unwrap_or(0) as usize;
            let code_off = u32_of(data, k + 8).unwrap_or(0) as usize;
            let field = u32_of(data, k + 12).unwrap_or(0);
            let size = (field >> 4) as usize;
            if lo <= ctrl
                && ctrl < hi
                && code_off > 0
                && code_off < lo
                && size > 0
                && code_off.checked_add(size).is_some_and(|e| e <= data.len())
            {
                items.extend(xc3_stage(data, ctrl, code_off, size, out));
            }
            k += 4;
        }
        xc3_pair(&items, out);
    }
}

/// The shaders of one inflated record and of any `xbc1` stream it holds (up to [`XC3_NEST`] deep).
fn xc3_blob(data: &[u8], out: &mut Found, decoder: &mut Decoder, depth: usize) {
    out.container += 1; // (each blob's offsets are its own)
    xc3_programs(data, out, decoder);
    if depth < XC3_NEST {
        xc3_scan_bytes(data, out, decoder, depth + 1);
    }
}

/// Each `xbc1` stream in `data`, inflated and read by [`xc3_blob`].
fn xc3_scan_bytes(data: &[u8], out: &mut Found, decoder: &mut Decoder, depth: usize) {
    let mut at = 0;
    while at < data.len() {
        let Some(p) = find_from(data, b"xbc1", at) else { break };
        at = p + 4;
        let Some((kind, unc, comp)) = data.get(p..).and_then(xbc1_header) else { continue };
        let Some(payload_off) = p.checked_add(XBC1_HEADER) else { continue };
        let Some(end) = payload_off.checked_add(comp) else { continue };
        if end > data.len() {
            continue;
        }
        let Some(blob) = inflate_xbc1(&data[payload_off..end], kind, unc, decoder) else { continue };
        xc3_blob(&blob, out, decoder, depth);
        at = end;
    }
}

/// One XC3 `.ard` file: each `xbc1` stream found in it (a large one is read in ranges, never held whole), inflated and
/// walked by [`xc3_blob`].
fn ard_programs(romfs: &dyn Romfs, rel: &str, decoder: &mut Decoder) -> FileFound {
    let name = rel.rsplit('/').next().unwrap_or_default().to_string();
    let (mut found, mut skipped) = (Found::default(), Vec::new());
    let size = match romfs.size(rel) {
        Ok(s) => s,
        Err(e) => return (found, vec![format!("{name} skipped: {e}")]),
    };
    if size <= XC3_WHOLE {
        match romfs.read(rel) {
            Ok(data) => xc3_scan_bytes(&data, &mut found, decoder, 0),
            Err(e) => skipped.push(format!("{name} skipped: {e}")),
        }
        return (found, skipped);
    }
    let mut off = 0u64;
    while off < size {
        let want = usize::try_from(size - off).unwrap_or(usize::MAX).min(XC3_CHUNK + 3);
        let chunk = match romfs.read_range(rel, off, want) {
            Ok(c) => c,
            Err(e) => {
                skipped.push(format!("{name} skipped at {off}: {e}"));
                break;
            }
        };
        if chunk.is_empty() {
            break;
        }
        let limit = chunk.len();
        let mut at = 0;
        while let Some(p) = find_from(&chunk[..limit], b"xbc1", at) {
            if p >= XC3_CHUNK {
                break;
            }
            at = p + 4;
            let file_at = off + p as u64;
            let parsed = if p + 16 <= chunk.len() {
                xbc1_header(&chunk[p..p + 16])
            } else {
                match romfs.read_range(rel, file_at, 16) {
                    Ok(h) => xbc1_header(&h),
                    Err(_) => None,
                }
            };
            let Some((kind, unc, comp)) = parsed else { continue };
            let Some(end) = file_at.checked_add(XBC1_HEADER as u64).and_then(|x| x.checked_add(comp as u64)) else {
                continue;
            };
            if end > size {
                continue;
            }
            let payload = match romfs.read_range(rel, file_at + XBC1_HEADER as u64, comp) {
                Ok(p) => p,
                Err(_) => continue,
            };
            if payload.len() != comp {
                continue;
            }
            let Some(blob) = inflate_xbc1(&payload, kind, unc, decoder) else { continue };
            xc3_blob(&blob, &mut found, decoder, 0);
        }
        off += XC3_CHUNK as u64;
    }
    (found, skipped)
}

/// One container's programs, all of them or none (a container this cannot read is skipped whole): into `out`, its
/// place there given back when it is skipped.
fn programs_in(data: &[u8], out: &mut Found) -> Got<()> {
    let mut mine = Found { container: out.container, ..Found::default() };
    match data.get(..4) {
        Some(b"BAHS") => bahs_programs(data, &mut mine)?,
        Some(b"NDSR") => ndsr_programs(data, 0, &mut mine)?,
        Some(b"NDVE") => ndve_programs(data, &mut mine)?,
        _ => bnsh_all(data, &mut mine)?,
    }
    // (its stages after the file's so far, each once: a container's places are its own)
    let first = out.stages.len() as u32;
    out.stages.extend(mine.stages);
    out.programs.extend(mine.programs.into_iter().map(|p| p.into_iter().map(|i| i + first).collect()));
    out.container = mine.container + 1;
    Ok(())
}

/// The files of a SARC as the census reads them (the data start at +0x0c, the count at +0x1a, the table at +0x20).
/// A file must start past the table (one that starts inside it is the archive's own bytes: a SARC holding itself).
fn sarc_files(data: &[u8]) -> Got<Vec<&[u8]>> {
    let start = u32_at(data, 0x0c)? as usize;
    let count = usize::from(u16_at(data, 0x1a)?);
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let (st, end) = (u32_at(data, 0x28 + k * 16)? as usize, u32_at(data, 0x2c + k * 16)? as usize);
        if start + st < 0x20 + 16 * count {
            return Err(Short);
        }
        out.push(slice(data, start + st, start + end));
    }
    Ok(out)
}

/// The containers of a file: itself, or each file when it is an archive (unpacked on the way), each handed to `f`.
/// Stops at the first file that does not unpack, at SARCs nested deeper than [`SARC_DEPTH`], and once the file's
/// archives have unpacked to more than `budget` bytes.
fn blobs(
    data: Vec<u8>,
    decoder: &mut Decoder,
    depth: usize,
    budget: &mut usize,
    f: &mut dyn FnMut(&[u8]),
) -> std::result::Result<(), String> {
    if !data.starts_with(b"SARC") {
        f(&data);
        return Ok(());
    }
    if depth >= SARC_DEPTH {
        return Err("SARCs nested too deep".to_string());
    }
    let inner = sarc_files(&data).map_err(|_| "a SARC cut short".to_string())?;
    for file in inner {
        let file = decoder.unpack(file, "a file of the archive").map_err(|_| "no dictionary fits".to_string())?;
        *budget = budget.checked_sub(file.len()).ok_or_else(|| "unpacks to more than 1 GB".to_string())?;
        blobs(file, decoder, depth + 1, budget, f)?;
    }
    Ok(())
}

/// The files the census reads, in its order: each folder of [`FOLDERS`] walked by name, a folder's files before its
/// folders, its `.zs`, `.bfsha`, `.sarc` and `.pck` files; then XC3's `.ard` archives and its root `ndsr.pck` (the
/// `__aoc/` copies are the same archives again).
pub fn archives(romfs: &dyn Romfs) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for folder in FOLDERS {
        let mut files: Vec<String> = romfs
            .files_under(folder)?
            .into_iter()
            .filter(|f| {
                let n = f.rsplit('/').next().unwrap_or_default();
                n.ends_with(".zs") || [".bfsha", ".sarc", ".pck"].iter().any(|s| n.contains(s))
            })
            .collect();
        files.sort_by(|a, b| walk_order(a, b));
        for f in files {
            if !out.contains(&f) {
                out.push(f);
            }
        }
    }
    let mut xc3: Vec<String> = romfs
        .files()?
        .into_iter()
        .filter(|f| {
            if f.starts_with("__aoc/") {
                return false;
            }
            let n = f.rsplit('/').next().unwrap_or_default().to_ascii_lowercase();
            n.ends_with(".ard") || n == "ndsr.pck"
        })
        .collect();
    xc3.sort();
    for f in xc3 {
        if !out.contains(&f) {
            out.push(f);
        }
    }
    Ok(out)
}

/// The order a walk of the folders meets two files in: by name, but a folder's own files before what is in its
/// folders.
fn walk_order(a: &str, b: &str) -> std::cmp::Ordering {
    let (pa, pb): (Vec<&str>, Vec<&str>) = (a.split('/').collect(), b.split('/').collect());
    for i in 0..pa.len().min(pb.len()) {
        if pa[i] != pb[i] {
            let (fa, fb) = (i + 1 == pa.len(), i + 1 == pb.len());
            return fb.cmp(&fa).then(pa[i].cmp(pb[i]));
        }
    }
    pa.len().cmp(&pb.len())
}

/// What the census found.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Census {
    /// The stages, each once: (key, stage, control, code).
    pub stages: Vec<(u64, u16, Vec<u8>, Vec<u8>)>,
    /// The programs, each once: their stages' indices, sorted.
    pub programs: Vec<Vec<u32>>,
    /// The programs added from an external XC3 pipeline key list, when one was given (0 otherwise).
    pub seed_programs: usize,
    /// The files and containers skipped, each with why.
    pub skipped: Vec<String>,
}

impl Census {
    /// The list's bytes.
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = b"HKSEED01".to_vec();
        out.extend_from_slice(&(self.programs.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.stages.len() as u32).to_le_bytes());
        for (key, stage, control, code) in &self.stages {
            out.extend_from_slice(&key.to_le_bytes());
            out.extend_from_slice(&u32::from(*stage).to_le_bytes());
            out.extend_from_slice(&(control.len() as u32).to_le_bytes());
            out.extend_from_slice(&(code.len() as u32).to_le_bytes());
            out.extend_from_slice(control);
            out.extend_from_slice(code);
        }
        for ids in &self.programs {
            out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
            for i in ids {
                out.extend_from_slice(&i.to_le_bytes());
            }
        }
        out
    }
}

/// One file's programs and what of it was skipped.
type FileFound = (Found, Vec<String>);

/// One file's programs (and what was skipped), in its containers' order.
fn file_programs(romfs: &dyn Romfs, rel: &str, decoder: &mut Decoder) -> FileFound {
    let name = rel.rsplit('/').next().unwrap_or_default().to_string();
    if name.to_ascii_lowercase().ends_with(".ard") {
        return ard_programs(romfs, rel, decoder);
    }
    let (mut found, mut skipped) = (Found::default(), Vec::new());
    let data = match romfs.read(rel) {
        Ok(d) => d,
        Err(e) => return (found, vec![format!("{name} skipped: {e}")]),
    };
    let data = match decoder.unpack(&data, &name) {
        Ok(d) => d,
        Err(_) => return (found, vec![format!("{name} skipped: no dictionary fits")]),
    };
    let mut k = 0;
    let mut budget = FILE_BUDGET.saturating_sub(data.len());
    let walked = blobs(data, decoder, 0, &mut budget, &mut |blob| {
        match programs_in(blob, &mut found) {
            Ok(()) => {}
            Err(Short) => {
                skipped.push(format!("{name} container {k} {:?} skipped", String::from_utf8_lossy(slice(blob, 0, 4))))
            }
        }
        k += 1;
    });
    if let Err(e) = walked {
        skipped.push(format!("{name} skipped: {e}"));
    }
    (found, skipped)
}

/// One stage in the list: its key is the hash of the 0xd8 control bytes and the code area they size (the runtime
/// keys a stage by the code's FNV instead, from the same bytes), shared with any stage whose bytes match.
fn add_stage(out: &mut Census, index: &mut HashMap<u64, u32>, (stage, mut control, mut code): Stage) -> u32 {
    let end = u32::from_le_bytes(control[0x44..0x48].try_into().expect("a control section")) as usize;
    control.truncate(0xd8);
    if end <= code.len() {
        code.truncate(end);
    }
    let mut h = sha1_smol::Sha1::new();
    h.update(&control);
    h.update(&code);
    let key = u64::from_le_bytes(h.digest().bytes()[..8].try_into().expect("8 bytes"));
    *index.entry(key).or_insert_with(|| {
        out.stages.push((key, stage, control, code));
        (out.stages.len() - 1) as u32
    })
}

/// The census of `romfs`, its files read by `jobs` workers (the list is the same for any number).
pub fn census(romfs: &dyn Romfs, jobs: usize, progress: &(dyn Fn(f64) + Sync)) -> Result<Census> {
    census_with_seed(romfs, jobs, progress, None)
}

/// The census of `romfs`, then the programs an external XC3 `NXPKEYS2` pipeline key list names that the archive walk
/// did not pair (see `add_pipeline_seed`).
pub fn census_with_seed(
    romfs: &dyn Romfs,
    jobs: usize,
    progress: &(dyn Fn(f64) + Sync),
    seed: Option<&[u8]>,
) -> Result<Census> {
    let dicts = if romfs.has(DICTIONARY_PACK) { Dictionaries::load(romfs)? } else { Dictionaries::none() };
    let paths = archives(romfs)?;
    let results: Vec<Mutex<Option<FileFound>>> = paths.iter().map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..jobs.clamp(1, paths.len().max(1)) {
            s.spawn(|| {
                let mut decoder = dicts.decoder();
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    let Some(path) = paths.get(i) else { break };
                    let got = file_programs(romfs, path, &mut decoder);
                    *results[i].lock().unwrap_or_else(|p| p.into_inner()) = Some(got);
                    progress(done.fetch_add(1, Ordering::SeqCst) as f64 / paths.len() as f64);
                }
            });
        }
    });
    let mut out = Census::default();
    let mut index: HashMap<u64, u32> = HashMap::new();
    let mut seen: HashSet<Vec<u32>> = HashSet::new();
    for slot in results {
        let (found, skipped) = slot.into_inner().unwrap_or_else(|p| p.into_inner()).unwrap_or_default();
        out.skipped.extend(skipped);
        // (each of the file's stages hashed once, the first time a program names it: the list's order as before;
        // then the stages no program names: XC3's standalone stages, which the seed's index still finds)
        let mut global: Vec<Option<u32>> = vec![None; found.stages.len()];
        let mut stages: Vec<Option<Stage>> = found.stages.into_iter().map(Some).collect();
        for local in found.programs {
            let mut ids = Vec::with_capacity(local.len());
            for l in local {
                let l = l as usize;
                if let Some(id) = global[l] {
                    ids.push(id);
                    continue;
                }
                let id = add_stage(&mut out, &mut index, stages[l].take().expect("a stage named once"));
                global[l] = Some(id);
                ids.push(id);
            }
            ids.sort_unstable();
            ids.dedup();
            if seen.insert(ids.clone()) {
                out.programs.push(ids);
            }
        }
        for s in stages.into_iter().flatten() {
            add_stage(&mut out, &mut index, s);
        }
    }
    // (a compute stage is a program by itself, even when no container paired it)
    let computes: Vec<u32> =
        out.stages.iter().enumerate().filter(|(_, s)| (s.1 & 7) == 5).map(|(i, _)| i as u32).collect();
    for id in computes {
        let ids = vec![id];
        if seen.insert(ids.clone()) {
            out.programs.push(ids);
        }
    }
    if let Some(seed) = seed {
        match add_pipeline_seed(seed, &mut out, &mut seen) {
            Ok(n) => out.seed_programs = n,
            Err(why) => out.skipped.push(format!("pipeline key list skipped: {why}")),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn control(stage: u16, code_bytes: u32) -> Vec<u8> {
        let mut c = vec![0u8; 0xd8];
        c[..4].copy_from_slice(&CONTROL_MAGIC);
        c[0x44..0x48].copy_from_slice(&code_bytes.to_le_bytes());
        c[0x56..0x58].copy_from_slice(&stage.to_le_bytes());
        c
    }

    /// An NDSR of a vertex and a fragment stage and a compute stage.
    fn ndsr() -> Vec<u8> {
        let mut d = b"NDSR".to_vec();
        d.resize(0x0c, 0);
        d.extend_from_slice(&6u32.to_le_bytes());
        d.resize(0x14 + 8 * 6, 0);
        let mut items = Vec::new();
        for (ty, stage, code) in [(0u32, 0u16, b"vvvv"), (3, 1, b"ffff"), (6, 5, b"cccc")] {
            let c = d.len();
            d.extend_from_slice(&control(stage, 4));
            let x = d.len();
            d.extend_from_slice(code);
            items.push((c as u32, ty));
            items.push((x as u32, ty + 1));
        }
        for (i, (at, ty)) in items.into_iter().enumerate() {
            d[0x14 + 8 * i..0x18 + 8 * i].copy_from_slice(&at.to_le_bytes());
            d[0x18 + 8 * i..0x1c + 8 * i].copy_from_slice(&(4 << 4 | ty).to_le_bytes());
        }
        d
    }

    #[test]
    fn an_ndsr_holds_a_graphics_program_and_a_compute_one() {
        let mut f = Found::default();
        programs_in(&ndsr(), &mut f).unwrap();
        let p: Vec<Vec<&Stage>> =
            f.programs.iter().map(|ids| ids.iter().map(|&i| &f.stages[i as usize]).collect()).collect();
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].len(), 1, "the compute stage comes first, alone");
        assert_eq!(p[0][0].2, b"cccc");
        assert_eq!(p[1].iter().map(|s| s.0).collect::<Vec<_>>(), [0, 1]);
    }

    /// A BNSH of `variations` variations, each naming one program whose nine stages are all one stage.
    fn bnsh_of_one_stage(variations: usize) -> Vec<u8> {
        let (vars, program, slot) = (0x100, 0x100 + 64 * variations, 0x100 + 64 * variations + 80);
        let control_at = slot + 32;
        let code_at = control_at + 0xd8;
        let size = code_at + 4;
        let mut d = vec![0u8; size];
        d[..4].copy_from_slice(b"BNSH");
        d[12..14].copy_from_slice(&[0xFF, 0xFE]);
        d[28..32].copy_from_slice(&(size as u32).to_le_bytes());
        d[96..100].copy_from_slice(b"grsc");
        d[124..128].copy_from_slice(&(variations as u32).to_le_bytes());
        d[128..136].copy_from_slice(&(vars as u64).to_le_bytes());
        for i in 0..variations {
            d[vars + i * 64 + 16..vars + i * 64 + 24].copy_from_slice(&(program as u64).to_le_bytes());
        }
        for rel in SLOTS {
            d[program + rel..program + rel + 8].copy_from_slice(&(slot as u64).to_le_bytes());
        }
        d[slot + 8..slot + 16].copy_from_slice(&(control_at as u64).to_le_bytes());
        d[slot + 16..slot + 24].copy_from_slice(&(code_at as u64).to_le_bytes());
        d[slot + 24..slot + 28].copy_from_slice(&4u32.to_le_bytes());
        d[slot + 28..slot + 32].copy_from_slice(&0xd8u32.to_le_bytes());
        d[control_at..control_at + 0xd8].copy_from_slice(&control(1, 4));
        d[code_at..code_at + 4].copy_from_slice(b"code");
        d
    }

    #[test]
    fn a_stage_named_many_times_is_one_copy() {
        let mut f = Found::default();
        programs_in(&bnsh_of_one_stage(2000), &mut f).unwrap();
        assert_eq!(f.programs.len(), 2000);
        assert_eq!(f.stages.len(), 1, "2000 variations x 9 slots of one stage: one copy, not 18,000");
    }

    #[test]
    fn a_bahs_head_of_no_bytes_is_refused_not_walked_four_billion_times() {
        let mut d = b"BAHS".to_vec();
        d.resize(0x200, 0);
        // (no stages; the program table at data +0x150 + 0x20: 0xffffffff heads, each of 0 bytes)
        d[0x150..0x154].copy_from_slice(&0x20u32.to_le_bytes());
        d[0x174..0x178].copy_from_slice(&u32::MAX.to_le_bytes());
        let started = std::time::Instant::now();
        assert!(programs_in(&d, &mut Found::default()).is_err());
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
    }

    #[test]
    fn a_sarc_holding_itself_is_refused() {
        // (one file, from the archive's first byte to its last: the archive itself)
        let mut d = b"SARC".to_vec();
        d.resize(0x40, 0);
        d[0x1a..0x1c].copy_from_slice(&1u16.to_le_bytes());
        d[0x2c..0x30].copy_from_slice(&0x40u32.to_le_bytes());
        let mut budget = FILE_BUDGET;
        let mut seen = 0;
        let got = blobs(d, &mut Decoder::plain(), 0, &mut budget, &mut |_| seen += 1);
        assert!(got.is_err() && seen == 0, "{got:?}");
    }

    #[test]
    fn sarcs_nest_three_deep_at_most_and_a_file_unpacks_to_its_budget() {
        let nest = |inner: Vec<u8>| crate::sarc::tests::build(&[("x", &inner)]);
        let mut d = b"leaf".to_vec();
        for _ in 0..4 {
            d = nest(d);
        }
        let mut budget = FILE_BUDGET;
        assert!(blobs(d.clone(), &mut Decoder::plain(), 0, &mut budget, &mut |_| {}).is_err(), "four deep");
        let mut tiny = 16;
        assert!(blobs(nest(vec![0; 64]), &mut Decoder::plain(), 0, &mut tiny, &mut |_| {}).is_err(), "past the budget");
    }

    #[test]
    fn the_pairs_found_in_one_pass_are_find_all_s() {
        let mut d = Vec::new();
        for i in 0..4000u32 {
            d.extend_from_slice(&(i % 7).to_le_bytes());
            d.extend_from_slice(&[0; 4][..(i % 3) as usize * 2]);
        }
        let wanted: HashSet<u32> = (0..9).collect();
        let pairs = pairs_of(&d, wanted.clone());
        for w in wanted {
            let mut pair = w.to_le_bytes().to_vec();
            pair.extend_from_slice(&[0; 4]);
            assert_eq!(pairs.get(&w).cloned().unwrap_or_default(), find_all(&d, &pair), "{w}");
        }
    }

    #[test]
    fn the_same_stage_twice_is_one_and_the_list_is_the_same_each_time() {
        let d = std::env::temp_dir().join(format!("build-assets-census-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("Lib/agl")).unwrap();
        std::fs::create_dir_all(d.join("Pack")).unwrap();
        std::fs::write(d.join("Pack/ZsDic.pack.zs"), crate::zs::compress(&crate::sarc::tests::build(&[]))).unwrap();
        std::fs::write(d.join("Lib/agl/a.pck"), ndsr()).unwrap();
        std::fs::write(d.join("Lib/agl/b.pck.zs"), crate::zs::compress(&ndsr())).unwrap();
        std::fs::write(d.join("Lib/agl/c.pck"), b"BAHSshort").unwrap();
        let romfs = crate::romfs::Folder::new(&d).unwrap();
        let one = census(&romfs, 1, &|_| {}).unwrap();
        let three = census(&romfs, 3, &|_| {}).unwrap();
        assert_eq!(one, three);
        assert_eq!(one.stages.len(), 3);
        assert_eq!(one.programs.len(), 2);
        assert_eq!(one.skipped.len(), 1, "the BAHS cut short");
        let bytes = one.bytes();
        assert!(bytes.starts_with(b"HKSEED01"));
        assert_eq!(&bytes[8..16], &[2, 0, 0, 0, 3, 0, 0, 0]);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_folder_s_files_come_before_its_folders() {
        let mut v = vec!["Lib/a/x.zs", "Lib/b.zs", "Lib/a.zs", "Lib/c/d/e.zs", "Lib/c/a.zs"];
        v.sort_by(|a, b| walk_order(a, b));
        assert_eq!(v, ["Lib/a.zs", "Lib/b.zs", "Lib/a/x.zs", "Lib/c/a.zs", "Lib/c/d/e.zs"]);
    }

    fn xc3_control(stage: u16, end: u32) -> Vec<u8> {
        let mut c = control(stage, end);
        c[4..8].copy_from_slice(&CONTROL_ID.to_le_bytes());
        c[0x38..0x3c].copy_from_slice(&end.to_le_bytes());
        c
    }

    /// An HCPS container of one SLCT group: a vertex stage and a fragment stage, their code at 0x100 steps.
    fn xc3_hcps() -> Vec<u8> {
        let (slct_tbl, slct_sec, ctrl_sec, code_sec) = (0x38usize, 0x40usize, 0x80usize, 0x230usize);
        let (ctrl_sz, code_sz) = (2 * 0xd8usize, 0x200usize);
        let mut d = vec![0u8; code_sec + code_sz];
        d[..4].copy_from_slice(b"HCPS");
        for (k, v) in [
            (2usize, slct_tbl as u32),
            (3, 1),
            (6, slct_sec as u32),
            (7, 0x38),
            (8, code_sec as u32),
            (9, code_sz as u32),
            (10, ctrl_sec as u32),
            (11, ctrl_sz as u32),
        ] {
            d[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        d[slct_tbl..slct_tbl + 4].copy_from_slice(&0u32.to_le_bytes());
        d[slct_sec..slct_sec + 4].copy_from_slice(b"SLCT");
        for (k, v) in [(0x28usize, 0), (0x2c, ctrl_sz as u32), (0x30, 0), (0x34, code_sz as u32)] {
            d[slct_sec + k..slct_sec + k + 4].copy_from_slice(&v.to_le_bytes());
        }
        d[ctrl_sec..ctrl_sec + 0xd8].copy_from_slice(&xc3_control(0, 4));
        d[ctrl_sec + 0xd8..ctrl_sec + 2 * 0xd8].copy_from_slice(&xc3_control(1, 4));
        d[code_sec..code_sec + 4].copy_from_slice(b"vvvv");
        d[code_sec + 0x100..code_sec + 0x104].copy_from_slice(b"ffff");
        d
    }

    #[test]
    fn an_hcps_container_pairs_its_vertex_and_fragment_stages() {
        let mut f = Found::default();
        let mut decoder = Decoder::plain();
        xc3_programs(&xc3_hcps(), &mut f, &mut decoder);
        assert_eq!(f.stages.len(), 2);
        assert_eq!(f.programs, vec![vec![0, 1]]);
        assert_eq!(f.stages[0].0, 0);
        assert_eq!(f.stages[0].2, b"vvvv");
        assert_eq!(f.stages[1].0, 1);
        assert_eq!(f.stages[1].2, b"ffff");
    }

    #[test]
    fn an_xbc1_stream_inflates_to_its_xc3_record() {
        use std::io::Write;
        let record = xc3_hcps();
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(&record).unwrap();
        let packed = enc.finish().unwrap();
        let mut d = Vec::new();
        d.extend_from_slice(b"xbc1");
        d.extend_from_slice(&1u32.to_le_bytes());
        d.extend_from_slice(&(record.len() as u32).to_le_bytes());
        d.extend_from_slice(&(packed.len() as u32).to_le_bytes());
        d.extend_from_slice(&0u32.to_le_bytes());
        d.resize(XBC1_HEADER, 0);
        d.extend_from_slice(&packed);
        let mut f = Found::default();
        let mut decoder = Decoder::plain();
        xc3_scan_bytes(&d, &mut f, &mut decoder, 0);
        assert_eq!(f.stages.len(), 2);
        assert_eq!(f.programs, vec![vec![0, 1]]);
    }

    #[test]
    fn the_census_reads_xc3_ard_archives_once_and_not_their_aoc_copies() {
        let romfs = crate::romfs::tests::Memory::default()
            .with("bf3.ard", vec![0; 0])
            .with("dlc01/bf3_dlc01.ard", vec![0; 0])
            .with("__aoc/9/bf3.ard", vec![0; 0]);
        assert_eq!(archives(&romfs).unwrap(), ["bf3.ard", "dlc01/bf3_dlc01.ard"]);
    }

    fn nxkeys(records: &[[u64; 3]]) -> Vec<u8> {
        let mut d = XC3_KEYS_MAGIC.to_vec();
        d.extend_from_slice(&0u32.to_le_bytes());
        d.extend_from_slice(&0u32.to_le_bytes());
        for r in records {
            for v in r {
                d.extend_from_slice(&v.to_le_bytes());
            }
            d.extend_from_slice(&0u64.to_le_bytes());
        }
        d.extend_from_slice(&[0xff; 7]); // (a torn last record is ignored)
        d
    }

    fn x3prog(records: &[[u64; 3]]) -> Vec<u8> {
        let mut d = XC3_TRIPLES_MAGIC.to_vec();
        d.extend_from_slice(&(records.len() as u32).to_le_bytes());
        d.extend_from_slice(&0u32.to_le_bytes());
        for r in records {
            for v in r {
                d.extend_from_slice(&v.to_le_bytes());
            }
        }
        d
    }

    #[test]
    fn the_pipeline_key_seed_adds_programs_the_archives_left_unpaired() {
        let stage = |kind: u16, code: &[u8]| (0u64, kind, Vec::new(), code.to_vec());
        let stages = vec![
            stage(0, b"vs-a"),
            stage(1, b"fs-a"),
            stage(1, b"fs-a"),
            stage(0, b"vs-b"),
            stage(1, b"fs-b"),
            stage(2, b"gs-b"),
        ];
        let h = code_hash;
        let records = [
            [h(b"vs-a"), h(b"fs-a"), 0],
            [h(b"vs-a"), h(b"fs-a"), 0],
            [h(b"vs-b"), 0, 0],
            [h(b"vs-b"), h(b"fs-b"), 0],
            [h(b"vs-a"), h(b"fs-a"), h(b"gs-b")],
            [0, h(b"fs-a"), 0],
            [h(b"vs-a"), h(b"fs-none"), 0],
        ];
        for seed in [nxkeys(&records), x3prog(&records)] {
            let mut out = Census { stages: stages.clone(), programs: vec![vec![3, 4]], ..Census::default() };
            let mut seen: HashSet<Vec<u32>> = out.programs.iter().cloned().collect();
            assert_eq!(add_pipeline_seed(&seed, &mut out, &mut seen), Ok(5));
            assert_eq!(
                out.programs,
                vec![vec![3, 4], vec![0, 1], vec![0, 2], vec![3], vec![0, 1, 5], vec![0, 2, 5]]
            );
        }
    }

    #[test]
    fn the_repositorys_xc3_program_seed_has_the_games_combinations() {
        let packed = include_bytes!("../../../../assets/pipeline_states/xc3_program_seed.bin.xz");
        let seed = crate::pipelines::unpack(packed, XC3_PROGRAM_SEED, Some(XC3_SEED_MAX)).unwrap();
        let triples = pipeline_seed_triples(&seed).unwrap();
        assert_eq!(triples.len(), 21_645);
        assert!(triples.iter().all(|h| h[0] != 0));
        assert_eq!(triples.iter().filter(|h| h[1] != 0).count(), 20_505);
        assert_eq!(triples.iter().filter(|h| h[2] != 0).count(), 4_699);
    }

    #[test]
    fn a_pipeline_key_list_that_is_not_one_is_refused() {
        let mut out = Census::default();
        let mut seen = HashSet::new();
        assert!(add_pipeline_seed(b"NOPEKEYS", &mut out, &mut seen).is_err());
        let mut d = nxkeys(&[[1, 2, 0]]);
        d[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(add_pipeline_seed(&d, &mut out, &mut seen).is_err());
        let mut d = x3prog(&[[1, 2, 0]]);
        d.truncate(d.len() - 1);
        assert!(add_pipeline_seed(&d, &mut out, &mut seen).is_err());
    }

    #[test]
    fn matches_do_not_overlap() {
        assert_eq!(find_all(&[0; 9], &[0; 4]), [0, 4]);
        assert_eq!(find_all(b"abcabc", b"bc"), [1, 4]);
    }
}
