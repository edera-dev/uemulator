//! The persistent translation cache (`docs/plans/40-jit-persistence.md`): compiled blocks kept
//! between runs, keyed by the exact guest bytes they were compiled from, so a warm boot copies
//! them into the code buffer instead of compiling them again.
//!
//! A block's code is a pure function of its decoded instructions (so of its guest bytes), their
//! offsets in the page, a few generator switches (`flags`), the host's features and this build,
//! plus the addresses it is placed at and calls (`jit/reloc.rs`). The first three are the key,
//! compared byte for byte on every hit; host and build are the file's fingerprint; the addresses
//! are relocated. Nothing about the guest's physical layout is in the key: the same code at another
//! physical address (KASLR, a page-cache page reloaded elsewhere) hits too. Machine state the
//! generated code depends on (CPL, CR0/CR4, the SVM guest flag, CET) is tested at run time, never
//! at translation, which is what lets blocks be keyed by physical address alone in the first
//! place (`06-jit.md`).
//!
//! The file is read once (`PersistentCache::new`) and written whole (`save`): at the end of a run,
//! before a suspend, or when the host asks. Records made during a run are kept in memory up to
//! the size cap; a save keeps what this run used or made first, then older entries by the run
//! that last used them, until the cap. A file that is truncated, corrupt, from another build or
//! another host is treated as empty and overwritten by the next save.

#[cfg(freestanding)]
use alloc::collections::BTreeMap as HashMap;
#[cfg(not(freestanding))]
use std::collections::HashMap;

#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Mutex;

use super::native::{CompiledBlock, LinkEntry, LinkSite, ResolveTarget};
use super::reloc::{RelocEncoding, RelocTarget};
use crate::cpu::decode::Insn;

use crate::jit_cache::{JitCacheStats, JitCacheStore};

const MAGIC: [u8; 8] = *b"UEMJITC\0";
/// Bumped whenever the record layout below changes.
const FORMAT_VERSION: u32 = 4;
const HEADER_BYTES: usize = 8 + 4 + 4 + 8 + 8 + 8 + 8;
/// Before each record in the file: the run that last used it and the record's length.
const ENTRY_PREFIX_BYTES: usize = 8;
/// The fixed part of a record (see `RecordView::parse`).
const RECORD_FIXED_BYTES: usize = 8 + 1 + 1 + 2 + 2 + 2 + 4 + 4 + 4 + 4 + 2 + 2;
const LINK_BYTES: usize = 4 + 8 + 4 + 1 + 4 + 4;
const RELOC_BYTES: usize = 4 + 1 + 1 + 4;
const NO_WORD: u32 = u32::MAX;
const ENTRY_CHECKED: u8 = 0;
const ENTRY_BODY: u8 = 1;
const ENTRY_LOOP: u8 = 2;
/// A block is placed at an address with the same remainder modulo this as when it was compiled:
/// the x86-64 generator pads literals and link words to alignments up to 32 bytes from the
/// address it compiles for.
pub(crate) const PLACEMENT_ALIGN: u64 = 64;

/// `flags` bits of a record: the generator switches the code depends on.
pub(crate) const FLAG_ORDERED: u8 = 1 << 0;
pub(crate) const FLAG_CHAINING: u8 = 1 << 1;
pub(crate) const FLAG_EXCLUSIVE_LOOPS: u8 = 1 << 2;
pub(crate) const FLAG_SHADOW_STACK: u8 = 1 << 3;

const ENCODING_BRANCH26: u8 = 0;
const ENCODING_REL32: u8 = 1;
const ENCODING_ABS64: u8 = 2;
const TARGET_SYMBOL: u8 = 0;
const TARGET_INSN: u8 = 1;

/// aarch64 `b`/`bl` immediate field and reach (words).
const IMM26_MASK: u32 = 0x03ff_ffff;
const IMM26_REACH: i64 = 1 << 25;

/// Byte hash used for keys and the file checksum: FxHash's multiply-rotate on 8-byte words, then
/// a finalizer so the low bits (the index's) depend on every input bit. Not cryptographic: the
/// key is compared byte for byte on a hit, and the checksum guards against accidents only.
fn hash_bytes(seed: u64, bytes: &[u8]) -> u64 {
    const MULTIPLIER: u64 = 0x517c_c1b7_2722_0a95;
    let mut hash = seed;
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        hash = (hash.rotate_left(5) ^ word).wrapping_mul(MULTIPLIER);
    }
    let mut tail = [0u8; 8];
    tail[..remainder.len()].copy_from_slice(remainder);
    hash = (hash.rotate_left(5) ^ u64::from_le_bytes(tail) ^ bytes.len() as u64)
        .wrapping_mul(MULTIPLIER);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^ (hash >> 33)
}

/// What a block is found by: the generator switches, the offset of its first instruction in its
/// page and the guest bytes it decoded.
pub(crate) struct BlockKey<'a> {
    pub flags: u8,
    pub page_offset: u16,
    pub guest: &'a [u8],
}

impl BlockKey<'_> {
    fn hash(&self) -> u64 {
        let seed = (self.flags as u64) << 16 | self.page_offset as u64;
        hash_bytes(seed, self.guest)
    }
}

/// The fingerprint of everything outside the key that the code depends on: this build of the
/// library (`build.rs` hashes its sources), the host architecture and the host features the
/// generators test.
pub(crate) fn fingerprint() -> u64 {
    let identity = alloc_format(env!("UEMULATOR_BUILD_ID"));
    hash_bytes(FORMAT_VERSION as u64, identity.as_bytes())
}

fn alloc_format(build: &str) -> String {
    #[cfg(target_arch = "aarch64")]
    let features = format!(
        "aarch64 rcpc={} rcpc2={} lse={} lse2={} aes={} sha3={} crc32={} afp={} cssc={}",
        super::emit::host_has_rcpc(),
        super::emit::host_has_rcpc2(),
        super::emit::host_has_lse(),
        super::emit::host_has_lse2(),
        super::emit::host_has_aes(),
        super::emit::host_has_sha3(),
        super::emit::host_has_crc32(),
        super::host_has_afp(),
        super::emit::host_has_cssc(),
    );
    #[cfg(target_arch = "x86_64")]
    let features = format!(
        "x86_64 {:?} popcnt={} crc32={}",
        super::emit_x64::HostVectorFeatures::detect(),
        super::emit_x64::host_has_popcnt(),
        super::emit_x64::host_has_crc32(),
    );
    format!("{build} {features}")
}

/// A record as stored: everything needed to put the block in another code buffer.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Record {
    pub flags: u8,
    pub page_offset: u16,
    pub guest: Vec<u8>,
    pub insn_count: u16,
    /// The code's address modulo `PLACEMENT_ALIGN` when it was compiled.
    pub placement: u8,
    pub code: Vec<u8>,
    pub body_offset: u32,
    pub inlined: u32,
    pub flag_records_skipped: u32,
    pub links: Vec<StoredLink>,
    pub relocs: Vec<StoredReloc>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StoredLink {
    pub code_offset: u32,
    pub target_rip: u64,
    pub word_offset: Option<u32>,
    pub entry: LinkEntry,
    pub flags_unstored: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StoredTarget {
    /// An index into `arch::relocation_symbols`.
    Symbol(u32),
    Insn(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StoredReloc {
    pub offset: u32,
    pub encoding: RelocEncoding,
    pub target: StoredTarget,
}

fn reloc_width(encoding: RelocEncoding) -> usize {
    match encoding {
        RelocEncoding::Branch26 | RelocEncoding::Rel32 => 4,
        RelocEncoding::Abs64 => 8,
    }
}

impl Record {
    /// The record for a block just compiled at `code_addr` against `symbols` (its segment's
    /// `arch::relocation_symbols`), or `None` when it cannot be relocated: an address that is
    /// none of the symbols, or a block too large for the format. Host addresses are left out of
    /// the stored code (they are filled in at every use), so the file says nothing about where
    /// this process had anything.
    pub(crate) fn from_compiled(
        key: &BlockKey,
        insn_count: usize,
        code_addr: u64,
        compiled: &CompiledBlock,
        symbols: &[u64],
    ) -> Option<Record> {
        let mut code = compiled.code.clone();
        let mut relocs = Vec::with_capacity(compiled.relocs.len());
        for reloc in &compiled.relocs {
            let target = match reloc.target {
                RelocTarget::Insn(index) => StoredTarget::Insn(index),
                RelocTarget::Address(address) => {
                    StoredTarget::Symbol(symbols.iter().position(|&s| s == address)? as u32)
                }
            };
            let offset = reloc.offset as usize;
            if offset + reloc_width(reloc.encoding) > code.len() {
                return None;
            }
            if reloc.encoding == RelocEncoding::Abs64 {
                code[offset..offset + 8].fill(0);
            }
            relocs.push(StoredReloc {
                offset: reloc.offset,
                encoding: reloc.encoding,
                target,
            });
        }
        let mut links = Vec::with_capacity(compiled.links.len());
        for link in &compiled.links {
            if let Some(word) = link.word_offset {
                code.get_mut(word as usize..word as usize + 8)?.fill(0);
            }
            links.push(StoredLink {
                code_offset: link.code_offset,
                target_rip: link.target_rip,
                word_offset: link.word_offset,
                entry: link.entry,
                flags_unstored: link.flags_unstored,
            });
        }
        Some(Record {
            flags: key.flags,
            page_offset: key.page_offset,
            guest: key.guest.to_vec(),
            insn_count: u16::try_from(insn_count).ok()?,
            placement: (code_addr % PLACEMENT_ALIGN) as u8,
            code,
            body_offset: compiled.body_offset,
            inlined: compiled.inlined,
            flag_records_skipped: compiled.flag_records_skipped,
            links,
            relocs,
        })
    }

    fn encoded_len(&self) -> usize {
        RECORD_FIXED_BYTES
            + self.guest.len()
            + self.code.len()
            + self.links.len() * LINK_BYTES
            + self.relocs.len() * RELOC_BYTES
    }

    fn encode(&self, hash: u64, out: &mut Vec<u8>) -> Option<()> {
        out.extend_from_slice(&hash.to_le_bytes());
        out.push(self.flags);
        out.push(self.placement);
        out.extend_from_slice(&self.page_offset.to_le_bytes());
        out.extend_from_slice(&u16::try_from(self.guest.len()).ok()?.to_le_bytes());
        out.extend_from_slice(&self.insn_count.to_le_bytes());
        out.extend_from_slice(&u32::try_from(self.code.len()).ok()?.to_le_bytes());
        out.extend_from_slice(&self.body_offset.to_le_bytes());
        out.extend_from_slice(&self.inlined.to_le_bytes());
        out.extend_from_slice(&self.flag_records_skipped.to_le_bytes());
        out.extend_from_slice(&u16::try_from(self.links.len()).ok()?.to_le_bytes());
        out.extend_from_slice(&u16::try_from(self.relocs.len()).ok()?.to_le_bytes());
        out.extend_from_slice(&self.guest);
        out.extend_from_slice(&self.code);
        for link in &self.links {
            out.extend_from_slice(&link.code_offset.to_le_bytes());
            out.extend_from_slice(&link.target_rip.to_le_bytes());
            out.extend_from_slice(&link.word_offset.unwrap_or(NO_WORD).to_le_bytes());
            let (kind, offset) = match link.entry {
                LinkEntry::Checked => (ENTRY_CHECKED, 0),
                LinkEntry::Body => (ENTRY_BODY, 0),
                LinkEntry::Loop(offset) => (ENTRY_LOOP, offset),
            };
            out.push(kind);
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&link.flags_unstored.unwrap_or(NO_WORD).to_le_bytes());
        }
        for reloc in &self.relocs {
            out.extend_from_slice(&reloc.offset.to_le_bytes());
            out.push(match reloc.encoding {
                RelocEncoding::Branch26 => ENCODING_BRANCH26,
                RelocEncoding::Rel32 => ENCODING_REL32,
                RelocEncoding::Abs64 => ENCODING_ABS64,
            });
            let (kind, value) = match reloc.target {
                StoredTarget::Symbol(index) => (TARGET_SYMBOL, index),
                StoredTarget::Insn(index) => (TARGET_INSN, index),
            };
            out.push(kind);
            out.extend_from_slice(&value.to_le_bytes());
        }
        Some(())
    }

    /// Reads one record, checking that every offset in it stays inside its code; `None` for
    /// anything malformed.
    fn decode(bytes: &[u8]) -> Option<(u64, Record)> {
        let mut reader = Reader { bytes, at: 0 };
        let hash = reader.u64()?;
        let flags = reader.u8()?;
        let placement = reader.u8()?;
        let page_offset = reader.u16()?;
        let guest_len = reader.u16()? as usize;
        let insn_count = reader.u16()?;
        let code_len = reader.u32()? as usize;
        let body_offset = reader.u32()?;
        let inlined = reader.u32()?;
        let flag_records_skipped = reader.u32()?;
        let link_count = reader.u16()? as usize;
        let reloc_count = reader.u16()? as usize;
        let guest = reader.take(guest_len)?.to_vec();
        let code = reader.take(code_len)?.to_vec();
        if body_offset as usize >= code_len
            || page_offset as u64 >= super::blocks::PAGE_SIZE
            || guest.is_empty()
            || placement as u64 >= PLACEMENT_ALIGN
            || insn_count == 0
        {
            return None;
        }
        let mut links = Vec::with_capacity(link_count);
        for _ in 0..link_count {
            let code_offset = reader.u32()?;
            let target_rip = reader.u64()?;
            let word = reader.u32()?;
            let entry = match (reader.u8()?, reader.u32()?) {
                (ENTRY_CHECKED, 0) => LinkEntry::Checked,
                (ENTRY_BODY, 0) => LinkEntry::Body,
                (ENTRY_LOOP, offset) if (offset as usize) < code_len => LinkEntry::Loop(offset),
                _ => return None,
            };
            let unstored = reader.u32()?;
            let flags_unstored = (unstored != NO_WORD).then_some(unstored);
            let fits = |slot: u32| slot as usize + super::arch::LINK_WORD_OFFSET + 4 <= code_len;
            if !fits(code_offset) || !flags_unstored.is_none_or(fits) {
                return None;
            }
            let word_offset = (word != NO_WORD).then_some(word);
            if let Some(word) = word_offset
                && word as usize + 8 > code_len
            {
                return None;
            }
            links.push(StoredLink {
                code_offset,
                target_rip,
                word_offset,
                entry,
                flags_unstored,
            });
        }
        let mut relocs = Vec::with_capacity(reloc_count);
        for _ in 0..reloc_count {
            let offset = reader.u32()?;
            let encoding = match reader.u8()? {
                ENCODING_BRANCH26 => RelocEncoding::Branch26,
                ENCODING_REL32 => RelocEncoding::Rel32,
                ENCODING_ABS64 => RelocEncoding::Abs64,
                _ => return None,
            };
            let target = match (reader.u8()?, reader.u32()?) {
                (TARGET_SYMBOL, index) => StoredTarget::Symbol(index),
                (TARGET_INSN, index) if index < insn_count as u32 => StoredTarget::Insn(index),
                _ => return None,
            };
            if offset as usize + reloc_width(encoding) > code_len {
                return None;
            }
            relocs.push(StoredReloc {
                offset,
                encoding,
                target,
            });
        }
        if reader.at != bytes.len() {
            return None;
        }
        let record = Record {
            flags,
            page_offset,
            guest,
            insn_count,
            placement,
            code,
            body_offset,
            inlined,
            flag_records_skipped,
            links,
            relocs,
        };
        let key = BlockKey {
            flags,
            page_offset,
            guest: &record.guest,
        };
        (key.hash() == hash).then_some((hash, record))
    }

    /// The block's code for `code_addr`, against `symbols` (the destination segment's) and the
    /// decoded instructions at `insns`, with its cross-page words for where their targets map now
    /// (`resolve`): a `CompiledBlock` as if `arch::compile_block` had made it there. `None` when
    /// a relocation does not fit (a symbol this build does not have, a branch out of reach).
    pub(crate) fn instantiate(
        &self,
        code_addr: u64,
        symbols: &[u64],
        insns: &[Insn],
        resolve: ResolveTarget,
    ) -> Option<CompiledBlock> {
        if insns.len() != self.insn_count as usize {
            return None;
        }
        let mut code = self.code.clone();
        for reloc in &self.relocs {
            let value = match reloc.target {
                StoredTarget::Symbol(index) => *symbols.get(index as usize)?,
                StoredTarget::Insn(index) => insns.get(index as usize)? as *const Insn as u64,
            };
            let offset = reloc.offset as usize;
            let place = code_addr + reloc.offset as u64;
            match reloc.encoding {
                RelocEncoding::Branch26 => {
                    let distance = (value as i64).wrapping_sub(place as i64) / 4;
                    if distance.abs() >= IMM26_REACH {
                        return None;
                    }
                    let word = u32::from_le_bytes(code[offset..offset + 4].try_into().unwrap());
                    let word = (word & !IMM26_MASK) | (distance as u32 & IMM26_MASK);
                    code[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
                }
                RelocEncoding::Rel32 => {
                    let distance = (value as i64).wrapping_sub(place as i64 + 4);
                    let distance = i32::try_from(distance).ok()?;
                    code[offset..offset + 4].copy_from_slice(&distance.to_le_bytes());
                }
                RelocEncoding::Abs64 => {
                    code[offset..offset + 8].copy_from_slice(&value.to_le_bytes())
                }
            }
        }
        let mut links = Vec::with_capacity(self.links.len());
        for link in &self.links {
            let mut phys_page = None;
            if let Some(word) = link.word_offset {
                // 0 never matches a TLB entry, so an exit whose target is not mapped now takes the
                // chain stub until `Jit::link_unresolved` fills the word in.
                let resolved = resolve(link.target_rip);
                let host_page = resolved.map_or(0, |resolved| resolved.host_page);
                phys_page = resolved.map(|resolved| resolved.phys_page);
                code[word as usize..word as usize + 8].copy_from_slice(&host_page.to_le_bytes());
            }
            links.push(LinkSite {
                code_offset: link.code_offset,
                target_rip: link.target_rip,
                word_offset: link.word_offset,
                phys_page,
                entry: link.entry,
                flags_unstored: link.flags_unstored,
            });
        }
        Some(CompiledBlock {
            #[cfg(jit_profile)]
            profile: None,
            code,
            inlined: self.inlined,
            body_offset: self.body_offset,
            links,
            flag_records_skipped: self.flag_records_skipped,
            relocs: Vec::new(),
            // Direct blocks are not kept.
            #[cfg(host_mmu)]
            fault_sites: Vec::new(),
            #[cfg(all(test, target_arch = "aarch64"))]
            instruction_words: 0,
        })
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let slice = self.bytes.get(self.at..self.at.checked_add(len)?)?;
        self.at += len;
        Some(slice)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

struct Entry {
    record: Record,
    hash: u64,
    /// The run that last used or made it.
    last_used: u32,
    /// Made in this run (counted as a reuse, not a hit, when found again).
    fresh: bool,
}

struct Inner {
    store: Box<dyn JitCacheStore>,
    max_bytes: usize,
    /// This run's number: one more than the file's.
    run: u32,
    entries: Vec<Entry>,
    /// Entry by key hash. A second entry with a hash already present is not indexed (a collision
    /// of different bytes; the key comparison would miss anyway).
    index: HashMap<u64, u32>,
    /// Bytes of the entries made in this run, against `max_bytes`.
    fresh_bytes: usize,
    /// Entries changed since the last save.
    dirty: bool,
    /// Cleared for good by `stop_recording`.
    recording: bool,
    stats: JitCacheStats,
}

/// The cache of one machine, shared by its code caches (one per boot) and kept across reboots.
pub(crate) struct PersistentCache {
    inner: Mutex<Inner>,
}

impl PersistentCache {
    /// Reads the store once. Anything it holds that this build cannot use counts as empty.
    pub(crate) fn new(mut store: Box<dyn JitCacheStore>, max_bytes: usize) -> PersistentCache {
        let image = store.load().filter(|image| !image.is_empty());
        let mut stats = JitCacheStats::default();
        let (run, entries) = match image.as_deref().map(parse) {
            Some(Some(parsed)) => parsed,
            Some(None) => {
                stats.ignored_file = true;
                (0, Vec::new())
            }
            None => (0, Vec::new()),
        };
        let mut index = HashMap::new();
        for (position, entry) in entries.iter().enumerate() {
            index.entry(entry.hash).or_insert(position as u32);
        }
        stats.loaded = entries.len() as u64;
        PersistentCache {
            inner: Mutex::new(Inner {
                store,
                max_bytes,
                run: run.wrapping_add(1),
                entries,
                index,
                fresh_bytes: 0,
                dirty: false,
                recording: true,
                stats,
            }),
        }
    }

    fn lock(&self) -> crate::sync::MutexGuard<'_, Inner> {
        #[cfg(not(freestanding))]
        return self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        #[cfg(freestanding)]
        match self.inner.lock() {
            Ok(guard) => guard,
        }
    }

    /// The block for `key`, if an entry matches it exactly, made for the address `place` gives
    /// for the entry's placement (see `Record::instantiate`).
    pub(crate) fn lookup(
        &self,
        key: &BlockKey,
        place: &mut dyn FnMut(u8) -> u64,
        symbols: &[u64],
        insns: &[Insn],
        resolve: ResolveTarget,
    ) -> Option<CompiledBlock> {
        let hash = key.hash();
        let mut inner = self.lock();
        let found = inner.index.get(&hash).map(|&position| position as usize);
        let block = found.and_then(|position| {
            let record = &inner.entries[position].record;
            if record.flags != key.flags
                || record.page_offset != key.page_offset
                || record.guest != key.guest
            {
                return None;
            }
            let code_addr = place(record.placement);
            record.instantiate(code_addr, symbols, insns, resolve)
        });
        let (Some(block), Some(position)) = (block, found) else {
            inner.stats.misses += 1;
            return None;
        };
        let run = inner.run;
        let entry = &mut inner.entries[position];
        let fresh = entry.fresh;
        let touched = entry.last_used != run;
        entry.last_used = run;
        inner.dirty |= touched;
        if fresh {
            inner.stats.reuses += 1;
        } else {
            inner.stats.hits += 1;
        }
        Some(block)
    }

    /// Keeps a block compiled in this run, unless the run has already made `max_bytes` of them.
    pub(crate) fn record(&self, record: Option<Record>) {
        let mut inner = self.lock();
        if !inner.recording {
            return;
        }
        let Some(record) = record else {
            inner.stats.not_recorded += 1;
            return;
        };
        let size = ENTRY_PREFIX_BYTES + record.encoded_len();
        if inner.fresh_bytes + size > inner.max_bytes {
            inner.stats.not_recorded += 1;
            return;
        }
        let hash = BlockKey {
            flags: record.flags,
            page_offset: record.page_offset,
            guest: &record.guest,
        }
        .hash();
        inner.fresh_bytes += size;
        let position = inner.entries.len() as u32;
        let run = inner.run;
        inner.entries.push(Entry {
            record,
            hash,
            last_used: run,
            fresh: true,
        });
        inner.index.entry(hash).or_insert(position);
        inner.stats.recorded += 1;
        inner.dirty = true;
    }

    /// Makes `record` a no-op from now on (`Jit::stop_recording`).
    pub(crate) fn stop_recording(&self) {
        self.lock().recording = false;
    }

    pub(crate) fn stats(&self) -> JitCacheStats {
        self.lock().stats
    }

    /// Writes the cache to its store if anything changed since the last save: the entries used or
    /// made in this run first, then the rest newest run first, up to `max_bytes`. Returns whether
    /// the store took it (true when there was nothing to write).
    pub(crate) fn save(&self) -> bool {
        let mut inner = self.lock();
        if !inner.dirty {
            return true;
        }
        let Some(image) = serialize(&inner) else {
            return false;
        };
        let (count, bytes) = image;
        let saved = inner.store.save(&bytes);
        if saved {
            inner.dirty = false;
            inner.stats.saved_entries = count;
            inner.stats.saved_bytes = bytes.len() as u64;
        }
        saved
    }
}

/// The file image: header, then entries by priority up to the size cap.
fn serialize(inner: &Inner) -> Option<(u64, Vec<u8>)> {
    let mut order: Vec<usize> = (0..inner.entries.len()).collect();
    // Stable: among equals the order they were loaded or made in.
    order.sort_by_key(|&position| core::cmp::Reverse(inner.entries[position].last_used));
    let mut payload = Vec::new();
    let mut count = 0u64;
    let budget = inner.max_bytes.saturating_sub(HEADER_BYTES);
    let mut kept = HashMap::new();
    for position in order {
        let entry = &inner.entries[position];
        let size = ENTRY_PREFIX_BYTES + entry.record.encoded_len();
        if payload.len() + size > budget {
            continue;
        }
        // Two entries under one hash: only the first is reachable through the index.
        if kept.insert(entry.hash, ()).is_some() {
            continue;
        }
        payload.extend_from_slice(&entry.last_used.to_le_bytes());
        payload.extend_from_slice(&(entry.record.encoded_len() as u32).to_le_bytes());
        entry.record.encode(entry.hash, &mut payload)?;
        count += 1;
    }
    let mut image = Vec::with_capacity(HEADER_BYTES + payload.len());
    image.extend_from_slice(&MAGIC);
    image.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    image.extend_from_slice(&inner.run.to_le_bytes());
    image.extend_from_slice(&fingerprint().to_le_bytes());
    image.extend_from_slice(&count.to_le_bytes());
    image.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    image.extend_from_slice(&hash_bytes(0, &payload).to_le_bytes());
    image.extend_from_slice(&payload);
    Some((count, image))
}

/// The run number and entries of a file image, or `None` if it is not one this build wrote.
fn parse(image: &[u8]) -> Option<(u32, Vec<Entry>)> {
    let mut reader = Reader {
        bytes: image,
        at: 0,
    };
    if reader.take(8)? != MAGIC || reader.u32()? != FORMAT_VERSION {
        return None;
    }
    let run = reader.u32()?;
    if reader.u64()? != fingerprint() {
        return None;
    }
    let count = reader.u64()?;
    let payload_len = usize::try_from(reader.u64()?).ok()?;
    let checksum = reader.u64()?;
    let payload = reader.take(payload_len)?;
    if reader.at != image.len() || hash_bytes(0, payload) != checksum {
        return None;
    }
    let mut payload_reader = Reader {
        bytes: payload,
        at: 0,
    };
    let mut entries = Vec::new();
    while payload_reader.at < payload.len() {
        let last_used = payload_reader.u32()?;
        let len = payload_reader.u32()? as usize;
        let (hash, record) = Record::decode(payload_reader.take(len)?)?;
        entries.push(Entry {
            record,
            hash,
            last_used,
            fresh: false,
        });
    }
    (entries.len() as u64 == count).then_some((run, entries))
}

#[cfg(test)]
pub(crate) mod tests;
