//! Persistent bare-metal NVMe / block crash-dump sector (`CrashDumpRecord`,
//! `NvmeCrashSink`) with Castagnoli CRC32C verification and zero-allocation
//! panic/exception persistence.
//!
//! Reserves the final 4 KiB page (`page_count - 1`) of a [`MetalBlockDevice`]
//! so normal WAL storage (`0..page_count - 1`) never collides with crash
//! diagnostics. On NVMe controllers with `>= 2` hardware I/O queues,
//! [`NvmeCrashSink`] claims an exclusive secondary [`NvmeIoQueue`] plus a
//! pre-allocated 4 KiB DMA page at boot so panics and CPU exceptions (`#PF`,
//! `#GP`, `#UD`, `#DF`) persist crash dumps with zero heap allocation and zero
//! lock contention against the primary WAL queue.

use alloc::{format, string::String};
#[cfg(feature = "runtime")]
use core::{cell::UnsafeCell, fmt::Write as _, sync::atomic::AtomicU64};
use core::{
    ptr::{self, NonNull},
    sync::atomic::{AtomicBool, Ordering},
};

use glommio_metal_hal::addr::{PAGE_SIZE_4K, PhysAddr};

use crate::{
    nvme::{NvmeIoQueue, NvmeNamespaceInfo},
    probe::{MetalBlockDevice, MetalBlockError},
};

/// 8-byte magic header identifying a valid persistent crash-dump sector.
pub const CRASH_SECTOR_MAGIC: [u8; 8] = *b"GLOMCRSH";

/// Current binary format version of [`CrashDumpRecord`].
pub const CRASH_SECTOR_VERSION: u32 = 1;

/// Maximum UTF-8 message bytes stored inside a 4 KiB [`CrashDumpRecord`].
pub const CRASH_MAX_MSG_BYTES: usize = 512;

/// Stored crash classification (`1` = Rust panic, `2` = hardware CPU exception).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CrashRecordKind {
    /// Rust panic (`#[panic_handler]`).
    Panic = 1,
    /// Hardware CPU exception (x86_64 IDT vectors `0..=31`).
    CpuException = 2,
}

impl CrashRecordKind {
    /// Returns a short lowercase label (`"panic"` or `"cpu_exception"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Panic => "panic",
            Self::CpuException => "cpu_exception",
        }
    }

    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Panic),
            2 => Some(Self::CpuException),
            _ => None,
        }
    }
}

/// Self-contained 4 KiB crash record persisted across power loss or reboot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrashDumpRecord {
    /// Panic vs CPU exception.
    pub kind: CrashRecordKind,
    /// Hardware exception vector (`0..=31`), or `0xFF` for a Rust panic.
    pub vector: u8,
    /// Hardware Local APIC ID of the faulting core.
    pub apic_id: u32,
    /// Hardware exception error code (`0` when not applicable).
    pub error_code: u64,
    /// Faulting instruction pointer (`RIP`, or `0` for panics).
    pub rip: u64,
    /// Stack pointer at the time of the fault (`RSP`, or `0` for panics).
    pub rsp: u64,
    /// CPU flags (`RFLAGS`, or `0` for panics).
    pub rflags: u64,
    /// Page-fault linear address (`CR2`, or `0` when not applicable).
    pub cr2: u64,
    /// Active page-table root (`CR3`, or `0` when not applicable).
    pub cr3: u64,
    /// Unikernel uptime in milliseconds at crash time.
    pub uptime_ms: u64,
    /// Saved general-purpose registers (`[rax, rbx, rcx, rdx, rsi, rdi, rbp, r8..r15]`).
    pub regs: [u64; 15],
    /// Byte length of the valid UTF-8 prefix in `msg_buf` (`<= 512`).
    pub msg_len: usize,
    /// Inline fixed-size UTF-8 message buffer (zero heap allocation).
    pub msg_buf: [u8; CRASH_MAX_MSG_BYTES],
}

impl CrashDumpRecord {
    /// Creates a [`CrashDumpRecord`] from raw fields and a UTF-8 message slice
    /// (safely truncated at a UTF-8 char boundary if longer than 512 bytes).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind: CrashRecordKind,
        vector: u8,
        apic_id: u32,
        error_code: u64,
        rip: u64,
        rsp: u64,
        rflags: u64,
        cr2: u64,
        cr3: u64,
        uptime_ms: u64,
        regs: [u64; 15],
        message: &str,
    ) -> Self {
        let mut msg_buf = [0u8; CRASH_MAX_MSG_BYTES];
        let mut take = message.len().min(CRASH_MAX_MSG_BYTES);
        while take > 0 && !message.is_char_boundary(take) {
            take -= 1;
        }
        msg_buf[..take].copy_from_slice(&message.as_bytes()[..take]);
        Self {
            kind,
            vector,
            apic_id,
            error_code,
            rip,
            rsp,
            rflags,
            cr2,
            cr3,
            uptime_ms,
            regs,
            msg_len: take,
            msg_buf,
        }
    }

    /// Converts a [`glommio_metal_runtime::CrashEvent`] into a serializable
    /// [`CrashDumpRecord`] with zero heap allocation.
    #[cfg(feature = "runtime")]
    pub fn from_runtime_event(ev: &glommio_metal_runtime::CrashEvent<'_>, uptime_ms: u64) -> Self {
        let kind = match ev.kind {
            glommio_metal_runtime::CrashKind::Panic => CrashRecordKind::Panic,
            glommio_metal_runtime::CrashKind::CpuException => CrashRecordKind::CpuException,
        };
        Self::new(
            kind,
            ev.vector,
            ev.apic_id,
            ev.error_code,
            ev.rip,
            ev.rsp,
            ev.rflags,
            ev.cr2,
            ev.cr3,
            uptime_ms,
            ev.regs,
            ev.message,
        )
    }

    /// Returns the stored UTF-8 crash message or exception summary.
    #[inline]
    pub fn message(&self) -> &str {
        core::str::from_utf8(&self.msg_buf[..self.msg_len.min(CRASH_MAX_MSG_BYTES)]).unwrap_or("")
    }

    /// Encodes this record into a CRC32C-protected 4 KiB block page with zero
    /// heap allocation.
    pub fn encode_page(&self, out: &mut [u8; 4096]) {
        out.fill(0);
        out[0..8].copy_from_slice(&CRASH_SECTOR_MAGIC);
        out[8..12].copy_from_slice(&CRASH_SECTOR_VERSION.to_le_bytes());
        // [12..16] holds CRC32C computed below over [16..4096].
        out[16] = self.kind as u8;
        out[17] = self.vector;
        out[20..24].copy_from_slice(&self.apic_id.to_le_bytes());
        out[24..32].copy_from_slice(&self.error_code.to_le_bytes());
        out[32..40].copy_from_slice(&self.rip.to_le_bytes());
        out[40..48].copy_from_slice(&self.rsp.to_le_bytes());
        out[48..56].copy_from_slice(&self.rflags.to_le_bytes());
        out[56..64].copy_from_slice(&self.cr2.to_le_bytes());
        out[64..72].copy_from_slice(&self.cr3.to_le_bytes());
        out[72..80].copy_from_slice(&self.uptime_ms.to_le_bytes());
        for (i, &reg) in self.regs.iter().enumerate() {
            let off = 80 + i * 8;
            out[off..off + 8].copy_from_slice(&reg.to_le_bytes());
        }
        let msg_len = self.msg_len.min(CRASH_MAX_MSG_BYTES);
        out[200..204].copy_from_slice(&(msg_len as u32).to_le_bytes());
        out[204..204 + msg_len].copy_from_slice(&self.msg_buf[..msg_len]);

        let crc = crc32c(&out[16..4096]);
        out[12..16].copy_from_slice(&crc.to_le_bytes());
    }

    /// Validates magic, version, Castagnoli CRC32C, and UTF-8 framing, decoding
    /// a [`CrashDumpRecord`] from a 4 KiB block page.
    pub fn decode_page(page: &[u8; 4096]) -> Option<Self> {
        if page[0..8] != CRASH_SECTOR_MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(page[8..12].try_into().ok()?);
        if version != CRASH_SECTOR_VERSION {
            return None;
        }
        let stored_crc = u32::from_le_bytes(page[12..16].try_into().ok()?);
        if crc32c(&page[16..4096]) != stored_crc {
            return None;
        }
        let kind = CrashRecordKind::from_u8(page[16])?;
        let vector = page[17];
        let apic_id = u32::from_le_bytes(page[20..24].try_into().ok()?);
        let error_code = u64::from_le_bytes(page[24..32].try_into().ok()?);
        let rip = u64::from_le_bytes(page[32..40].try_into().ok()?);
        let rsp = u64::from_le_bytes(page[40..48].try_into().ok()?);
        let rflags = u64::from_le_bytes(page[48..56].try_into().ok()?);
        let cr2 = u64::from_le_bytes(page[56..64].try_into().ok()?);
        let cr3 = u64::from_le_bytes(page[64..72].try_into().ok()?);
        let uptime_ms = u64::from_le_bytes(page[72..80].try_into().ok()?);
        let mut regs = [0u64; 15];
        for (i, slot) in regs.iter_mut().enumerate() {
            let off = 80 + i * 8;
            *slot = u64::from_le_bytes(page[off..off + 8].try_into().ok()?);
        }
        let msg_len = u32::from_le_bytes(page[200..204].try_into().ok()?) as usize;
        if msg_len > CRASH_MAX_MSG_BYTES {
            return None;
        }
        core::str::from_utf8(&page[204..204 + msg_len]).ok()?;
        let mut msg_buf = [0u8; CRASH_MAX_MSG_BYTES];
        msg_buf[..msg_len].copy_from_slice(&page[204..204 + msg_len]);
        Some(Self {
            kind,
            vector,
            apic_id,
            error_code,
            rip,
            rsp,
            rflags,
            cr2,
            cr3,
            uptime_ms,
            regs,
            msg_len,
            msg_buf,
        })
    }
}

/// Computes pure-Rust Castagnoli CRC32C (`0x82F6_3B78`) with zero dependencies.
pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78u32 & mask);
        }
    }
    !crc
}

/// Returns the reserved crash-dump 4 KiB page index (`page_count - 1`) for
/// `dev`, leaving pages `0..page_count - 1` exclusively for WAL data.
///
/// Returns `None` if the block volume has fewer than 2 pages.
#[inline]
pub const fn crash_sector_page_index(dev: &MetalBlockDevice) -> Option<u64> {
    let pages = dev.page_count();
    if pages >= 2 { Some(pages - 1) } else { None }
}

/// Reads and validates any persisted [`CrashDumpRecord`] from the reserved
/// crash-dump sector of `dev`.
pub fn read_crash_sector(dev: &mut MetalBlockDevice) -> Option<CrashDumpRecord> {
    let page_idx = crash_sector_page_index(dev)?;
    let mut buf = [0u8; 4096];
    dev.read_page(page_idx, &mut buf).ok()?;
    CrashDumpRecord::decode_page(&buf)
}

/// Writes `record` durably to the reserved crash-dump sector of `dev`.
pub fn write_crash_sector(
    dev: &mut MetalBlockDevice,
    record: &CrashDumpRecord,
) -> Result<(), MetalBlockError> {
    let page_idx = crash_sector_page_index(dev).ok_or(MetalBlockError::OutOfBounds)?;
    let mut buf = [0u8; 4096];
    record.encode_page(&mut buf);
    dev.write_page_and_flush(page_idx, &buf)
}

/// Zeroes the reserved crash-dump sector of `dev` (for example after an
/// operator acknowledges a previous crash).
pub fn clear_crash_sector(dev: &mut MetalBlockDevice) -> Result<(), MetalBlockError> {
    let page_idx = crash_sector_page_index(dev).ok_or(MetalBlockError::OutOfBounds)?;
    let zeros = [0u8; 4096];
    dev.write_page_and_flush(page_idx, &zeros)
}

/// Dedicated, zero-allocation, lock-free NVMe crash-dump writer built from a
/// secondary [`NvmeIoQueue`] and one pre-allocated 4 KiB DMA page.
///
/// Because it owns its own hardware SQ/CQ pair and DMA buffer completely
/// disjoint from [`MetalBlockDevice`], calling [`Self::write_crash_record`]
/// inside a `#[panic_handler]` or x86_64 CPU exception handler cannot deadlock
/// against an interrupted WAL write or heap allocation.
#[derive(Debug)]
pub struct NvmeCrashSink {
    queue: NvmeIoQueue,
    namespace: NvmeNamespaceInfo,
    dma_virt: NonNull<u8>,
    dma_phys: PhysAddr,
    crash_page_index: u64,
    written: AtomicBool,
}

// SAFETY: Exclusively owns its dedicated NVMe hardware queue pair and 4 KiB DMA page.
unsafe impl Send for NvmeCrashSink {}

impl NvmeCrashSink {
    /// Creates an [`NvmeCrashSink`] targeting the final 4 KiB page (`page_count - 1`)
    /// of `namespace`.
    ///
    /// # Safety
    ///
    /// `dma_virt` / `dma_phys` must point to an exclusively owned, 4 KiB-aligned
    /// contiguous DMA page mapped readable/writable for the lifetime of this sink.
    pub unsafe fn new(
        queue: NvmeIoQueue,
        namespace: NvmeNamespaceInfo,
        dma_virt: NonNull<u8>,
        dma_phys: PhysAddr,
    ) -> Option<Self> {
        if namespace.lba_size == 0 || !(PAGE_SIZE_4K as usize).is_multiple_of(namespace.lba_size) {
            return None;
        }
        let total_pages = namespace.capacity_bytes() / PAGE_SIZE_4K;
        if total_pages < 2 {
            return None;
        }
        Some(Self {
            queue,
            namespace,
            dma_virt,
            dma_phys,
            crash_page_index: total_pages - 1,
            written: AtomicBool::new(false),
        })
    }

    /// Reserved 4 KiB page index written on crash (`page_count - 1`).
    #[inline]
    pub const fn crash_page_index(&self) -> u64 {
        self.crash_page_index
    }

    /// Encodes `record` directly into the pre-allocated DMA page with zero heap
    /// allocation and issues pipelined NVMe `WRITE + FLUSH` on the dedicated
    /// crash queue.
    ///
    /// Guarded by an atomic flag so at most one crash write executes per boot.
    pub fn write_crash_record(&mut self, record: &CrashDumpRecord) -> bool {
        if self.written.swap(true, Ordering::AcqRel) {
            return false;
        }
        let lbas_per_page = (PAGE_SIZE_4K as usize / self.namespace.lba_size) as u64;
        let Some(start_lba) = self.crash_page_index.checked_mul(lbas_per_page) else {
            return false;
        };
        if start_lba
            .checked_add(lbas_per_page)
            .is_none_or(|end| end > self.namespace.lba_count)
        {
            return false;
        }

        let mut page = [0u8; 4096];
        record.encode_page(&mut page);
        // SAFETY: `dma_virt` is our exclusively owned 4 KiB DMA page.
        unsafe {
            ptr::copy_nonoverlapping(page.as_ptr(), self.dma_virt.as_ptr(), 4096);
        }

        if self
            .queue
            .enqueue_write_page_dma(start_lba, self.dma_phys, lbas_per_page as u16)
            .is_err()
        {
            return false;
        }
        if self.queue.enqueue_flush().is_err() {
            return false;
        }
        self.queue.drain_all().is_ok()
    }
}

/// Formats an optional recovered [`CrashDumpRecord`] into a compact JSON
/// payload suitable for HTTP/H3 diagnostics endpoints (`/api/last-crash`).
pub fn format_crash_record_json(rec: Option<&CrashDumpRecord>) -> String {
    match rec {
        None => String::from("{\"recovered\":false}\n"),
        Some(r) => {
            let mut esc = String::with_capacity(r.message().len() + 16);
            for ch in r.message().chars() {
                match ch {
                    '"' => esc.push_str("\\\""),
                    '\\' => esc.push_str("\\\\"),
                    '\n' => esc.push_str("\\n"),
                    '\r' => {}
                    c if (c as u32) < 0x20 => {}
                    c => esc.push(c),
                }
            }
            format!(
                "{{\"recovered\":true,\"kind\":\"{}\",\"vector\":{},\"error_code\":{},\"apic_id\":{},\"rip\":\"{:#018x}\",\"rsp\":\"{:#018x}\",\"cr2\":\"{:#018x}\",\"cr3\":\"{:#018x}\",\"uptime_ms\":{},\"message\":\"{}\"}}\n",
                r.kind.as_str(),
                r.vector,
                r.error_code,
                r.apic_id,
                r.rip,
                r.rsp,
                r.cr2,
                r.cr3,
                r.uptime_ms,
                esc,
            )
        }
    }
}

#[cfg(feature = "runtime")]
struct CrashSinkSlot(UnsafeCell<Option<NvmeCrashSink>>);

// SAFETY: Written once during single-threaded BSP setup before `CRASH_SINK_READY`
// is published, and consumed at most once inside `glommio_metal_runtime::invoke_crash_hook`
// which enforces single-core exclusivity via an atomic `CRASH_IN_PROGRESS` guard.
#[cfg(feature = "runtime")]
unsafe impl Sync for CrashSinkSlot {}

#[cfg(feature = "runtime")]
static GLOBAL_CRASH_SINK: CrashSinkSlot = CrashSinkSlot(UnsafeCell::new(None));
#[cfg(feature = "runtime")]
static CRASH_SINK_READY: AtomicBool = AtomicBool::new(false);
#[cfg(feature = "runtime")]
static CRASH_UPTIME_MS: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "runtime")]
fn global_nvme_crash_hook(ev: &glommio_metal_runtime::CrashEvent<'_>) {
    if !CRASH_SINK_READY.load(Ordering::Acquire) {
        return;
    }
    let uptime_ms = CRASH_UPTIME_MS.load(Ordering::Relaxed);
    let rec = CrashDumpRecord::from_runtime_event(ev, uptime_ms);
    // SAFETY: `invoke_crash_hook` guarantees single-entry execution and
    // `CRASH_SINK_READY` guarantees BSP finished writing `GLOBAL_CRASH_SINK`.
    let maybe_sink = unsafe { &mut *GLOBAL_CRASH_SINK.0.get() };
    if let Some(sink) = maybe_sink.as_mut() {
        let page = sink.crash_page_index();
        let ok = sink.write_crash_record(&rec);
        let mut s = glommio_metal_runtime::boot::MetalSerial::new();
        let _ = writeln!(
            s,
            "[glommio-metal] crash dump persisted to NVMe page {page}: ok={ok}"
        );
    }
}

/// Updates the monotonic uptime timestamp (`ms`) recorded into any subsequent
/// panic or CPU exception crash dump written by [`install_nvme_crash_hook`].
#[cfg(feature = "runtime")]
#[inline]
pub fn update_crash_uptime_ms(uptime_ms: u64) {
    CRASH_UPTIME_MS.store(uptime_ms, Ordering::Relaxed);
}

/// Registers a dedicated [`NvmeCrashSink`] as the global zero-allocation
/// `glommio-metal-runtime` crash hook before launching AP cores.
///
/// Must be called at most once during single-threaded BSP initialization.
#[cfg(feature = "runtime")]
pub fn install_nvme_crash_hook(sink: Option<NvmeCrashSink>) {
    if let Some(sink) = sink {
        // SAFETY: Called once on BSP before `CRASH_SINK_READY` is published.
        unsafe {
            *GLOBAL_CRASH_SINK.0.get() = Some(sink);
        }
        CRASH_SINK_READY.store(true, Ordering::Release);
    }
    glommio_metal_runtime::set_crash_hook(global_nvme_crash_hook);
}
