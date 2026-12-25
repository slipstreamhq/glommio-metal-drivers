//! Pure-Rust `#![no_std]` PCIe NVMe 1.4+ storage driver with per-core lock-free
//! I/O submission/completion queue pairs.
//!
//! Designed for both physical NVMe drives (AWS EC2 Nitro EBS / local instance
//! store, GCP Titanium/Local SSD, bare-metal servers) and QEMU's `-device nvme`
//! controller.

use alloc::vec::Vec;
use core::{
    ptr::{self, NonNull},
    sync::atomic::{Ordering, fence},
};

use glommio_metal_hal::{
    addr::{DirectMapOffset, PAGE_SIZE_4K, PhysAddr},
    slab::PageProvider,
};

use crate::pci::{
    MsixRoute, PciBar, PciConfigAccess, PciDeviceInfo, configure_msix,
    enable_memory_and_bus_master, find_msix_cap,
};

/// PCI base class for Mass Storage Controllers.
pub const PCI_CLASS_MASS_STORAGE: u8 = 0x01;
/// PCI subclass for Non-Volatile Memory Controllers.
pub const PCI_SUBCLASS_NVM: u8 = 0x08;
/// PCI programming interface for NVM Express (NVMe).
pub const PCI_PROGIF_NVME: u8 = 0x02;

// NVMe controller register offsets (BAR 0).
const REG_CAP: usize = 0x00;
const REG_VS: usize = 0x08;
const REG_CC: usize = 0x14;
const REG_CSTS: usize = 0x1C;
const REG_AQA: usize = 0x24;
const REG_ASQ: usize = 0x28;
const REG_ACQ: usize = 0x30;
const REG_DOORBELL_BASE: usize = 0x1000;

// CC register fields.
const CC_EN: u32 = 1 << 0;
const CC_IOSQES_64B: u32 = 6 << 16;
const CC_IOCQES_16B: u32 = 4 << 20;

// CSTS register fields.
const CSTS_RDY: u32 = 1 << 0;
const CSTS_CFS: u32 = 1 << 1;

// Admin opcodes.
const ADMIN_OP_CREATE_IO_SQ: u8 = 0x01;
const ADMIN_OP_GET_LOG_PAGE: u8 = 0x02;
const ADMIN_OP_CREATE_IO_CQ: u8 = 0x05;
const ADMIN_OP_IDENTIFY: u8 = 0x06;
const ADMIN_OP_SET_FEATURES: u8 = 0x09;

// Admin Set Features IDs & Log Page IDs.
const FEAT_NUMBER_OF_QUEUES: u32 = 0x07;
const LOG_ID_SMART_HEALTH: u32 = 0x02;

// NVM I/O opcodes.
const NVM_OP_FLUSH: u8 = 0x00;
const NVM_OP_WRITE: u8 = 0x01;
const NVM_OP_READ: u8 = 0x02;
const NVM_OP_DATASET_MANAGEMENT: u8 = 0x09;

/// Maximum number of 4 KiB physical pages transferred in a single NVMe PRP1+PRP2
/// multi-page I/O command (`512` pages = `2 MiB`: 1 page in `PRP1` + 511 entries
/// in a single 4 KiB `PRP2` list page, plus `PRP1` + `PRP2` direct for 2 pages).
pub const NVME_MAX_PRP_PAGES: usize = 512;

/// Maximum Dataset Management (`TRIM`/Deallocate) LBA ranges per command (`256` x 16B = 4 KiB).
pub const NVME_MAX_DSM_RANGES: usize = 256;

/// NVMe `Write` / `Read` `CDW12` bit 30: Force Unit Access (commit directly to
/// non-volatile media without a separate trailing `FLUSH` command).
pub const NVM_RW_FUA: u32 = 1 << 30;

/// Admin queue depth (64 SQEs = 4096 bytes = 1 page).
pub const NVME_QUEUE_DEPTH: u16 = 64;

/// Target I/O queue depth (256 SQEs = 16 KiB = 4 contiguous pages, 256 CQEs =
/// 4 KiB = 1 page), clamped at init time to the controller's `CAP.MQES`.
pub const NVME_IO_QUEUE_DEPTH: u16 = 256;

/// Maximum poll iterations before returning [`NvmeError::Timeout`].
const MAX_POLL_ITERS: u32 = 100_000_000;

/// Errors returned by the PCIe NVMe driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvmeError {
    /// PCI function is not an NVMe controller (`class 01:08:02`).
    NotNvmeDevice,
    /// BAR 0 is missing, not a memory BAR, or cannot be mapped via `direct_map`.
    InvalidBar,
    /// Controller does not support 4 KiB host memory pages (`MPSMIN > 0`).
    UnsupportedPageSize,
    /// Controller reported `CSTS.CFS` (fatal hardware error).
    ControllerFatal,
    /// Timed out waiting for controller ready/reset or command completion.
    Timeout,
    /// DMA page allocation from [`PageProvider`] failed.
    OutOfMemory,
    /// NVMe command completed with a non-zero status code (`status_field >> 1`).
    CommandFailed(u16),
    /// No active namespace (`NSID`) was found on the controller.
    NoNamespace,
    /// Invalid request length, alignment, LBA range, or namespace ID.
    InvalidRequest,
    /// Queue has reached maximum in-flight command depth (`depth - 1`) or has
    /// pipelined commands in flight when a synchronous helper was invoked.
    QueueFull,
}

/// 64-byte NVMe Submission Queue Entry (`SQE`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(64))]
pub struct NvmeSqe {
    /// Command dword 0: opcode (`7:0`), flags (`15:8`), command ID (`31:16`).
    pub cdw0: u32,
    /// Namespace identifier (`NSID`, or `0` for controller-scoped admin commands).
    pub nsid: u32,
    /// Command dword 2 (reserved / command specific).
    pub cdw2: u32,
    /// Command dword 3 (reserved / command specific).
    pub cdw3: u32,
    /// Metadata pointer.
    pub mptr: u64,
    /// PRP Entry 1 (physical address of first data page).
    pub prp1: u64,
    /// PRP Entry 2 (physical address of second data page or PRP list).
    pub prp2: u64,
    /// Command-specific dwords 10..=15.
    pub cdw10: u32,
    /// Command-specific dword 11.
    pub cdw11: u32,
    /// Command-specific dword 12.
    pub cdw12: u32,
    /// Command-specific dword 13.
    pub cdw13: u32,
    /// Command-specific dword 14.
    pub cdw14: u32,
    /// Command-specific dword 15.
    pub cdw15: u32,
}

const _: () = assert!(core::mem::size_of::<NvmeSqe>() == 64);

impl NvmeSqe {
    /// Constructs a zeroed SQE with `opcode` and `cid` encoded in `cdw0`.
    #[inline]
    pub const fn new(opcode: u8, cid: u16) -> Self {
        Self {
            cdw0: (opcode as u32) | ((cid as u32) << 16),
            nsid: 0,
            cdw2: 0,
            cdw3: 0,
            mptr: 0,
            prp1: 0,
            prp2: 0,
            cdw10: 0,
            cdw11: 0,
            cdw12: 0,
            cdw13: 0,
            cdw14: 0,
            cdw15: 0,
        }
    }
}

/// 16-byte NVMe Completion Queue Entry (`CQE`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(16))]
pub struct NvmeCqe {
    /// Command-specific result dword 0.
    pub dw0: u32,
    /// Reserved dword 1.
    pub dw1: u32,
    /// Submission Queue head pointer.
    pub sq_head: u16,
    /// Submission Queue identifier.
    pub sq_id: u16,
    /// Command identifier matching `NvmeSqe::cdw0[31:16]`.
    pub cid: u16,
    /// Phase bit (`bit 0`) and status field (`bits 15:1`).
    pub status: u16,
}

const _: () = assert!(core::mem::size_of::<NvmeCqe>() == 16);

impl NvmeCqe {
    /// Returns the phase tag (`bit 0`).
    #[inline]
    pub const fn phase(self) -> bool {
        (self.status & 1) != 0
    }

    /// Returns the 15-bit status field (`status >> 1`, `0` == success).
    #[inline]
    pub const fn status_code(self) -> u16 {
        self.status >> 1
    }
}

/// Decoded NVMe namespace metadata returned by `Identify Namespace`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvmeNamespaceInfo {
    /// 1-based Namespace ID (typically `1`).
    pub nsid: u32,
    /// Total capacity in logical blocks (`NSZE`).
    pub lba_count: u64,
    /// Logical block size in bytes (typically `512` or `4096`).
    pub lba_size: usize,
}

impl NvmeNamespaceInfo {
    /// Total namespace capacity in bytes.
    #[inline]
    pub const fn capacity_bytes(self) -> u64 {
        self.lba_count.saturating_mul(self.lba_size as u64)
    }
}

/// Decoded completion returned by [`NvmeIoQueue::poll_completions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvmeCompletion {
    /// Command identifier returned by the corresponding `enqueue_*` call.
    pub cid: u16,
    /// Command-specific result dword 0.
    pub dw0: u32,
    /// 15-bit NVMe status field (`0` == success).
    pub status_code: u16,
}

impl NvmeCompletion {
    /// Returns `true` if the command completed with NVMe status `0`.
    #[inline]
    pub const fn is_ok(self) -> bool {
        self.status_code == 0
    }

    /// Converts this completion into `Ok(dw0)` or `Err(NvmeError::CommandFailed)`.
    #[inline]
    pub const fn into_result(self) -> Result<u32, NvmeError> {
        if self.status_code == 0 {
            Ok(self.dw0)
        } else {
            Err(NvmeError::CommandFailed(self.status_code))
        }
    }
}

/// Raw NVMe Submission/Completion queue pair bound to MMIO doorbells.
#[derive(Debug)]
struct NvmeQueuePair {
    qid: u16,
    depth: u16,
    sq_virt: NonNull<NvmeSqe>,
    sq_phys: PhysAddr,
    cq_virt: NonNull<NvmeCqe>,
    cq_phys: PhysAddr,
    sq_db: usize,
    cq_db: usize,
    sq_tail: u16,
    cq_head: u16,
    cq_phase: bool,
    next_cid: u16,
    in_flight: u16,
    unflushed_sq: u16,
}

// SAFETY: Each `NvmeQueuePair` exclusively owns its DMA ring pages and MMIO
// doorbell addresses; moving an I/O queue to its dedicated worker core is safe.
unsafe impl Send for NvmeQueuePair {}

impl NvmeQueuePair {
    fn alloc<P: PageProvider>(
        qid: u16,
        depth: u16,
        bar_virt: usize,
        doorbell_stride: usize,
        pages: &mut P,
    ) -> Result<Self, NvmeError> {
        debug_assert!((2..=NVME_IO_QUEUE_DEPTH).contains(&depth));
        let sq_bytes = usize::from(depth) * core::mem::size_of::<NvmeSqe>();
        let cq_bytes = usize::from(depth) * core::mem::size_of::<NvmeCqe>();
        let sq_pages = sq_bytes.div_ceil(PAGE_SIZE_4K as usize);
        let cq_pages = cq_bytes.div_ceil(PAGE_SIZE_4K as usize);
        let (sq_raw, sq_phys) = pages.alloc_pages(sq_pages).ok_or(NvmeError::OutOfMemory)?;
        let (cq_raw, cq_phys) = pages.alloc_pages(cq_pages).ok_or(NvmeError::OutOfMemory)?;
        // SAFETY: Freshly allocated exclusive contiguous 4 KiB DMA pages.
        unsafe {
            ptr::write_bytes(sq_raw.as_ptr(), 0, sq_pages * PAGE_SIZE_4K as usize);
            ptr::write_bytes(cq_raw.as_ptr(), 0, cq_pages * PAGE_SIZE_4K as usize);
        }

        let q = usize::from(qid);
        let sq_db = bar_virt + REG_DOORBELL_BASE + (2 * q) * doorbell_stride;
        let cq_db = bar_virt + REG_DOORBELL_BASE + (2 * q + 1) * doorbell_stride;

        Ok(Self {
            qid,
            depth,
            sq_virt: sq_raw.cast::<NvmeSqe>(),
            sq_phys,
            cq_virt: cq_raw.cast::<NvmeCqe>(),
            cq_phys,
            sq_db,
            cq_db,
            sq_tail: 0,
            cq_head: 0,
            cq_phase: true,
            next_cid: 1,
            in_flight: 0,
            unflushed_sq: 0,
        })
    }

    #[cfg(test)]
    unsafe fn from_raw_for_test(
        qid: u16,
        depth: u16,
        sq_virt: NonNull<NvmeSqe>,
        cq_virt: NonNull<NvmeCqe>,
        sq_db: usize,
        cq_db: usize,
    ) -> Self {
        Self {
            qid,
            depth,
            sq_virt,
            sq_phys: PhysAddr::new(0x10_0000),
            cq_virt,
            cq_phys: PhysAddr::new(0x10_1000),
            sq_db,
            cq_db,
            sq_tail: 0,
            cq_head: 0,
            cq_phase: true,
            next_cid: 1,
            in_flight: 0,
            unflushed_sq: 0,
        }
    }

    fn alloc_cid(&mut self) -> u16 {
        let cid = self.next_cid;
        self.next_cid = self.next_cid.wrapping_add(1);
        if self.next_cid == 0 {
            self.next_cid = 1;
        }
        cid
    }

    #[inline]
    const fn max_in_flight(&self) -> u16 {
        self.depth - 1
    }

    /// Writes one SQE into the submission ring without ringing the MMIO
    /// doorbell yet, allowing callers to batch up to `depth - 1` commands into
    /// a single [`Self::ring_sq_doorbell`] write.
    fn enqueue_sqe(&mut self, mut sqe: NvmeSqe) -> Result<u16, NvmeError> {
        if self.in_flight >= self.max_in_flight() {
            return Err(NvmeError::QueueFull);
        }
        let cid = self.alloc_cid();
        sqe.cdw0 = (sqe.cdw0 & 0x0000_FFFF) | ((cid as u32) << 16);

        let slot = usize::from(self.sq_tail);
        // SAFETY: `slot < depth <= 64` fits within our 4 KiB SQ page.
        unsafe {
            ptr::write_volatile(self.sq_virt.as_ptr().add(slot), sqe);
        }
        self.sq_tail = (self.sq_tail + 1) % self.depth;
        self.in_flight += 1;
        self.unflushed_sq += 1;
        Ok(cid)
    }

    /// Publishes all queued SQEs to the controller with a single `Release`
    /// fence and SQ tail doorbell write.
    #[inline]
    fn ring_sq_doorbell(&mut self) {
        if self.unflushed_sq == 0 {
            return;
        }
        fence(Ordering::Release);
        self.unflushed_sq = 0;
        if self.sq_db != 0 {
            // SAFETY: `sq_db` points to the controller's 32-bit SQ tail doorbell in BAR 0.
            unsafe {
                ptr::write_volatile(
                    ptr::with_exposed_provenance_mut::<u32>(self.sq_db),
                    u32::from(self.sq_tail),
                );
            }
        }
    }

    /// Returns `true` if the next CQ slot has a ready completion matching `cq_phase`.
    #[inline]
    fn has_completion(&self) -> bool {
        let cq_slot = usize::from(self.cq_head);
        // SAFETY: `cq_slot < depth <= 64` fits within our 4 KiB CQ page.
        let cqe_ptr = unsafe { self.cq_virt.as_ptr().add(cq_slot) };
        // SAFETY: Volatile read of CQE status word to detect phase flip.
        let status = unsafe { ptr::read_volatile(ptr::addr_of!((*cqe_ptr).status)) };
        ((status & 1) != 0) == self.cq_phase
    }

    /// Non-blocking batch completion reap: drains up to `out.len()` ready CQEs
    /// and updates the CQ head MMIO doorbell once for the entire batch.
    fn poll_completions(&mut self, out: &mut [NvmeCompletion]) -> usize {
        let mut reaped = 0usize;
        while reaped < out.len() {
            let cq_slot = usize::from(self.cq_head);
            // SAFETY: `cq_slot < depth <= 64` fits within our 4 KiB CQ page.
            let cqe_ptr = unsafe { self.cq_virt.as_ptr().add(cq_slot) };
            // SAFETY: Volatile read of status word to check phase bit.
            let status = unsafe { ptr::read_volatile(ptr::addr_of!((*cqe_ptr).status)) };
            if ((status & 1) != 0) != self.cq_phase {
                break;
            }
            fence(Ordering::Acquire);
            // SAFETY: Device has finished writing the CQE.
            let cqe = unsafe { ptr::read_volatile(cqe_ptr) };

            self.cq_head += 1;
            if self.cq_head == self.depth {
                self.cq_head = 0;
                self.cq_phase = !self.cq_phase;
            }
            self.in_flight = self.in_flight.saturating_sub(1);
            out[reaped] = NvmeCompletion {
                cid: cqe.cid,
                dw0: cqe.dw0,
                status_code: cqe.status_code(),
            };
            reaped += 1;
        }
        if reaped > 0 && self.cq_db != 0 {
            // SAFETY: `cq_db` points to the controller's 32-bit CQ head doorbell in BAR 0.
            unsafe {
                ptr::write_volatile(
                    ptr::with_exposed_provenance_mut::<u32>(self.cq_db),
                    u32::from(self.cq_head),
                );
            }
        }
        reaped
    }

    /// Submits a single SQE and synchronously polls the CQ until its completion arrives.
    ///
    /// Rejects calls while pipelined async commands are still in flight so
    /// asynchronous completions are never silently consumed.
    fn submit_and_wait(&mut self, sqe: NvmeSqe) -> Result<NvmeCqe, NvmeError> {
        if self.in_flight != 0 {
            return Err(NvmeError::QueueFull);
        }
        let cid = self.enqueue_sqe(sqe)?;
        self.ring_sq_doorbell();

        let mut comp = [NvmeCompletion {
            cid: 0,
            dw0: 0,
            status_code: 0,
        }; 1];
        for _ in 0..MAX_POLL_ITERS {
            if self.poll_completions(&mut comp) == 1 {
                let c = comp[0];
                debug_assert_eq!(c.cid, cid);
                if c.status_code != 0 {
                    return Err(NvmeError::CommandFailed(c.status_code));
                }
                return Ok(NvmeCqe {
                    dw0: c.dw0,
                    dw1: 0,
                    sq_head: 0,
                    sq_id: self.qid,
                    cid: c.cid,
                    status: 0,
                });
            }
            core::hint::spin_loop();
        }
        Err(NvmeError::Timeout)
    }
}

/// 16-byte NVMe Dataset Management (`TRIM` / Deallocate) range descriptor.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NvmeDsmRange {
    /// Context attributes (`0` for standard deallocate).
    pub context_attr: u32,
    /// Number of logical blocks in this range.
    pub nlb: u32,
    /// Starting Logical Block Address (`SLBA`).
    pub slba: u64,
}

const _: () = assert!(core::mem::size_of::<NvmeDsmRange>() == 16);

/// Decoded NVMe SMART / Health Information Log Page (`LID = 0x02`, 512 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvmeSmartHealth {
    /// Critical warning bitmask (bit 0 = spare below threshold, bit 1 = temperature,
    /// bit 2 = reliability degraded, bit 3 = read-only media, bit 4 = volatile backup failed).
    pub critical_warning: u8,
    /// Composite temperature in Kelvin (`temp_celsius = temperature_kelvin - 273`).
    pub temperature_kelvin: u16,
    /// Remaining spare capacity percentage (`0..=100`).
    pub available_spare: u8,
    /// Threshold below which critical warning bit 0 triggers (`0..=100`).
    pub available_spare_threshold: u8,
    /// Vendor estimate of NVM life used (`0..=255` percent).
    pub percentage_used: u8,
    /// Data units read (in 512 KiB units = 1000 x 512B).
    pub data_units_read: u128,
    /// Data units written (in 512 KiB units).
    pub data_units_written: u128,
    /// Media and data integrity errors.
    pub media_errors: u128,
    /// Number of error information log entries recorded.
    pub num_err_log_entries: u128,
}

impl NvmeSmartHealth {
    /// Parses a 512-byte NVMe SMART / Health Information log page (`LID = 0x02`).
    #[must_use]
    pub fn from_log_page(buf: &[u8]) -> Option<Self> {
        if buf.len() < 192 {
            return None;
        }
        let read_u128 = |off: usize| -> u128 {
            let mut b = [0u8; 16];
            b.copy_from_slice(&buf[off..off + 16]);
            u128::from_le_bytes(b)
        };
        Some(Self {
            critical_warning: buf[0],
            temperature_kelvin: u16::from_le_bytes([buf[1], buf[2]]),
            available_spare: buf[3],
            available_spare_threshold: buf[4],
            percentage_used: buf[5],
            data_units_read: read_u128(32),
            data_units_written: read_u128(48),
            media_errors: read_u128(160),
            num_err_log_entries: read_u128(176),
        })
    }

    /// Returns composite temperature in degrees Celsius.
    #[inline]
    #[must_use]
    pub const fn temperature_celsius(self) -> i32 {
        (self.temperature_kelvin as i32) - 273
    }
}

/// Builds NVMe `PRP1`, `PRP2`, and optional PRP-list entries for `pages` (`1..=512`
/// 4 KiB-aligned physical addresses).
///
/// - 1 page: `(pages[0], 0, 0)`
/// - 2 pages (8 KiB): `(pages[0], pages[1], 0)`
/// - 3..=512 pages (`12 KiB..=2 MiB`): writes `pages[1..]` into `prp_list_out`
///   and returns `(pages[0], prp_list_phys, pages.len() - 1)`.
pub fn build_prp_entries(
    pages: &[PhysAddr],
    prp_list_phys: PhysAddr,
    prp_list_out: &mut [u64],
) -> Result<(u64, u64, usize), NvmeError> {
    if pages.is_empty() || pages.len() > NVME_MAX_PRP_PAGES {
        return Err(NvmeError::InvalidRequest);
    }
    for &p in pages {
        if (p.as_u64() & (PAGE_SIZE_4K - 1)) != 0 {
            return Err(NvmeError::InvalidRequest);
        }
    }
    match pages.len() {
        1 => Ok((pages[0].as_u64(), 0, 0)),
        2 => Ok((pages[0].as_u64(), pages[1].as_u64(), 0)),
        n => {
            let list_count = n - 1;
            if prp_list_out.len() < list_count
                || (prp_list_phys.as_u64() & (PAGE_SIZE_4K - 1)) != 0
            {
                return Err(NvmeError::InvalidRequest);
            }
            for (dst, &src) in prp_list_out.iter_mut().zip(pages[1..].iter()) {
                *dst = src.as_u64();
            }
            Ok((pages[0].as_u64(), prp_list_phys.as_u64(), list_count))
        }
    }
}

/// Lock-free per-core NVMe I/O queue pair supporting both synchronous helpers
/// and deep pipelined async batches up to queue depth `depth - 1` (up to 255
/// in-flight I/Os per core, clamped by controller `CAP.MQES`), plus multi-page
/// PRP2 transfers (`>4 KiB` up to `2 MiB`) and Dataset Management (`TRIM`).
#[derive(Debug)]
pub struct NvmeIoQueue {
    qp: NvmeQueuePair,
    ns: NvmeNamespaceInfo,
    bounce_virt: NonNull<u8>,
    bounce_phys: PhysAddr,
    prp_list_virt: NonNull<u64>,
    prp_list_phys: PhysAddr,
    msix_enabled: bool,
    volatile_write_cache: bool,
}

// SAFETY: `NvmeIoQueue` exclusively owns its SQ, CQ, and bounce DMA page.
unsafe impl Send for NvmeIoQueue {}

impl NvmeIoQueue {
    /// Returns this queue's 1-based NVMe Queue ID (`QID`).
    #[inline]
    pub const fn qid(&self) -> u16 {
        self.qp.qid
    }

    /// Returns the default active namespace metadata bound to this queue.
    #[inline]
    pub const fn namespace(&self) -> NvmeNamespaceInfo {
        self.ns
    }

    /// Maximum number of simultaneously in-flight commands supported (`depth - 1`, typically `63`).
    #[inline]
    pub const fn max_queue_depth(&self) -> u16 {
        self.qp.max_in_flight()
    }

    /// Number of commands currently submitted and awaiting completion.
    #[inline]
    pub const fn in_flight(&self) -> u16 {
        self.qp.in_flight
    }

    /// Number of free submission slots currently available without waiting.
    #[inline]
    pub const fn available_slots(&self) -> u16 {
        self.qp.max_in_flight().saturating_sub(self.qp.in_flight)
    }

    /// Returns `true` if PCIe MSI-X completion interrupts are enabled on this I/O CQ.
    #[inline]
    pub const fn msix_enabled(&self) -> bool {
        self.msix_enabled
    }

    /// Returns `true` if `Identify Controller` reported a volatile write cache
    /// (`VWC` byte 525 bit 0 == 1), requiring `FLUSH` or `FUA` for durability.
    #[inline]
    pub const fn has_volatile_write_cache(&self) -> bool {
        self.volatile_write_cache
    }

    /// Returns `true` if at least one completion is ready to reap via [`Self::poll_completions`].
    #[inline]
    pub fn has_completion(&self) -> bool {
        self.qp.has_completion()
    }

    fn build_rw_sqe(
        &self,
        opcode: u8,
        start_lba: u64,
        phys_addr: PhysAddr,
        lba_count: u16,
    ) -> Result<NvmeSqe, NvmeError> {
        let bytes = usize::from(lba_count).saturating_mul(self.ns.lba_size);
        if lba_count == 0
            || bytes > PAGE_SIZE_4K as usize
            || (phys_addr.as_u64() & (PAGE_SIZE_4K - 1)) != 0
            || start_lba.saturating_add(u64::from(lba_count)) > self.ns.lba_count
        {
            return Err(NvmeError::InvalidRequest);
        }
        let mut sqe = NvmeSqe::new(opcode, 0);
        sqe.nsid = self.ns.nsid;
        sqe.prp1 = phys_addr.as_u64();
        sqe.cdw10 = start_lba as u32;
        sqe.cdw11 = (start_lba >> 32) as u32;
        sqe.cdw12 = u32::from(lba_count - 1);
        Ok(sqe)
    }

    /// Enqueues a zero-copy 4 KiB DMA read without ringing the SQ doorbell yet.
    ///
    /// Call [`Self::submit_queued`] after enqueueing a batch of 1..=63 commands,
    /// then reap completions via [`Self::poll_completions`] or [`Self::drain_all`].
    pub fn enqueue_read_page_dma(
        &mut self,
        start_lba: u64,
        phys_addr: PhysAddr,
        lba_count: u16,
    ) -> Result<u16, NvmeError> {
        let sqe = self.build_rw_sqe(NVM_OP_READ, start_lba, phys_addr, lba_count)?;
        self.qp.enqueue_sqe(sqe)
    }

    /// Enqueues a zero-copy 4 KiB DMA write without ringing the SQ doorbell yet.
    pub fn enqueue_write_page_dma(
        &mut self,
        start_lba: u64,
        phys_addr: PhysAddr,
        lba_count: u16,
    ) -> Result<u16, NvmeError> {
        let sqe = self.build_rw_sqe(NVM_OP_WRITE, start_lba, phys_addr, lba_count)?;
        self.qp.enqueue_sqe(sqe)
    }

    /// Enqueues a zero-copy 4 KiB DMA write with NVMe Force Unit Access
    /// (`CDW12 |= NVM_RW_FUA`) without ringing the SQ doorbell yet.
    ///
    /// Commits directly to non-volatile media without a separate trailing
    /// `NVM_OP_FLUSH` command, enabling rolling continuous durable pipelines.
    pub fn enqueue_write_page_dma_fua(
        &mut self,
        start_lba: u64,
        phys_addr: PhysAddr,
        lba_count: u16,
    ) -> Result<u16, NvmeError> {
        let mut sqe = self.build_rw_sqe(NVM_OP_WRITE, start_lba, phys_addr, lba_count)?;
        sqe.cdw12 |= NVM_RW_FUA;
        self.qp.enqueue_sqe(sqe)
    }

    /// Enqueues an NVMe Flush command without ringing the SQ doorbell yet.
    pub fn enqueue_flush(&mut self) -> Result<u16, NvmeError> {
        let mut sqe = NvmeSqe::new(NVM_OP_FLUSH, 0);
        sqe.nsid = self.ns.nsid;
        self.qp.enqueue_sqe(sqe)
    }

    /// Rings the NVMe SQ tail doorbell once for all previously enqueued commands.
    #[inline]
    pub fn submit_queued(&mut self) {
        self.qp.ring_sq_doorbell();
    }

    /// Enqueues a batch of zero-copy 4 KiB DMA reads (`(start_lba, phys_addr, lba_count)`)
    /// and rings the SQ doorbell once, returning the number of commands submitted.
    pub fn submit_read_batch_dma(
        &mut self,
        requests: &[(u64, PhysAddr, u16)],
    ) -> Result<usize, NvmeError> {
        let mut submitted = 0usize;
        for &(lba, phys, count) in requests {
            if self.available_slots() == 0 {
                break;
            }
            self.enqueue_read_page_dma(lba, phys, count)?;
            submitted += 1;
        }
        if submitted > 0 {
            self.submit_queued();
        }
        Ok(submitted)
    }

    /// Enqueues a batch of zero-copy 4 KiB DMA writes (`(start_lba, phys_addr, lba_count)`)
    /// and rings the SQ doorbell once, returning the number of commands submitted.
    pub fn submit_write_batch_dma(
        &mut self,
        requests: &[(u64, PhysAddr, u16)],
    ) -> Result<usize, NvmeError> {
        let mut submitted = 0usize;
        for &(lba, phys, count) in requests {
            if self.available_slots() == 0 {
                break;
            }
            self.enqueue_write_page_dma(lba, phys, count)?;
            submitted += 1;
        }
        if submitted > 0 {
            self.submit_queued();
        }
        Ok(submitted)
    }

    /// Non-blocking completion reap: drains up to `out.len()` completed
    /// commands from the CQ and rings the CQ head doorbell once.
    #[inline]
    pub fn poll_completions(&mut self, out: &mut [NvmeCompletion]) -> usize {
        self.qp.poll_completions(out)
    }

    /// Polls until at least one in-flight completion is reaped into `out`,
    /// returning the count reaped (without waiting for the entire queue to
    /// drain to empty so rolling pipelines keep the controller saturated).
    pub fn wait_completions(&mut self, out: &mut [NvmeCompletion]) -> Result<usize, NvmeError> {
        if out.is_empty() || self.in_flight() == 0 {
            return Ok(0);
        }
        self.submit_queued();
        for _ in 0..MAX_POLL_ITERS {
            let n = self.poll_completions(out);
            if n > 0 {
                return Ok(n);
            }
        }
        Err(NvmeError::Timeout)
    }

    /// Flushes any queued SQEs and polls until all currently in-flight commands
    /// complete, returning the number of completions reaped (or the first NVMe
    /// command error after draining all remaining in-flight entries).
    pub fn drain_all(&mut self) -> Result<usize, NvmeError> {
        self.submit_queued();
        let mut total = 0usize;
        let mut first_err: Option<NvmeError> = None;
        let mut buf = [NvmeCompletion {
            cid: 0,
            dw0: 0,
            status_code: 0,
        }; 32];
        let mut spins = 0u32;
        while self.in_flight() > 0 {
            let n = self.poll_completions(&mut buf);
            if n == 0 {
                spins += 1;
                if spins >= MAX_POLL_ITERS {
                    return Err(NvmeError::Timeout);
                }
                core::hint::spin_loop();
                continue;
            }
            spins = 0;
            for c in &buf[..n] {
                if first_err.is_none()
                    && let Err(e) = c.into_result()
                {
                    first_err = Some(e);
                }
            }
            total += n;
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(total)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn from_raw_for_test(
        qid: u16,
        depth: u16,
        sq_virt: NonNull<NvmeSqe>,
        cq_virt: NonNull<NvmeCqe>,
        sq_db: usize,
        cq_db: usize,
        ns: NvmeNamespaceInfo,
        bounce_virt: NonNull<u8>,
    ) -> Self {
        Self {
            qp: unsafe {
                NvmeQueuePair::from_raw_for_test(qid, depth, sq_virt, cq_virt, sq_db, cq_db)
            },
            ns,
            bounce_virt,
            bounce_phys: PhysAddr::new(0x20_0000),
            prp_list_virt: bounce_virt.cast::<u64>(),
            prp_list_phys: PhysAddr::new(0x20_1000),
            msix_enabled: false,
            volatile_write_cache: true,
        }
    }

    /// Reads `buf.len()` bytes (a non-zero multiple of `namespace().lba_size`)
    /// starting at logical block `start_lba`.
    pub fn read_blocks(&mut self, start_lba: u64, buf: &mut [u8]) -> Result<(), NvmeError> {
        let lba_size = self.ns.lba_size;
        if buf.is_empty() || !buf.len().is_multiple_of(lba_size) {
            return Err(NvmeError::InvalidRequest);
        }
        let total_lbas = (buf.len() / lba_size) as u64;
        if start_lba.saturating_add(total_lbas) > self.ns.lba_count {
            return Err(NvmeError::InvalidRequest);
        }

        let max_chunk = PAGE_SIZE_4K as usize;
        let mut offset = 0usize;
        let mut cur_lba = start_lba;
        while offset < buf.len() {
            let chunk_bytes = (buf.len() - offset).min(max_chunk);
            let chunk_lbas = (chunk_bytes / lba_size) as u16;
            self.read_page_dma(cur_lba, self.bounce_phys, chunk_lbas)?;
            // SAFETY: Controller wrote `chunk_bytes` into our exclusive bounce page.
            unsafe {
                ptr::copy_nonoverlapping(
                    self.bounce_virt.as_ptr(),
                    buf.as_mut_ptr().add(offset),
                    chunk_bytes,
                );
            }
            offset += chunk_bytes;
            cur_lba += u64::from(chunk_lbas);
        }
        Ok(())
    }

    /// Writes `buf.len()` bytes (a non-zero multiple of `namespace().lba_size`)
    /// starting at logical block `start_lba`.
    pub fn write_blocks(&mut self, start_lba: u64, buf: &[u8]) -> Result<(), NvmeError> {
        let lba_size = self.ns.lba_size;
        if buf.is_empty() || !buf.len().is_multiple_of(lba_size) {
            return Err(NvmeError::InvalidRequest);
        }
        let total_lbas = (buf.len() / lba_size) as u64;
        if start_lba.saturating_add(total_lbas) > self.ns.lba_count {
            return Err(NvmeError::InvalidRequest);
        }

        let max_chunk = PAGE_SIZE_4K as usize;
        let mut offset = 0usize;
        let mut cur_lba = start_lba;
        while offset < buf.len() {
            let chunk_bytes = (buf.len() - offset).min(max_chunk);
            let chunk_lbas = (chunk_bytes / lba_size) as u16;
            // SAFETY: `bounce_virt` is our exclusive 4 KiB DMA page.
            unsafe {
                ptr::copy_nonoverlapping(
                    buf.as_ptr().add(offset),
                    self.bounce_virt.as_ptr(),
                    chunk_bytes,
                );
            }
            self.write_page_dma(cur_lba, self.bounce_phys, chunk_lbas)?;
            offset += chunk_bytes;
            cur_lba += u64::from(chunk_lbas);
        }
        Ok(())
    }

    /// Zero-copy single-page NVMe Read directly into caller-provided 4 KiB
    /// aligned DMA physical address `phys_addr` (`lba_count * lba_size <= 4096`).
    pub fn read_page_dma(
        &mut self,
        start_lba: u64,
        phys_addr: PhysAddr,
        lba_count: u16,
    ) -> Result<(), NvmeError> {
        let sqe = self.build_rw_sqe(NVM_OP_READ, start_lba, phys_addr, lba_count)?;
        self.qp.submit_and_wait(sqe)?;
        Ok(())
    }

    /// Zero-copy single-page NVMe Write directly from caller-provided 4 KiB
    /// aligned DMA physical address `phys_addr` (`lba_count * lba_size <= 4096`).
    pub fn write_page_dma(
        &mut self,
        start_lba: u64,
        phys_addr: PhysAddr,
        lba_count: u16,
    ) -> Result<(), NvmeError> {
        let sqe = self.build_rw_sqe(NVM_OP_WRITE, start_lba, phys_addr, lba_count)?;
        self.qp.submit_and_wait(sqe)?;
        Ok(())
    }

    /// Zero-copy single-page durable NVMe Write with Force Unit Access
    /// (`CDW12 |= NVM_RW_FUA`), committing directly to non-volatile media in
    /// one command without a trailing `FLUSH`.
    pub fn write_page_dma_fua(
        &mut self,
        start_lba: u64,
        phys_addr: PhysAddr,
        lba_count: u16,
    ) -> Result<(), NvmeError> {
        let mut sqe = self.build_rw_sqe(NVM_OP_WRITE, start_lba, phys_addr, lba_count)?;
        sqe.cdw12 |= NVM_RW_FUA;
        self.qp.submit_and_wait(sqe)?;
        Ok(())
    }

    /// Issues an NVMe Flush command on this queue's active namespace.
    pub fn flush(&mut self) -> Result<(), NvmeError> {
        let mut sqe = NvmeSqe::new(NVM_OP_FLUSH, 0);
        sqe.nsid = self.ns.nsid;
        self.qp.submit_and_wait(sqe)?;
        Ok(())
    }

    /// Executes a synchronous multi-page (`4 KiB..=2 MiB`) NVMe DMA read using
    /// `PRP1` + `PRP2` / PRP-list directly into `phys_pages`.
    pub fn read_pages_prp(
        &mut self,
        start_lba: u64,
        phys_pages: &[PhysAddr],
    ) -> Result<(), NvmeError> {
        self.exec_pages_prp(NVM_OP_READ, start_lba, phys_pages, false)
    }

    /// Executes a synchronous multi-page (`4 KiB..=2 MiB`) NVMe DMA write using
    /// `PRP1` + `PRP2` / PRP-list directly from `phys_pages` (with optional `FUA`).
    pub fn write_pages_prp(
        &mut self,
        start_lba: u64,
        phys_pages: &[PhysAddr],
        fua: bool,
    ) -> Result<(), NvmeError> {
        self.exec_pages_prp(NVM_OP_WRITE, start_lba, phys_pages, fua)
    }

    fn exec_pages_prp(
        &mut self,
        opcode: u8,
        start_lba: u64,
        phys_pages: &[PhysAddr],
        fua: bool,
    ) -> Result<(), NvmeError> {
        let total_bytes = phys_pages.len().saturating_mul(PAGE_SIZE_4K as usize);
        let lba_count = total_bytes / self.ns.lba_size;
        if lba_count == 0
            || !total_bytes.is_multiple_of(self.ns.lba_size)
            || lba_count > 65_536
            || start_lba.saturating_add(lba_count as u64) > self.ns.lba_count
        {
            return Err(NvmeError::InvalidRequest);
        }
        // SAFETY: Exclusively owned 4 KiB PRP-list DMA page (`512` `u64` entries).
        let prp_slice = unsafe { core::slice::from_raw_parts_mut(self.prp_list_virt.as_ptr(), 512) };
        let (prp1, prp2, _) = build_prp_entries(phys_pages, self.prp_list_phys, prp_slice)?;
        fence(Ordering::Release);

        let mut sqe = NvmeSqe::new(opcode, 0);
        sqe.nsid = self.ns.nsid;
        sqe.prp1 = prp1;
        sqe.prp2 = prp2;
        sqe.cdw10 = start_lba as u32;
        sqe.cdw11 = (start_lba >> 32) as u32;
        sqe.cdw12 = ((lba_count - 1) as u32) | if fua { NVM_RW_FUA } else { 0 };
        self.qp.submit_and_wait(sqe)?;
        Ok(())
    }

    /// Issues an NVMe Dataset Management (`TRIM` / Deallocate, opcode `0x09`)
    /// command for `1..=256` LBA ranges.
    pub fn trim_ranges(&mut self, ranges: &[NvmeDsmRange]) -> Result<(), NvmeError> {
        if ranges.is_empty() || ranges.len() > NVME_MAX_DSM_RANGES {
            return Err(NvmeError::InvalidRequest);
        }
        for r in ranges {
            if r.nlb == 0
                || r.slba
                    .checked_add(u64::from(r.nlb))
                    .is_none_or(|end| end > self.ns.lba_count)
            {
                return Err(NvmeError::InvalidRequest);
            }
        }
        // SAFETY: `bounce_virt` is an exclusively owned 4 KiB DMA page (`256 * 16B == 4096B`).
        let dst = self.bounce_virt.cast::<NvmeDsmRange>().as_ptr();
        unsafe {
            for (i, r) in ranges.iter().enumerate() {
                ptr::write_volatile(dst.add(i), *r);
            }
        }
        fence(Ordering::Release);

        let mut sqe = NvmeSqe::new(NVM_OP_DATASET_MANAGEMENT, 0);
        sqe.nsid = self.ns.nsid;
        sqe.prp1 = self.bounce_phys.as_u64();
        sqe.cdw10 = (ranges.len() - 1) as u32; // NR (0-based number of ranges)
        sqe.cdw11 = 1 << 2; // AD = Attribute Deallocate (TRIM)
        self.qp.submit_and_wait(sqe)?;
        Ok(())
    }

    /// Polls for at least one completion within `max_spins`, returning
    /// `Err(NvmeError::Timeout)` if a command appears hung so the caller can
    /// invoke [`NvmeController::reset_and_reinit`].
    pub fn poll_completion_bounded(&mut self, max_spins: u32) -> Result<NvmeCompletion, NvmeError> {
        let mut out = [NvmeCompletion {
            cid: 0,
            dw0: 0,
            status_code: 0,
        }; 1];
        for _ in 0..max_spins.max(1) {
            if self.poll_completions(&mut out) > 0 {
                return Ok(out[0]);
            }
            core::hint::spin_loop();
        }
        Err(NvmeError::Timeout)
    }
}

/// Pure-Rust PCIe NVMe controller managing the Admin queue and one or more
/// per-core [`NvmeIoQueue`] pairs.
#[derive(Debug)]
pub struct NvmeController {
    bar_virt: usize,
    version: u32,
    doorbell_stride: usize,
    volatile_write_cache: bool,
    admin: NvmeQueuePair,
    admin_scratch_virt: NonNull<u8>,
    admin_scratch_phys: PhysAddr,
    reset_count: u64,
    namespace: NvmeNamespaceInfo,
    model: [u8; 40],
    serial: [u8; 20],
    io_queues: Vec<NvmeIoQueue>,
}

impl NvmeController {
    /// Returns `true` if `dev` is a PCIe NVMe controller (`class 01:08:02`).
    #[inline]
    pub const fn matches(dev: &PciDeviceInfo) -> bool {
        dev.class_code == PCI_CLASS_MASS_STORAGE
            && dev.subclass == PCI_SUBCLASS_NVM
            && dev.prog_if == PCI_PROGIF_NVME
    }

    /// Initializes an NVMe controller at `dev`, identifies its controller and
    /// first active namespace, and allocates up to `desired_io_queues` lock-free
    /// poll-mode I/O queue pairs (clamped to `1..=hardware_max`).
    ///
    /// # Safety
    ///
    /// `dev`'s BAR 0 must be mapped readable/writable as uncacheable MMIO via
    /// `direct_map`.
    pub unsafe fn init<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        dev: &PciDeviceInfo,
        direct_map: DirectMapOffset,
        pages: &mut P,
        desired_io_queues: u16,
    ) -> Result<Self, NvmeError> {
        // SAFETY: Caller guarantees mapped MMIO BAR 0.
        unsafe { Self::init_with_msix(access, dev, direct_map, pages, desired_io_queues, &[]) }
    }

    /// Initializes an NVMe controller at `dev` and optionally enables PCIe MSI-X
    /// interrupts on I/O CQs `1..=io_msix_routes.len()` (routing queue `i` to
    /// `io_msix_routes[i]` via MSI-X table entry `i + 1`).
    ///
    /// Queues beyond `io_msix_routes.len()` (or all queues if the controller has
    /// no MSI-X capability) operate cleanly in poll mode (`IEN = 0`).
    ///
    /// # Safety
    ///
    /// `dev`'s BAR 0 and MSI-X table BAR (when `io_msix_routes` is non-empty)
    /// must be mapped readable/writable as uncacheable MMIO via `direct_map`,
    /// and valid IDT handlers must be installed for every route vector.
    pub unsafe fn init_with_msix<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        dev: &PciDeviceInfo,
        direct_map: DirectMapOffset,
        pages: &mut P,
        desired_io_queues: u16,
        io_msix_routes: &[MsixRoute],
    ) -> Result<Self, NvmeError> {
        if !Self::matches(dev) {
            return Err(NvmeError::NotNvmeDevice);
        }
        let bar_phys = match dev.bars[0] {
            Some(PciBar::Memory { base, size, .. }) if size >= 0x2000 => base,
            _ => return Err(NvmeError::InvalidBar),
        };
        let bar_virt = direct_map
            .phys_to_virt(bar_phys)
            .ok_or(NvmeError::InvalidBar)?
            .as_u64() as usize;

        enable_memory_and_bus_master(access, dev.addr);

        let cap = Self::read_u64_at(bar_virt, REG_CAP);
        let version = Self::read_u32_at(bar_virt, REG_VS);
        let mqes = ((cap & 0xFFFF) as u16).saturating_add(1);
        let dstrd = ((cap >> 32) & 0xF) as usize;
        let mpsmin = (cap >> 48) & 0xF;
        if mpsmin != 0 {
            return Err(NvmeError::UnsupportedPageSize);
        }
        let doorbell_stride = 4usize << dstrd;
        let admin_depth = NVME_QUEUE_DEPTH.min(mqes).max(2);
        let io_depth = NVME_IO_QUEUE_DEPTH.min(mqes).max(2);

        // 1. Disable controller if currently enabled.
        let cc = Self::read_u32_at(bar_virt, REG_CC);
        if (cc & CC_EN) != 0 {
            Self::write_u32_at(bar_virt, REG_CC, cc & !CC_EN);
        }
        Self::wait_ready(bar_virt, false)?;

        // 2. Allocate and register Admin SQ/CQ.
        let mut admin = NvmeQueuePair::alloc(0, admin_depth, bar_virt, doorbell_stride, pages)?;
        let aqa = (u32::from(admin_depth - 1) << 16) | u32::from(admin_depth - 1);
        Self::write_u32_at(bar_virt, REG_AQA, aqa);
        Self::write_u64_at(bar_virt, REG_ASQ, admin.sq_phys.as_u64());
        Self::write_u64_at(bar_virt, REG_ACQ, admin.cq_phys.as_u64());

        // 3. Enable controller with 64-byte SQEs and 16-byte CQEs, 4 KiB pages.
        Self::write_u32_at(bar_virt, REG_CC, CC_IOCQES_16B | CC_IOSQES_64B | CC_EN);
        Self::wait_ready(bar_virt, true)?;

        // 4. Identify Controller (CNS = 1).
        let (id_virt, id_phys) = pages.alloc_pages(1).ok_or(NvmeError::OutOfMemory)?;
        // SAFETY: Exclusive 4 KiB scratch page.
        unsafe { ptr::write_bytes(id_virt.as_ptr(), 0, PAGE_SIZE_4K as usize) };

        let mut id_ctrl = NvmeSqe::new(ADMIN_OP_IDENTIFY, 0);
        id_ctrl.prp1 = id_phys.as_u64();
        id_ctrl.cdw10 = 1; // CNS = Identify Controller
        admin.submit_and_wait(id_ctrl)?;

        // SAFETY: Controller filled the 4 KiB Identify Controller structure.
        let id_bytes =
            unsafe { core::slice::from_raw_parts(id_virt.as_ptr(), PAGE_SIZE_4K as usize) };
        let mut serial = [0u8; 20];
        let mut model = [0u8; 40];
        serial.copy_from_slice(&id_bytes[4..24]);
        model.copy_from_slice(&id_bytes[24..64]);
        let nn = u32::from_le_bytes([id_bytes[516], id_bytes[517], id_bytes[518], id_bytes[519]]);
        let volatile_write_cache = (id_bytes[525] & 1) != 0;

        // 5. Find first active namespace (probe NSID 1..=nn.clamp(1, 16)).
        let max_ns = nn.clamp(1, 16);
        let mut namespace = None;
        for nsid in 1..=max_ns {
            // SAFETY: Exclusive 4 KiB scratch page.
            unsafe { ptr::write_bytes(id_virt.as_ptr(), 0, PAGE_SIZE_4K as usize) };
            let mut id_ns = NvmeSqe::new(ADMIN_OP_IDENTIFY, 0);
            id_ns.nsid = nsid;
            id_ns.prp1 = id_phys.as_u64();
            id_ns.cdw10 = 0; // CNS = Identify Namespace
            if admin.submit_and_wait(id_ns).is_err() {
                continue;
            }
            // SAFETY: Controller filled the 4 KiB Identify Namespace structure.
            let ns_bytes =
                unsafe { core::slice::from_raw_parts(id_virt.as_ptr(), PAGE_SIZE_4K as usize) };
            if let Some(info) = decode_identify_namespace(nsid, ns_bytes) {
                namespace = Some(info);
                break;
            }
        }
        let namespace = namespace.ok_or(NvmeError::NoNamespace)?;

        // 6. Request I/O queue count via Set Features (Number of Queues = 0x07).
        let req_q = desired_io_queues.max(1);
        let mut set_q = NvmeSqe::new(ADMIN_OP_SET_FEATURES, 0);
        set_q.cdw10 = FEAT_NUMBER_OF_QUEUES;
        set_q.cdw11 = (u32::from(req_q - 1) << 16) | u32::from(req_q - 1);
        let q_cqe = admin.submit_and_wait(set_q)?;
        let alloc_sq = ((q_cqe.dw0 & 0xFFFF) as u16).saturating_add(1);
        let alloc_cq = (((q_cqe.dw0 >> 16) & 0xFFFF) as u16).saturating_add(1);
        let actual_queues = req_q.min(alloc_sq).min(alloc_cq).max(1);

        // 6b. Optionally program PCIe MSI-X entries `1..=N` for I/O CQs (leaving entry 0 for Admin).
        let mut msix_active_queues = 0u16;
        if !io_msix_routes.is_empty()
            && let Some(cap) = find_msix_cap(access, dev.addr)
            && cap.table_size >= 2
        {
            let max_vec_queues = (cap.table_size - 1).min(actual_queues);
            let bind_count = (io_msix_routes.len().min(usize::from(max_vec_queues))) as u16;
            if bind_count > 0 {
                let mut entries = Vec::with_capacity(usize::from(bind_count));
                for qid in 1..=bind_count {
                    entries.push((qid, io_msix_routes[usize::from(qid - 1)]));
                }
                // SAFETY: Caller guarantees mapped MSI-X BAR and installed IDT stubs.
                if unsafe { configure_msix(access, dev, direct_map, &entries) }.is_ok() {
                    msix_active_queues = bind_count;
                }
            }
        }

        // 7. Create deep I/O CQ + SQ pairs (QID 1..=actual_queues, up to QD=256).
        let mut io_queues = Vec::with_capacity(usize::from(actual_queues));
        for qid in 1..=actual_queues {
            let qp = NvmeQueuePair::alloc(qid, io_depth, bar_virt, doorbell_stride, pages)?;
            let use_msix = qid <= msix_active_queues;

            let mut create_cq = NvmeSqe::new(ADMIN_OP_CREATE_IO_CQ, 0);
            create_cq.prp1 = qp.cq_phys.as_u64();
            create_cq.cdw10 = (u32::from(io_depth - 1) << 16) | u32::from(qid);
            create_cq.cdw11 = if use_msix {
                // IV = qid (bits 31:16), IEN = 1 (bit 1), PC = 1 (bit 0)
                (u32::from(qid) << 16) | 0x3
            } else {
                0x1 // PC=1 (physically contiguous), IEN=0 (polling)
            };
            admin.submit_and_wait(create_cq)?;

            let mut create_sq = NvmeSqe::new(ADMIN_OP_CREATE_IO_SQ, 0);
            create_sq.prp1 = qp.sq_phys.as_u64();
            create_sq.cdw10 = (u32::from(io_depth - 1) << 16) | u32::from(qid);
            create_sq.cdw11 = (u32::from(qid) << 16) | 0x1; // CQID=qid, PC=1
            admin.submit_and_wait(create_sq)?;

            let (bounce_virt, bounce_phys) = pages.alloc_pages(1).ok_or(NvmeError::OutOfMemory)?;
            let (prp_raw, prp_list_phys) = pages.alloc_pages(1).ok_or(NvmeError::OutOfMemory)?;
            // SAFETY: Exclusive 4 KiB DMA bounce and PRP-list pages.
            unsafe {
                ptr::write_bytes(bounce_virt.as_ptr(), 0, PAGE_SIZE_4K as usize);
                ptr::write_bytes(prp_raw.as_ptr(), 0, PAGE_SIZE_4K as usize);
            }

            io_queues.push(NvmeIoQueue {
                qp,
                ns: namespace,
                bounce_virt,
                bounce_phys,
                prp_list_virt: prp_raw.cast::<u64>(),
                prp_list_phys,
                msix_enabled: use_msix,
                volatile_write_cache,
            });
        }

        Ok(Self {
            bar_virt,
            version,
            doorbell_stride,
            volatile_write_cache,
            admin,
            admin_scratch_virt: id_virt,
            admin_scratch_phys: id_phys,
            reset_count: 0,
            namespace,
            model,
            serial,
            io_queues,
        })
    }

    #[inline]
    fn read_u32_at(bar_virt: usize, offset: usize) -> u32 {
        // SAFETY: BAR 0 MMIO region validated by caller.
        unsafe { ptr::read_volatile(ptr::with_exposed_provenance::<u32>(bar_virt + offset)) }
    }

    #[inline]
    fn write_u32_at(bar_virt: usize, offset: usize, val: u32) {
        // SAFETY: BAR 0 MMIO region validated by caller.
        unsafe {
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u32>(bar_virt + offset),
                val,
            );
        }
    }

    #[inline]
    fn read_u64_at(bar_virt: usize, offset: usize) -> u64 {
        let lo = Self::read_u32_at(bar_virt, offset);
        let hi = Self::read_u32_at(bar_virt, offset + 4);
        u64::from(lo) | (u64::from(hi) << 32)
    }

    #[inline]
    fn write_u64_at(bar_virt: usize, offset: usize, val: u64) {
        Self::write_u32_at(bar_virt, offset, val as u32);
        Self::write_u32_at(bar_virt, offset + 4, (val >> 32) as u32);
    }

    fn wait_ready(bar_virt: usize, expect_ready: bool) -> Result<(), NvmeError> {
        for _ in 0..MAX_POLL_ITERS {
            let csts = Self::read_u32_at(bar_virt, REG_CSTS);
            if (csts & CSTS_CFS) != 0 {
                return Err(NvmeError::ControllerFatal);
            }
            if ((csts & CSTS_RDY) != 0) == expect_ready {
                return Ok(());
            }
            core::hint::spin_loop();
        }
        Err(NvmeError::Timeout)
    }

    /// Returns the NVMe controller specification version register (`VS`).
    #[inline]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Returns the controller doorbell stride in bytes (`4 << DSTRD`).
    #[inline]
    pub const fn doorbell_stride(&self) -> usize {
        self.doorbell_stride
    }

    /// Returns `true` if `Identify Controller` reported a volatile write cache (`VWC` bit 0).
    #[inline]
    pub const fn has_volatile_write_cache(&self) -> bool {
        self.volatile_write_cache
    }

    /// Returns the active namespace metadata discovered during init.
    #[inline]
    pub const fn namespace(&self) -> NvmeNamespaceInfo {
        self.namespace
    }

    /// Returns the trimmed ASCII controller model string from `Identify Controller`.
    pub fn model_str(&self) -> &str {
        core::str::from_utf8(&self.model).unwrap_or("").trim()
    }

    /// Returns the trimmed ASCII controller serial string from `Identify Controller`.
    pub fn serial_str(&self) -> &str {
        core::str::from_utf8(&self.serial).unwrap_or("").trim()
    }

    /// Returns the number of allocated I/O queue pairs still owned by the controller.
    #[inline]
    pub fn io_queue_count(&self) -> usize {
        self.io_queues.len()
    }

    /// Returns a mutable reference to I/O queue `index` (`0..io_queue_count()`).
    #[inline]
    pub fn io_queue_mut(&mut self, index: usize) -> Option<&mut NvmeIoQueue> {
        self.io_queues.get_mut(index)
    }

    /// Detaches all allocated per-core I/O queues so each worker core can own
    /// its own lock-free [`NvmeIoQueue`].
    #[inline]
    pub fn take_io_queues(&mut self) -> Vec<NvmeIoQueue> {
        core::mem::take(&mut self.io_queues)
    }

    /// Convenience helper: reads logical blocks using I/O queue `0`.
    pub fn read_blocks(&mut self, start_lba: u64, buf: &mut [u8]) -> Result<(), NvmeError> {
        self.io_queues
            .first_mut()
            .ok_or(NvmeError::InvalidRequest)?
            .read_blocks(start_lba, buf)
    }

    /// Convenience helper: writes logical blocks using I/O queue `0`.
    pub fn write_blocks(&mut self, start_lba: u64, buf: &[u8]) -> Result<(), NvmeError> {
        self.io_queues
            .first_mut()
            .ok_or(NvmeError::InvalidRequest)?
            .write_blocks(start_lba, buf)
    }

    /// Convenience helper: flushes the active namespace using I/O queue `0`.
    pub fn flush(&mut self) -> Result<(), NvmeError> {
        self.io_queues
            .first_mut()
            .ok_or(NvmeError::InvalidRequest)?
            .flush()
    }

    /// Returns the mapped virtual base address of BAR 0 (useful for diagnostics).
    #[inline]
    pub const fn bar_virt(&self) -> usize {
        self.bar_virt
    }

    /// Returns the Admin queue's current queue ID (`0`).
    #[inline]
    pub const fn admin_qid(&self) -> u16 {
        self.admin.qid
    }

    /// Number of controller resets performed via [`Self::reset_and_reinit`].
    #[inline]
    pub const fn reset_count(&self) -> u64 {
        self.reset_count
    }

    /// Queries the NVMe SMART / Health Information Log (`GET LOG PAGE`, `LID = 0x02`).
    pub fn get_smart_health(&mut self) -> Result<NvmeSmartHealth, NvmeError> {
        // SAFETY: Exclusively owned 4 KiB admin scratch page.
        unsafe { ptr::write_bytes(self.admin_scratch_virt.as_ptr(), 0, 512) };
        fence(Ordering::Release);
        let mut sqe = NvmeSqe::new(ADMIN_OP_GET_LOG_PAGE, 0);
        sqe.nsid = 0xFFFF_FFFF; // Global controller SMART/Health log
        sqe.prp1 = self.admin_scratch_phys.as_u64();
        // NUMDL = 127 (128 dwords = 512 bytes) in bits 27:16, LID = 0x02 in bits 7:0.
        sqe.cdw10 = (127u32 << 16) | LOG_ID_SMART_HEALTH;
        self.admin.submit_and_wait(sqe)?;
        fence(Ordering::Acquire);
        // SAFETY: Controller wrote 512 bytes into `admin_scratch_virt`.
        let buf = unsafe { core::slice::from_raw_parts(self.admin_scratch_virt.as_ptr(), 512) };
        NvmeSmartHealth::from_log_page(buf).ok_or(NvmeError::InvalidRequest)
    }

    /// Performs a clean NVMe controller reset (`CC.EN = 0 -> CSTS.RDY = 0 ->
    /// re-program AQA/ASQ/ACQ -> CC.EN = 1 -> CSTS.RDY = 1`) to recover from
    /// hung I/O completions or `CSTS.CFS`.
    pub fn reset_and_reinit(&mut self) -> Result<(), NvmeError> {
        let cc = Self::read_u32_at(self.bar_virt, REG_CC);
        if (cc & CC_EN) != 0 {
            Self::write_u32_at(self.bar_virt, REG_CC, cc & !CC_EN);
        }
        Self::wait_ready(self.bar_virt, false)?;

        // Zero admin SQ/CQ rings and reset phase/head/tail state.
        // SAFETY: Exclusively owned admin queue rings.
        unsafe {
            ptr::write_bytes(
                self.admin.sq_virt.as_ptr().cast::<u8>(),
                0,
                usize::from(self.admin.depth) * core::mem::size_of::<NvmeSqe>(),
            );
            ptr::write_bytes(
                self.admin.cq_virt.as_ptr().cast::<u8>(),
                0,
                usize::from(self.admin.depth) * core::mem::size_of::<NvmeCqe>(),
            );
        }
        fence(Ordering::Release);
        self.admin.sq_tail = 0;
        self.admin.cq_head = 0;
        self.admin.cq_phase = true;
        self.admin.in_flight = 0;

        let aqa = (u32::from(self.admin.depth - 1) << 16) | u32::from(self.admin.depth - 1);
        Self::write_u32_at(self.bar_virt, REG_AQA, aqa);
        Self::write_u64_at(self.bar_virt, REG_ASQ, self.admin.sq_phys.as_u64());
        Self::write_u64_at(self.bar_virt, REG_ACQ, self.admin.cq_phys.as_u64());
        Self::write_u32_at(self.bar_virt, REG_CC, CC_IOCQES_16B | CC_IOSQES_64B | CC_EN);
        Self::wait_ready(self.bar_virt, true)?;

        // Re-request I/O queue count via Set Features (Number of Queues = 0x07)
        // before recreating I/O queues (required by strict NVMe/Nitro controllers).
        if !self.io_queues.is_empty() {
            let req_q = (self.io_queues.len() as u16).max(1);
            let mut set_q = NvmeSqe::new(ADMIN_OP_SET_FEATURES, 0);
            set_q.cdw10 = FEAT_NUMBER_OF_QUEUES;
            set_q.cdw11 = (u32::from(req_q - 1) << 16) | u32::from(req_q - 1);
            self.admin.submit_and_wait(set_q)?;
        }

        // Recreate any attached I/O queues in place.
        for ioq in &mut self.io_queues {
            // SAFETY: Exclusively owned I/O queue rings.
            unsafe {
                ptr::write_bytes(
                    ioq.qp.sq_virt.as_ptr().cast::<u8>(),
                    0,
                    usize::from(ioq.qp.depth) * core::mem::size_of::<NvmeSqe>(),
                );
                ptr::write_bytes(
                    ioq.qp.cq_virt.as_ptr().cast::<u8>(),
                    0,
                    usize::from(ioq.qp.depth) * core::mem::size_of::<NvmeCqe>(),
                );
            }
            fence(Ordering::Release);
            ioq.qp.sq_tail = 0;
            ioq.qp.cq_head = 0;
            ioq.qp.cq_phase = true;
            ioq.qp.in_flight = 0;

            let mut create_cq = NvmeSqe::new(ADMIN_OP_CREATE_IO_CQ, 0);
            create_cq.prp1 = ioq.qp.cq_phys.as_u64();
            create_cq.cdw10 = (u32::from(ioq.qp.depth - 1) << 16) | u32::from(ioq.qp.qid);
            create_cq.cdw11 = if ioq.msix_enabled {
                (u32::from(ioq.qp.qid) << 16) | 0x3
            } else {
                0x1
            };
            self.admin.submit_and_wait(create_cq)?;

            let mut create_sq = NvmeSqe::new(ADMIN_OP_CREATE_IO_SQ, 0);
            create_sq.prp1 = ioq.qp.sq_phys.as_u64();
            create_sq.cdw10 = (u32::from(ioq.qp.depth - 1) << 16) | u32::from(ioq.qp.qid);
            create_sq.cdw11 = (u32::from(ioq.qp.qid) << 16) | 0x1;
            self.admin.submit_and_wait(create_sq)?;
        }

        self.reset_count = self.reset_count.saturating_add(1);
        Ok(())
    }
}

/// Decodes `Identify Namespace` (`CNS = 0`, 4096 bytes) into [`NvmeNamespaceInfo`].
///
/// Returns `None` if `NSZE == 0` (inactive namespace) or if the active LBA
/// format reports an unsupported block size (`< 512` or `> 4096` bytes).
pub fn decode_identify_namespace(nsid: u32, id_ns: &[u8]) -> Option<NvmeNamespaceInfo> {
    if id_ns.len() < 192 {
        return None;
    }
    let nsze = u64::from_le_bytes([
        id_ns[0], id_ns[1], id_ns[2], id_ns[3], id_ns[4], id_ns[5], id_ns[6], id_ns[7],
    ]);
    if nsze == 0 {
        return None;
    }
    let flbas_idx = usize::from(id_ns[26] & 0x0F);
    let lbaf_off = 128 + flbas_idx * 4;
    let lbads = id_ns[lbaf_off + 2];
    if !(9..=12).contains(&lbads) {
        return None;
    }
    Some(NvmeNamespaceInfo {
        nsid,
        lba_count: nsze,
        lba_size: 1usize << lbads,
    })
}
