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

use crate::pci::{PciBar, PciConfigAccess, PciDeviceInfo, enable_memory_and_bus_master};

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
const ADMIN_OP_CREATE_IO_CQ: u8 = 0x05;
const ADMIN_OP_IDENTIFY: u8 = 0x06;
const ADMIN_OP_SET_FEATURES: u8 = 0x09;

// Admin Set Features IDs.
const FEAT_NUMBER_OF_QUEUES: u32 = 0x07;

// NVM I/O opcodes.
const NVM_OP_FLUSH: u8 = 0x00;
const NVM_OP_WRITE: u8 = 0x01;
const NVM_OP_READ: u8 = 0x02;

/// Queue depth for Admin and I/O rings (64 SQEs = 4096 bytes = 1 page).
pub const NVME_QUEUE_DEPTH: u16 = 64;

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
        debug_assert!((2..=NVME_QUEUE_DEPTH).contains(&depth));
        let (sq_raw, sq_phys) = pages.alloc_pages(1).ok_or(NvmeError::OutOfMemory)?;
        let (cq_raw, cq_phys) = pages.alloc_pages(1).ok_or(NvmeError::OutOfMemory)?;
        // SAFETY: Freshly allocated exclusive 4 KiB DMA pages.
        unsafe {
            ptr::write_bytes(sq_raw.as_ptr(), 0, PAGE_SIZE_4K as usize);
            ptr::write_bytes(cq_raw.as_ptr(), 0, PAGE_SIZE_4K as usize);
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
        })
    }

    fn alloc_cid(&mut self) -> u16 {
        let cid = self.next_cid;
        self.next_cid = self.next_cid.wrapping_add(1);
        if self.next_cid == 0 {
            self.next_cid = 1;
        }
        cid
    }

    /// Submits a single SQE and synchronously polls the CQ until its completion arrives.
    fn submit_and_wait(&mut self, mut sqe: NvmeSqe) -> Result<NvmeCqe, NvmeError> {
        let cid = self.alloc_cid();
        sqe.cdw0 = (sqe.cdw0 & 0x0000_FFFF) | ((cid as u32) << 16);

        let slot = usize::from(self.sq_tail);
        // SAFETY: `slot < depth <= 64` fits within our 4 KiB SQ page.
        unsafe {
            ptr::write_volatile(self.sq_virt.as_ptr().add(slot), sqe);
        }
        fence(Ordering::Release);

        self.sq_tail = (self.sq_tail + 1) % self.depth;
        // SAFETY: `sq_db` points to the controller's 32-bit SQ tail doorbell in BAR 0.
        unsafe {
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u32>(self.sq_db),
                u32::from(self.sq_tail),
            );
        }

        let cq_slot = usize::from(self.cq_head);
        for _ in 0..MAX_POLL_ITERS {
            // SAFETY: `cq_slot < depth <= 64` fits within our 4 KiB CQ page.
            let cqe_ptr = unsafe { self.cq_virt.as_ptr().add(cq_slot) };
            // SAFETY: Reading volatile status word to detect phase flip.
            let status = unsafe { ptr::read_volatile(ptr::addr_of!((*cqe_ptr).status)) };
            if ((status & 1) != 0) == self.cq_phase {
                fence(Ordering::Acquire);
                // SAFETY: Device has finished writing the CQE.
                let cqe = unsafe { ptr::read_volatile(cqe_ptr) };

                self.cq_head += 1;
                if self.cq_head == self.depth {
                    self.cq_head = 0;
                    self.cq_phase = !self.cq_phase;
                }
                // SAFETY: `cq_db` points to the controller's 32-bit CQ head doorbell in BAR 0.
                unsafe {
                    ptr::write_volatile(
                        ptr::with_exposed_provenance_mut::<u32>(self.cq_db),
                        u32::from(self.cq_head),
                    );
                }

                if cqe.status_code() != 0 {
                    return Err(NvmeError::CommandFailed(cqe.status_code()));
                }
                debug_assert_eq!(cqe.cid, cid);
                return Ok(cqe);
            }
            core::hint::spin_loop();
        }
        Err(NvmeError::Timeout)
    }
}

/// Lock-free per-core NVMe I/O queue pair with its own 4 KiB DMA bounce buffer.
///
/// Each worker core in a thread-per-core Glommio unikernel can own an
/// independent [`NvmeIoQueue`] obtained from [`NvmeController::take_io_queues`]
/// without locks or cross-core synchronization.
#[derive(Debug)]
pub struct NvmeIoQueue {
    qp: NvmeQueuePair,
    ns: NvmeNamespaceInfo,
    bounce_virt: NonNull<u8>,
    bounce_phys: PhysAddr,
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
        let bytes = usize::from(lba_count).saturating_mul(self.ns.lba_size);
        if lba_count == 0
            || bytes > PAGE_SIZE_4K as usize
            || (phys_addr.as_u64() & (PAGE_SIZE_4K - 1)) != 0
            || start_lba.saturating_add(u64::from(lba_count)) > self.ns.lba_count
        {
            return Err(NvmeError::InvalidRequest);
        }
        let mut sqe = NvmeSqe::new(NVM_OP_READ, 0);
        sqe.nsid = self.ns.nsid;
        sqe.prp1 = phys_addr.as_u64();
        sqe.cdw10 = start_lba as u32;
        sqe.cdw11 = (start_lba >> 32) as u32;
        sqe.cdw12 = u32::from(lba_count - 1);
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
        let bytes = usize::from(lba_count).saturating_mul(self.ns.lba_size);
        if lba_count == 0
            || bytes > PAGE_SIZE_4K as usize
            || (phys_addr.as_u64() & (PAGE_SIZE_4K - 1)) != 0
            || start_lba.saturating_add(u64::from(lba_count)) > self.ns.lba_count
        {
            return Err(NvmeError::InvalidRequest);
        }
        let mut sqe = NvmeSqe::new(NVM_OP_WRITE, 0);
        sqe.nsid = self.ns.nsid;
        sqe.prp1 = phys_addr.as_u64();
        sqe.cdw10 = start_lba as u32;
        sqe.cdw11 = (start_lba >> 32) as u32;
        sqe.cdw12 = u32::from(lba_count - 1);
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
}

/// Pure-Rust PCIe NVMe controller managing the Admin queue and one or more
/// per-core [`NvmeIoQueue`] pairs.
#[derive(Debug)]
pub struct NvmeController {
    bar_virt: usize,
    version: u32,
    doorbell_stride: usize,
    admin: NvmeQueuePair,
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
    /// I/O queue pairs (clamped to `1..=hardware_max`).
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
        let queue_depth = NVME_QUEUE_DEPTH.min(mqes).max(2);

        // 1. Disable controller if currently enabled.
        let cc = Self::read_u32_at(bar_virt, REG_CC);
        if (cc & CC_EN) != 0 {
            Self::write_u32_at(bar_virt, REG_CC, cc & !CC_EN);
        }
        Self::wait_ready(bar_virt, false)?;

        // 2. Allocate and register Admin SQ/CQ.
        let mut admin = NvmeQueuePair::alloc(0, queue_depth, bar_virt, doorbell_stride, pages)?;
        let aqa = (u32::from(queue_depth - 1) << 16) | u32::from(queue_depth - 1);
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

        // 7. Create I/O CQ + SQ pairs (QID 1..=actual_queues).
        let mut io_queues = Vec::with_capacity(usize::from(actual_queues));
        for qid in 1..=actual_queues {
            let qp = NvmeQueuePair::alloc(qid, queue_depth, bar_virt, doorbell_stride, pages)?;

            let mut create_cq = NvmeSqe::new(ADMIN_OP_CREATE_IO_CQ, 0);
            create_cq.prp1 = qp.cq_phys.as_u64();
            create_cq.cdw10 = (u32::from(queue_depth - 1) << 16) | u32::from(qid);
            create_cq.cdw11 = 0x1; // PC=1 (physically contiguous), IEN=0 (polling)
            admin.submit_and_wait(create_cq)?;

            let mut create_sq = NvmeSqe::new(ADMIN_OP_CREATE_IO_SQ, 0);
            create_sq.prp1 = qp.sq_phys.as_u64();
            create_sq.cdw10 = (u32::from(queue_depth - 1) << 16) | u32::from(qid);
            create_sq.cdw11 = (u32::from(qid) << 16) | 0x1; // CQID=qid, PC=1
            admin.submit_and_wait(create_sq)?;

            let (bounce_virt, bounce_phys) = pages.alloc_pages(1).ok_or(NvmeError::OutOfMemory)?;
            // SAFETY: Exclusive 4 KiB DMA bounce page.
            unsafe { ptr::write_bytes(bounce_virt.as_ptr(), 0, PAGE_SIZE_4K as usize) };

            io_queues.push(NvmeIoQueue {
                qp,
                ns: namespace,
                bounce_virt,
                bounce_phys,
            });
        }

        Ok(Self {
            bar_virt,
            version,
            doorbell_stride,
            admin,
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
