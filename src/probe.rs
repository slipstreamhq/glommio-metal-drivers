//! High-level PCIe device auto-discovery, MMIO BAR collection, and unified
//! pipelined block storage ([`MetalBlockDevice`]) for bare-metal Glommio
//! unikernels.
//!
//! Eliminates repetitive per-app PCIe scanning boilerplate while preserving
//! strict safety defaults:
//!
//! - [`collect_pci_mmio_ranges`] gathers every 32/64-bit PCIe memory BAR from
//!   enumerated devices so hardened W^X page tables map them uncacheable before
//!   `CR3` switches.
//! - [`MetalDevices::probe`] runs priority-ordered hardware selection:
//!   1. NIC: prefers AWS Nitro [`EnaDevice`] over [`VirtioNet`], configuring
//!      optional PCIe MSI-X interrupts.
//!   2. Entropy: mixes hardware randomness from [`VirtioRng`] (when present)
//!      plus the discovered NIC MAC address into `rng_entropy`.
//!   3. Block storage: prefers PCIe [`NvmeController`] over [`VirtioBlk`] and
//!      defaults `max_block_bytes` to `32 MiB` so OS/UEFI boot volumes (64 MiB+
//!      or AWS EBS root disks) are never accidentally claimed as scratch/WAL
//!      storage.

use alloc::{format, string::String, vec::Vec};
use core::{
    error::Error,
    fmt,
    ptr::{self, NonNull},
};

use glommio_metal_hal::{
    addr::{DirectMapOffset, PAGE_SIZE_4K, PhysAddr},
    slab::PageProvider,
};

use crate::{
    crash::NvmeCrashSink,
    ena::{EnaDevice, EnaTxPlacement},
    nic::MetalNic,
    nvme::{NvmeController, NvmeError, NvmeIoQueue, NvmeNamespaceInfo},
    pci::{MsixRoute, PciBar, PciConfigAccess, PciDeviceInfo, find_msix_cap},
    topology::{
        DEFAULT_DEDICATED_IO_CORE_THRESHOLD, HardwareIoCaps, IoTopologyPlan, IoTopologyPolicy,
        MAX_IO_TOPOLOGY_QUEUES, resolve_io_topology,
    },
    virtio::{VirtioError, blk::VirtioBlk, net::VirtioNet, rng::VirtioRng},
    watchdog::I6300esbWatchdog,
};

/// Default upper capacity cap (`32 MiB`) for automatic scratch/WAL block
/// claiming so larger UEFI boot disks and EBS root volumes stay untouched.
pub const DEFAULT_MAX_SCRATCH_BLOCK_BYTES: u64 = 32 * 1024 * 1024;

/// Default number of 4 KiB DMA ring pages reserved for pipelined NVMe page I/O
/// (`128` pages = `512 KiB`, supporting deep `QD=32..=128` continuous rolling
/// FUA pipelines and group-commit WAL batches).
pub const DEFAULT_NVME_DMA_PAGES: usize = 128;

/// Returns `true` if the first 4 KiB page (`LBA 0..8`) of a block volume has
/// neither a GPT header (`"EFI PART"` at LBA 1) nor a populated MBR partition
/// table (`0x55 0xAA` with any non-zero partition type entry).
///
/// Used by [`MetalDevices::probe_with_policy`] to safely claim raw unformatted
/// or WAL-formatted secondary NVMe drives (such as AWS EC2 NVMe Instance Store
/// on `c5d`/`i4i`/`.metal`) while never touching GPT/MBR UEFI boot volumes.
pub fn is_unpartitioned_or_wal_page0(page0: &[u8; 4096]) -> bool {
    if &page0[512..520] == b"EFI PART" {
        return false;
    }
    if page0[510] == 0x55 && page0[511] == 0xAA {
        for slot in 0..4usize {
            let part_type = page0[446 + slot * 16 + 4];
            if part_type != 0 {
                return false;
            }
        }
    }
    true
}

/// Collects every non-zero 32-bit and 64-bit memory-mapped PCIe BAR `(base, size)`
/// from `devices`.
///
/// Pass the returned slice directly to
/// `glommio_metal_runtime::boot::MetalEarlyBoot::harden_and_boot_smp` before
/// activating hardened W^X page tables.
pub fn collect_pci_mmio_ranges(devices: &[PciDeviceInfo]) -> Vec<(PhysAddr, u64)> {
    let mut ranges = Vec::with_capacity(devices.len() * 2);
    for dev in devices {
        for bar in dev.bars.iter().flatten() {
            if let PciBar::Memory { base, size, .. } = *bar
                && size > 0
            {
                ranges.push((base, size));
            }
        }
    }
    ranges
}

/// Error returned by [`MetalBlockDevice`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalBlockError {
    /// Underlying PCIe NVMe driver error.
    Nvme(NvmeError),
    /// Underlying VirtIO block driver error.
    Virtio(VirtioError),
    /// Requested page index exceeds volume capacity.
    OutOfBounds,
    /// Caller-supplied write payload exceeds one 4 KiB page (`4096` bytes).
    InvalidSize,
}

impl fmt::Display for MetalBlockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvme(e) => write!(f, "NVMe block error: {e:?}"),
            Self::Virtio(e) => write!(f, "VirtIO block error: {e:?}"),
            Self::OutOfBounds => f.write_str("block page index out of bounds"),
            Self::InvalidSize => f.write_str("page write payload exceeds 4096 bytes"),
        }
    }
}

impl Error for MetalBlockError {}

impl From<NvmeError> for MetalBlockError {
    fn from(e: NvmeError) -> Self {
        Self::Nvme(e)
    }
}

impl From<VirtioError> for MetalBlockError {
    fn from(e: VirtioError) -> Self {
        Self::Virtio(e)
    }
}

/// Unified 4 KiB page-oriented bare-metal block device over either a pipelined
/// PCIe [`NvmeIoQueue`] (zero-copy DMA `WRITE + FLUSH` in one doorbell ring) or
/// a [`VirtioBlk`] fallback.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum MetalBlockDevice {
    /// Pipelined PCIe NVMe namespace backed by a pre-allocated 4 KiB DMA ring.
    Nvme {
        /// Primary NVMe I/O queue pair.
        queue: NvmeIoQueue,
        /// Namespace geometry.
        namespace: NvmeNamespaceInfo,
        /// Base virtual address of `dma_pages` contiguous 4 KiB DMA pages.
        dma_virt: NonNull<u8>,
        /// Base physical address of `dma_pages` contiguous 4 KiB DMA pages.
        dma_phys: PhysAddr,
        /// Number of 4 KiB pages in the DMA ring.
        dma_pages: usize,
        /// Per-slot high-water dirty byte length (`0..=4096`) so small WAL
        /// frames skip redundant 4 KiB zero-fills while preserving full zero-padding.
        dma_dirty_len: Vec<u16>,
        /// Round-robin next DMA page slot.
        dma_slot: usize,
        /// Total I/O queues created on the NVMe controller.
        queue_count: usize,
        /// Human-readable hardware description.
        label: String,
    },
    /// VirtIO 1.x block device fallback.
    Virtio {
        /// Initialized VirtIO block driver.
        blk: VirtioBlk,
        /// Human-readable hardware description.
        label: String,
    },
}

// SAFETY: Each `MetalBlockDevice` exclusively owns its queue pair (`NvmeIoQueue`
// or `VirtioBlk`) and its DMA ring pages (and is `!Sync`), so moving a device
// to its dedicated worker core is safe.
unsafe impl Send for MetalBlockDevice {}

impl MetalBlockDevice {
    /// Wraps a detached per-core [`NvmeIoQueue`] (for example from
    /// [`MetalDevices::extra_nvme_queues`]) in its own lock-free
    /// [`MetalBlockDevice`] backed by `dma_pages` pre-zeroed 4 KiB DMA pages.
    pub fn from_nvme_queue<P: PageProvider>(
        queue: NvmeIoQueue,
        pages: &mut P,
        dma_pages: usize,
        label: String,
    ) -> Option<Self> {
        let dma_pages = dma_pages.max(1);
        let (dma_virt, dma_phys) = pages.alloc_pages(dma_pages)?;
        // SAFETY: Exclusively owned contiguous `dma_pages * 4 KiB` DMA ring.
        unsafe {
            ptr::write_bytes(dma_virt.as_ptr(), 0, dma_pages * PAGE_SIZE_4K as usize);
        }
        let namespace = queue.namespace();
        Some(Self::Nvme {
            queue,
            namespace,
            dma_virt,
            dma_phys,
            dma_pages,
            dma_dirty_len: alloc::vec![0u16; dma_pages],
            dma_slot: 0,
            queue_count: 1,
            label,
        })
    }

    /// Total capacity of the block volume in bytes.
    #[inline]
    pub const fn capacity_bytes(&self) -> u64 {
        match self {
            Self::Nvme { namespace, .. } => namespace.capacity_bytes(),
            Self::Virtio { blk, .. } => blk.capacity_bytes(),
        }
    }

    /// Total number of complete 4 KiB pages addressable on this volume.
    #[inline]
    pub const fn page_count(&self) -> u64 {
        self.capacity_bytes() / PAGE_SIZE_4K
    }

    /// Native logical block size in bytes (`512` or `4096`).
    #[inline]
    pub const fn block_size(&self) -> usize {
        match self {
            Self::Nvme { namespace, .. } => namespace.lba_size,
            Self::Virtio { .. } => crate::virtio::blk::SECTOR_SIZE,
        }
    }

    /// Human-readable hardware label (for example `"PCIe NVMe (GLOMMIO-WAL-0, 4q, QD=63, 4 MiB WAL)"`).
    #[inline]
    pub fn label(&self) -> &str {
        match self {
            Self::Nvme { label, .. } | Self::Virtio { label, .. } => label,
        }
    }

    /// Returns `true` if backed by PCIe NVMe.
    #[inline]
    pub const fn is_nvme(&self) -> bool {
        matches!(self, Self::Nvme { .. })
    }

    /// Returns the total NVMe queue count if backed by NVMe.
    #[inline]
    pub const fn nvme_queue_count(&self) -> Option<usize> {
        match self {
            Self::Nvme { queue_count, .. } => Some(*queue_count),
            Self::Virtio { .. } => None,
        }
    }

    /// Returns the NVMe queue's maximum in-flight depth if backed by NVMe.
    #[inline]
    pub const fn nvme_max_queue_depth(&self) -> Option<u16> {
        match self {
            Self::Nvme { queue, .. } => Some(queue.max_queue_depth()),
            Self::Virtio { .. } => None,
        }
    }

    /// Writes `data` (at most `4096` bytes, zero-padded to a full 4 KiB page)
    /// to 4 KiB page `page_index` and durably flushes the device.
    ///
    /// On NVMe, this pipelines `WRITE + FLUSH` in a single submission-queue
    /// doorbell write over a pre-allocated zero-copy DMA page.
    pub fn write_page_and_flush(
        &mut self,
        page_index: u64,
        data: &[u8],
    ) -> Result<(), MetalBlockError> {
        let page_bytes = PAGE_SIZE_4K as usize;
        if data.len() > page_bytes {
            return Err(MetalBlockError::InvalidSize);
        }
        if page_index >= self.page_count() {
            return Err(MetalBlockError::OutOfBounds);
        }

        match self {
            Self::Nvme {
                queue,
                namespace,
                dma_virt,
                dma_phys,
                dma_pages,
                dma_dirty_len,
                dma_slot,
                ..
            } => {
                let lbas_per_page = (page_bytes / namespace.lba_size) as u64;
                let start_lba = page_index
                    .checked_mul(lbas_per_page)
                    .ok_or(MetalBlockError::OutOfBounds)?;
                if start_lba
                    .checked_add(lbas_per_page)
                    .is_none_or(|end| end > namespace.lba_count)
                {
                    return Err(MetalBlockError::OutOfBounds);
                }

                let slot = *dma_slot % (*dma_pages).max(1);
                *dma_slot = (*dma_slot + 1) % (*dma_pages).max(1);
                let off = slot * page_bytes;
                let prev_dirty = usize::from(dma_dirty_len[slot]);
                // SAFETY: Exclusive 4 KiB DMA page slot inside `dma_virt`;
                // bytes `[prev_dirty..page_bytes]` are already zeroed.
                unsafe {
                    let dst = dma_virt.as_ptr().add(off);
                    ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                    if prev_dirty > data.len() {
                        ptr::write_bytes(dst.add(data.len()), 0, prev_dirty - data.len());
                    }
                }
                dma_dirty_len[slot] = data.len() as u16;
                let slot_phys = PhysAddr::new(dma_phys.as_u64() + off as u64);

                // Single-command NVMe FUA write commits straight to non-volatile
                // media without a trailing FLUSH round-trip.
                queue.write_page_dma_fua(start_lba, slot_phys, lbas_per_page as u16)?;
                Ok(())
            }
            Self::Virtio { blk, .. } => {
                let start_sector = page_index
                    .checked_mul(8)
                    .ok_or(MetalBlockError::OutOfBounds)?;
                let mut page = [0u8; 4096];
                page[..data.len()].copy_from_slice(data);
                blk.write_sectors(start_sector, &page)?;
                let _ = blk.flush();
                Ok(())
            }
        }
    }

    /// Writes a batch of `(page_index, payload)` entries (each payload at most
    /// 4096 bytes, zero-padded to a 4 KiB page) with group-commit pipelining
    /// and a single durable device flush per DMA ring batch (up to `QD=128`
    /// pages per single NVMe submission-queue doorbell ring).
    pub fn write_pages_and_flush(&mut self, pages: &[(u64, &[u8])]) -> Result<(), MetalBlockError> {
        if pages.is_empty() {
            return Ok(());
        }
        let page_bytes = PAGE_SIZE_4K as usize;
        let total_pages = self.page_count();
        for &(page_idx, data) in pages {
            if data.len() > page_bytes {
                return Err(MetalBlockError::InvalidSize);
            }
            if page_idx >= total_pages {
                return Err(MetalBlockError::OutOfBounds);
            }
        }

        match self {
            Self::Nvme {
                queue,
                namespace,
                dma_virt,
                dma_phys,
                dma_pages,
                dma_dirty_len,
                dma_slot,
                ..
            } => {
                let lbas_per_page = (page_bytes / namespace.lba_size) as u64;
                // Reserve 1 SQ slot for the trailing FLUSH command.
                let max_batch = (*dma_pages)
                    .min(usize::from(queue.max_queue_depth().saturating_sub(1)))
                    .max(1);

                for chunk in pages.chunks(max_batch) {
                    for (i, &(page_idx, data)) in chunk.iter().enumerate() {
                        let start_lba = page_idx
                            .checked_mul(lbas_per_page)
                            .ok_or(MetalBlockError::OutOfBounds)?;
                        if start_lba
                            .checked_add(lbas_per_page)
                            .is_none_or(|end| end > namespace.lba_count)
                        {
                            return Err(MetalBlockError::OutOfBounds);
                        }
                        let off = i * page_bytes;
                        let prev_dirty = usize::from(dma_dirty_len[i]);
                        // SAFETY: Exclusive 4 KiB DMA page slot `i < dma_pages`.
                        unsafe {
                            let dst = dma_virt.as_ptr().add(off);
                            ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                            if prev_dirty > data.len() {
                                ptr::write_bytes(dst.add(data.len()), 0, prev_dirty - data.len());
                            }
                        }
                        dma_dirty_len[i] = data.len() as u16;
                        let slot_phys = PhysAddr::new(dma_phys.as_u64() + off as u64);
                        queue.enqueue_write_page_dma(start_lba, slot_phys, lbas_per_page as u16)?;
                    }
                    queue.enqueue_flush()?;
                    let _ = queue.drain_all()?;
                }
                *dma_slot = 0;
                Ok(())
            }
            Self::Virtio { blk, .. } => {
                let mut page = [0u8; 4096];
                for &(page_idx, data) in pages {
                    let start_sector = page_idx
                        .checked_mul(8)
                        .ok_or(MetalBlockError::OutOfBounds)?;
                    page.fill(0);
                    page[..data.len()].copy_from_slice(data);
                    blk.write_sectors(start_sector, &page)?;
                }
                let _ = blk.flush();
                Ok(())
            }
        }
    }

    /// Writes `pages` using a rolling continuous NVMe Force Unit Access (`FUA`)
    /// pipeline that keeps up to `max_qd` (clamped to `dma_pages` and hardware
    /// queue depth) durable 4 KiB writes continuously in flight without draining
    /// the queue to empty between batches.
    pub fn write_pages_pipelined_fua(
        &mut self,
        pages: &[(u64, &[u8])],
        max_qd: usize,
    ) -> Result<(), MetalBlockError> {
        if pages.is_empty() {
            return Ok(());
        }
        let page_bytes = PAGE_SIZE_4K as usize;
        let total_pages = self.page_count();
        for &(page_idx, data) in pages {
            if data.len() > page_bytes {
                return Err(MetalBlockError::InvalidSize);
            }
            if page_idx >= total_pages {
                return Err(MetalBlockError::OutOfBounds);
            }
        }

        match self {
            Self::Nvme {
                queue,
                namespace,
                dma_virt,
                dma_phys,
                dma_pages,
                dma_dirty_len,
                dma_slot,
                ..
            } => {
                let lbas_per_page = (page_bytes / namespace.lba_size) as u64;
                let window = max_qd
                    .max(1)
                    .min(*dma_pages)
                    .min(usize::from(queue.max_queue_depth()))
                    .min(255)
                    .min(pages.len());

                let mut free_slots = [0u16; 256];
                for (i, slot) in free_slots.iter_mut().take(window).enumerate() {
                    *slot = i as u16;
                }
                let mut free_top = window;
                let mut slot_by_cid = [u16::MAX; 256];
                let mut comp_buf = [crate::nvme::NvmeCompletion {
                    cid: 0,
                    dw0: 0,
                    status_code: 0,
                }; 64];

                let mut next_idx = 0usize;
                let mut first_err: Option<MetalBlockError> = None;

                while next_idx < pages.len() || queue.in_flight() > 0 {
                    while next_idx < pages.len() && free_top > 0 && first_err.is_none() {
                        free_top -= 1;
                        let slot = usize::from(free_slots[free_top]);
                        let (page_idx, data) = pages[next_idx];
                        let start_lba = page_idx
                            .checked_mul(lbas_per_page)
                            .ok_or(MetalBlockError::OutOfBounds)?;
                        if start_lba
                            .checked_add(lbas_per_page)
                            .is_none_or(|end| end > namespace.lba_count)
                        {
                            first_err = Some(MetalBlockError::OutOfBounds);
                            free_slots[free_top] = slot as u16;
                            free_top += 1;
                            next_idx = pages.len();
                            break;
                        }
                        let off = slot * page_bytes;
                        let prev_dirty = usize::from(dma_dirty_len[slot]);
                        // SAFETY: Exclusive 4 KiB DMA slot `slot < dma_pages`.
                        unsafe {
                            let dst = dma_virt.as_ptr().add(off);
                            ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
                            if prev_dirty > data.len() {
                                ptr::write_bytes(dst.add(data.len()), 0, prev_dirty - data.len());
                            }
                        }
                        dma_dirty_len[slot] = data.len() as u16;
                        let slot_phys = PhysAddr::new(dma_phys.as_u64() + off as u64);
                        match queue.enqueue_write_page_dma_fua(
                            start_lba,
                            slot_phys,
                            lbas_per_page as u16,
                        ) {
                            Ok(cid) => {
                                slot_by_cid[usize::from(cid & 0xFF)] = slot as u16;
                                next_idx += 1;
                            }
                            Err(e) => {
                                first_err = Some(MetalBlockError::Nvme(e));
                                free_slots[free_top] = slot as u16;
                                free_top += 1;
                                next_idx = pages.len();
                                break;
                            }
                        }
                    }

                    queue.submit_queued();
                    if queue.in_flight() == 0 {
                        break;
                    }
                    let n = queue.wait_completions(&mut comp_buf)?;
                    for c in &comp_buf[..n] {
                        let key = usize::from(c.cid & 0xFF);
                        let slot = slot_by_cid[key];
                        slot_by_cid[key] = u16::MAX;
                        if slot != u16::MAX {
                            free_slots[free_top] = slot;
                            free_top += 1;
                        }
                        if first_err.is_none()
                            && let Err(e) = c.into_result()
                        {
                            first_err = Some(MetalBlockError::Nvme(e));
                            next_idx = pages.len();
                        }
                    }
                }
                *dma_slot = 0;
                if let Some(err) = first_err {
                    return Err(err);
                }
                Ok(())
            }
            Self::Virtio { .. } => self.write_pages_and_flush(pages),
        }
    }

    /// Reads 4 KiB page `page_index` into `out`.
    pub fn read_page(
        &mut self,
        page_index: u64,
        out: &mut [u8; 4096],
    ) -> Result<(), MetalBlockError> {
        let page_bytes = PAGE_SIZE_4K as usize;
        if page_index >= self.page_count() {
            return Err(MetalBlockError::OutOfBounds);
        }

        match self {
            Self::Nvme {
                queue,
                namespace,
                dma_virt,
                dma_phys,
                dma_pages,
                dma_dirty_len,
                dma_slot,
                ..
            } => {
                let lbas_per_page = (page_bytes / namespace.lba_size) as u64;
                let start_lba = page_index
                    .checked_mul(lbas_per_page)
                    .ok_or(MetalBlockError::OutOfBounds)?;
                if start_lba
                    .checked_add(lbas_per_page)
                    .is_none_or(|end| end > namespace.lba_count)
                {
                    return Err(MetalBlockError::OutOfBounds);
                }

                let slot = *dma_slot % (*dma_pages).max(1);
                *dma_slot = (*dma_slot + 1) % (*dma_pages).max(1);
                dma_dirty_len[slot] = page_bytes as u16;
                let off = slot * page_bytes;
                let slot_phys = PhysAddr::new(dma_phys.as_u64() + off as u64);
                queue.read_page_dma(start_lba, slot_phys, lbas_per_page as u16)?;
                // SAFETY: Controller wrote `page_bytes` into our exclusive DMA page slot.
                unsafe {
                    ptr::copy_nonoverlapping(
                        dma_virt.as_ptr().add(off),
                        out.as_mut_ptr(),
                        page_bytes,
                    );
                }
                Ok(())
            }
            Self::Virtio { blk, .. } => {
                let start_sector = page_index
                    .checked_mul(8)
                    .ok_or(MetalBlockError::OutOfBounds)?;
                blk.read_sectors(start_sector, out)?;
                Ok(())
            }
        }
    }
}

/// Configuration for [`MetalDevices::probe`] and [`MetalDevices::probe_with_policy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeConfig {
    /// Optional PCIe MSI-X route wired to the discovered NIC's RX queue (used by
    /// legacy [`MetalDevices::probe`]; superseded by `IoTopologyPolicy` in
    /// [`MetalDevices::probe_with_policy`]).
    pub net_msix: Option<MsixRoute>,
    /// Desired per-core NVMe I/O queue count (clamped to `>= 1`).
    pub nvme_queues: u16,
    /// Minimum block volume capacity (bytes) eligible for claiming. Defaults to `4096`.
    pub min_block_bytes: u64,
    /// Optional maximum block volume capacity (bytes) eligible for claiming.
    /// Defaults to `Some(32 MiB)` so OS/UEFI boot disks (64 MiB+ / EBS root)
    /// are never accidentally overwritten as scratch/WAL disks.
    pub max_block_bytes: Option<u64>,
    /// Number of 4 KiB DMA pages reserved for NVMe page I/O. Defaults to `4`.
    pub nvme_dma_pages: usize,
    /// Initial entropy seed mixed with VirtIO-RNG and NIC MAC (for example `boot_tsc`).
    pub initial_seed: u64,
    /// Core-count threshold at which [`IoTopologyPolicy::Auto`] switches a
    /// single-queue NIC to [`crate::topology::ResolvedIoMode::SingleQueueDedicatedIo`].
    /// Defaults to [`DEFAULT_DEDICATED_IO_CORE_THRESHOLD`] (`8`).
    pub dedicated_io_core_threshold: usize,
    /// Optional Intel `i6300esb` hardware watchdog heartbeat timeout in seconds.
    /// When `Some(secs)` and an `8086:25AB` device is present, the watchdog is
    /// automatically armed during probe. Defaults to `None`.
    pub watchdog_heartbeat_secs: Option<u32>,
    /// When `true` (default), requests at least 2 NVMe I/O queues when NVMe is
    /// discovered and reserves one secondary queue + 4 KiB DMA page as a
    /// zero-allocation, lock-free [`NvmeCrashSink`] on the final block page.
    pub reserve_crash_nvme_queue: bool,
    /// When `true` (default), NVMe namespaces larger than `max_block_bytes`
    /// (such as AWS EC2 local NVMe Instance Store volumes) are also eligible
    /// if inspecting Page 0 confirms no GPT or MBR partition table is present.
    pub allow_unpartitioned_nvme: bool,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        Self {
            net_msix: None,
            nvme_queues: 1,
            min_block_bytes: PAGE_SIZE_4K,
            max_block_bytes: Some(DEFAULT_MAX_SCRATCH_BLOCK_BYTES),
            nvme_dma_pages: DEFAULT_NVME_DMA_PAGES,
            initial_seed: 0x474C_4F4D_4D49_4F31,
            dedicated_io_core_threshold: DEFAULT_DEDICATED_IO_CORE_THRESHOLD,
            watchdog_heartbeat_secs: None,
            reserve_crash_nvme_queue: true,
            allow_unpartitioned_nvme: true,
        }
    }
}

impl ProbeConfig {
    /// Configures the optional MSI-X route for the discovered NIC.
    #[inline]
    pub const fn with_net_msix(mut self, route: MsixRoute) -> Self {
        self.net_msix = Some(route);
        self
    }

    /// Sets the desired number of NVMe I/O queues (typically `online_cores`).
    #[inline]
    pub const fn with_nvme_queues(mut self, queues: u16) -> Self {
        self.nvme_queues = if queues == 0 { 1 } else { queues };
        self
    }

    /// Sets the maximum capacity (bytes) eligible for automatic block claiming.
    #[inline]
    pub const fn with_max_block_bytes(mut self, max_bytes: Option<u64>) -> Self {
        self.max_block_bytes = max_bytes;
        self
    }

    /// Sets the initial entropy seed mixed with VirtIO-RNG and MAC address.
    #[inline]
    pub const fn with_initial_seed(mut self, seed: u64) -> Self {
        self.initial_seed = seed;
        self
    }

    /// Overrides the core-count threshold at which [`IoTopologyPolicy::Auto`]
    /// dedicates Core 0 exclusively to single-queue I/O (default `8`).
    #[inline]
    pub const fn with_dedicated_io_core_threshold(mut self, threshold: usize) -> Self {
        self.dedicated_io_core_threshold = if threshold < 2 { 2 } else { threshold };
        self
    }

    /// Enables automatic Intel `i6300esb` hardware watchdog discovery and arming
    /// with a two-stage reset timeout of `secs` (`1..=2046`).
    #[inline]
    pub const fn with_watchdog_heartbeat_secs(mut self, secs: u32) -> Self {
        self.watchdog_heartbeat_secs = Some(secs);
        self
    }

    /// Controls whether an extra NVMe queue is reserved as a dedicated lock-free
    /// [`NvmeCrashSink`] (defaults to `true`).
    #[inline]
    pub const fn with_reserve_crash_nvme_queue(mut self, reserve: bool) -> Self {
        self.reserve_crash_nvme_queue = reserve;
        self
    }

    /// Controls whether NVMe namespaces larger than `max_block_bytes` may be
    /// claimed after verifying Page 0 has no GPT/MBR partition table (default `true`).
    #[inline]
    pub const fn with_allow_unpartitioned_nvme(mut self, allow: bool) -> Self {
        self.allow_unpartitioned_nvme = allow;
        self
    }

    #[inline]
    fn accepts_block_capacity(&self, bytes: u64) -> bool {
        bytes >= self.min_block_bytes && self.max_block_bytes.is_none_or(|max| bytes <= max)
    }
}

/// Discovered and initialized bare-metal PCIe devices returned by
/// [`MetalDevices::probe`] and [`MetalDevices::probe_with_policy`].
#[derive(Debug)]
pub struct MetalDevices {
    /// Auto-selected primary NIC (Queue 0; AWS ENA preferred over VirtIO-Net).
    pub nic: Option<MetalNic>,
    /// Additional per-core NIC RX/TX queue pairs (`1..net_queue_count`) initialized
    /// when multi-queue RSS (`MultiQueuePerCore` or `PollMode`) is active.
    pub extra_nics: Vec<MetalNic>,
    /// Active resolved I/O topology, MSI-X affinity plan, and compute-core layout.
    pub topology: IoTopologyPlan,
    /// Auto-selected scratch/WAL block volume (PCIe NVMe preferred over VirtIO-Blk).
    pub block: Option<MetalBlockDevice>,
    /// Additional lock-free NVMe I/O queues created beyond the primary queue in `block`.
    pub extra_nvme_queues: Vec<NvmeIoQueue>,
    /// Optional dedicated zero-allocation NVMe crash-dump writer reserved on the
    /// final 4 KiB page (`page_count - 1`) of `block`.
    pub crash_sink: Option<NvmeCrashSink>,
    /// Optional armed Intel `i6300esb` PCIe hardware watchdog timer.
    pub watchdog: Option<I6300esbWatchdog>,
    /// Combined entropy seed derived from `initial_seed`, optional VirtIO-RNG,
    /// and the discovered NIC's MAC address.
    pub rng_entropy: u64,
    /// `true` if hardware entropy was mixed in from a `VirtioRng` device.
    pub rng_hardware_seeded: bool,
    /// AWS ENA TX placement mode (`LlqBar2` or `HostMemory`) if an ENA NIC was claimed.
    pub ena_tx_placement: Option<EnaTxPlacement>,
    /// `true` if AWS ENA multi-queue hardware RSS indirection was configured.
    pub ena_rss_configured: bool,
}

impl MetalDevices {
    /// Priority-ordered PCIe probe initializing:
    ///
    /// 1. Network: AWS Nitro [`EnaDevice`] first, falling back to [`VirtioNet`],
    ///    with optional MSI-X routing (`cfg.net_msix`).
    /// 2. Entropy: [`VirtioRng`] hardware bytes mixed into `rng_entropy`.
    /// 3. Storage: PCIe [`NvmeController`] first, falling back to [`VirtioBlk`],
    ///    claiming only volumes matching `cfg.min_block_bytes..=cfg.max_block_bytes`.
    ///
    /// For automated multi-queue RSS vs Core 0 IRQ isolation, prefer
    /// [`Self::probe_with_policy`].
    ///
    /// # Safety
    ///
    /// Every enumerated PCIe device's memory BARs must be mapped readable and
    /// writable as uncacheable MMIO via `direct_map` (for example after
    /// passing [`collect_pci_mmio_ranges`] to hardened page-table setup), and
    /// if `cfg.net_msix` is `Some`, a valid IDT handler must be installed for
    /// its CPU vector.
    pub unsafe fn probe<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        devices: &[PciDeviceInfo],
        direct_map: DirectMapOffset,
        pages: &mut P,
        cfg: ProbeConfig,
    ) -> Self {
        let mut rng_entropy = cfg.initial_seed ^ 0x474C_4F4D_4D49_4F31;
        // SAFETY: Caller guarantees mapped MMIO BARs.
        let rng_hardware_seeded =
            unsafe { Self::probe_rng(access, devices, direct_map, pages, &mut rng_entropy) };
        let mut ena_tx_placement = None;
        let mut ena_rss_configured = false;

        // Pass 2: Single-queue network interface (prefer AWS ENA over VirtIO-Net).
        let nic: Option<MetalNic> = {
            let routes_buf;
            let routes: &[MsixRoute] = match cfg.net_msix {
                Some(r) => {
                    routes_buf = [r];
                    &routes_buf
                }
                None => &[],
            };
            // SAFETY: Caller guarantees mapped MMIO BARs and valid MSI-X vector.
            let (primary, _extra) = unsafe {
                Self::probe_nic_queues(
                    access,
                    devices,
                    direct_map,
                    pages,
                    1,
                    routes,
                    &mut rng_entropy,
                    &mut ena_tx_placement,
                    &mut ena_rss_configured,
                )
            };
            primary
        };

        // Pass 3: Block storage (prefer PCIe NVMe over VirtIO-Blk, respecting capacity filter).
        // SAFETY: Caller guarantees mapped MMIO BARs.
        let (block, extra_nvme_queues, crash_sink) =
            unsafe { Self::probe_block(access, devices, direct_map, pages, cfg, cfg.nvme_queues) };

        // Pass 4: Optional Intel `i6300esb` hardware watchdog timer.
        // SAFETY: Caller guarantees mapped MMIO BARs.
        let watchdog = unsafe { Self::probe_watchdog(access, devices, direct_map, cfg) };

        Self {
            nic,
            extra_nics: Vec::new(),
            topology: IoTopologyPlan::legacy_single_queue(cfg.net_msix, cfg.nvme_queues),
            block,
            extra_nvme_queues,
            crash_sink,
            watchdog,
            rng_entropy,
            rng_hardware_seeded,
            ena_tx_placement,
            ena_rss_configured,
        }
    }

    /// Policy-driven PCIe auto-discovery combining hardware capability probing
    /// ([`HardwareIoCaps`]), automated topology resolution ([`resolve_io_topology`]),
    /// multi-queue RSS / single-queue IRQ-isolated NIC initialization, VirtIO-RNG
    /// entropy mixing, and per-core NVMe / VirtIO-Blk discovery.
    ///
    /// Pass `apic_ids` from `MetalKernel::apic_ids()` and `slot_to_vector` from
    /// `glommio_metal_runtime::device_irq_vector` to automatically select:
    ///
    /// - `mq-per-core` on multi-core machines with a multi-queue RSS NIC (AWS
    ///   Nitro ENA or VirtIO-Net `mq=on`) and `>= 2` usable MSI-X vectors;
    /// - `sq-dedicated-io` on `>= cfg.dedicated_io_core_threshold` (default `8`)
    ///   cores with a single-queue NIC, isolating NIC IRQs to Core 0 and keeping
    ///   Cores `1..N-1` 100% IRQ-free;
    /// - `sq-shared-bsp` on smaller (`1..7` core) single-queue machines.
    ///
    /// # Safety
    ///
    /// Every enumerated PCIe device's memory BARs must be mapped readable and
    /// writable as uncacheable MMIO via `direct_map`, and valid IDT stubs must
    /// be installed for every CPU vector returned by `slot_to_vector`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn probe_with_policy<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        devices: &[PciDeviceInfo],
        direct_map: DirectMapOffset,
        pages: &mut P,
        cfg: ProbeConfig,
        policy: IoTopologyPolicy,
        apic_ids: &[u32],
        slot_to_vector: impl Fn(u8) -> Option<u8>,
    ) -> Self {
        let mut caps = HardwareIoCaps::new(if apic_ids.is_empty() {
            alloc::vec![0]
        } else {
            apic_ids.to_vec()
        });
        caps.dedicated_io_core_threshold = cfg.dedicated_io_core_threshold;
        caps.nvme_present = devices.iter().any(NvmeController::matches);

        if let Some(ena_dev) = devices.iter().find(|d| EnaDevice::matches(d)) {
            caps.nic_is_ena = true;
            caps.nic_msix_vectors = find_msix_cap(access, ena_dev.addr).map_or(0, |c| c.table_size);
            let usable = caps.usable_nic_msix_vectors();
            // ENA's exact queue ceiling is queried via Admin `FEAT_MAX_QUEUES_NUM`
            // during init; advertise the MSI-X / core upper bound here and reconcile
            // with hardware after `EnaDevice::init_multi_queue`.
            caps.nic_max_queues = if usable >= 2 {
                usable
            } else {
                caps.online_cores().clamp(1, MAX_IO_TOPOLOGY_QUEUES) as u16
            };
        } else if let Some(vnet_dev) = devices.iter().find(|d| VirtioNet::matches(d)) {
            caps.nic_is_ena = false;
            caps.nic_msix_vectors =
                find_msix_cap(access, vnet_dev.addr).map_or(0, |c| c.table_size);
            // SAFETY: Caller guarantees mapped MMIO BARs.
            caps.nic_max_queues =
                unsafe { VirtioNet::probe_max_queues(access, vnet_dev, direct_map) };
        }

        let mut plan = resolve_io_topology(policy, &caps, &slot_to_vector);

        let mut rng_entropy = cfg.initial_seed ^ 0x474C_4F4D_4D49_4F31;
        // SAFETY: Caller guarantees mapped MMIO BARs.
        let rng_hardware_seeded =
            unsafe { Self::probe_rng(access, devices, direct_map, pages, &mut rng_entropy) };
        let mut ena_tx_placement = None;
        let mut ena_rss_configured = false;

        let (nic, extra_nics) = {
            // SAFETY: Caller guarantees mapped MMIO BARs and valid IDT stubs for `slot_to_vector`.
            let (primary, extra) = unsafe {
                Self::probe_nic_queues(
                    access,
                    devices,
                    direct_map,
                    pages,
                    plan.net_queue_count,
                    &plan.net_msix_routes,
                    &mut rng_entropy,
                    &mut ena_tx_placement,
                    &mut ena_rss_configured,
                )
            };
            if let Some(ref primary_nic) = primary {
                let actual_queues = (1 + extra.len()) as u16;
                if actual_queues < plan.net_queue_count {
                    caps.nic_max_queues = actual_queues;
                    plan = resolve_io_topology(policy, &caps, &slot_to_vector);
                }
                if !primary_nic.msix_enabled() {
                    plan.net_msix_routes.clear();
                }
            }
            (primary, extra)
        };

        // SAFETY: Caller guarantees mapped MMIO BARs.
        let (block, extra_nvme_queues, crash_sink) = unsafe {
            Self::probe_block(
                access,
                devices,
                direct_map,
                pages,
                cfg,
                plan.nvme_queue_count,
            )
        };

        // SAFETY: Caller guarantees mapped MMIO BARs.
        let watchdog = unsafe { Self::probe_watchdog(access, devices, direct_map, cfg) };

        Self {
            nic,
            extra_nics,
            topology: plan,
            block,
            extra_nvme_queues,
            crash_sink,
            watchdog,
            rng_entropy,
            rng_hardware_seeded,
            ena_tx_placement,
            ena_rss_configured,
        }
    }

    unsafe fn probe_rng<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        devices: &[PciDeviceInfo],
        direct_map: DirectMapOffset,
        pages: &mut P,
        rng_entropy: &mut u64,
    ) -> bool {
        let mut seeded = false;
        for dev in devices {
            if VirtioRng::matches(dev) {
                // SAFETY: Caller guarantees mapped MMIO BARs.
                if let Ok(mut rng) = unsafe { VirtioRng::init(access, dev, direct_map, pages) } {
                    let mut bytes = [0u8; 8];
                    if rng.fill_bytes(&mut bytes).is_ok() {
                        *rng_entropy ^= u64::from_le_bytes(bytes);
                        seeded = true;
                    }
                }
            }
        }
        seeded
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn probe_nic_queues<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        devices: &[PciDeviceInfo],
        direct_map: DirectMapOffset,
        pages: &mut P,
        desired_queues: u16,
        msix_routes: &[MsixRoute],
        rng_entropy: &mut u64,
        ena_tx_placement: &mut Option<EnaTxPlacement>,
        ena_rss_configured: &mut bool,
    ) -> (Option<MetalNic>, Vec<MetalNic>) {
        for dev in devices {
            if EnaDevice::matches(dev) {
                // SAFETY: Caller guarantees mapped MMIO BARs and valid MSI-X vectors.
                if let Ok((ena, extra_pairs)) = unsafe {
                    EnaDevice::init_multi_queue(
                        access,
                        dev,
                        direct_map,
                        pages,
                        desired_queues,
                        msix_routes,
                    )
                } {
                    *ena_tx_placement = Some(ena.tx_placement());
                    *ena_rss_configured = ena.rss_configured();
                    let mac = ena.mac_address();
                    *rng_entropy ^= u64::from_le_bytes([
                        mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], 0x5A, 0xA5,
                    ]);
                    let extra = extra_pairs.into_iter().map(MetalNic::EnaQueue).collect();
                    return (Some(MetalNic::Ena(ena)), extra);
                }
            }
        }
        for dev in devices {
            if VirtioNet::matches(dev) {
                // SAFETY: Caller guarantees mapped MMIO BARs and valid MSI-X vectors.
                if let Ok(mut queues) = unsafe {
                    VirtioNet::init_multi_queue(
                        access,
                        dev,
                        direct_map,
                        pages,
                        desired_queues,
                        msix_routes,
                    )
                } && !queues.is_empty()
                {
                    let primary = queues.remove(0);
                    let mac = primary.mac_address();
                    *rng_entropy ^= u64::from_le_bytes([
                        mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], 0x5A, 0xA5,
                    ]);
                    let extra = queues.into_iter().map(MetalNic::Virtio).collect();
                    return (Some(MetalNic::Virtio(primary)), extra);
                }
            }
        }
        (None, Vec::new())
    }

    unsafe fn probe_watchdog<A: PciConfigAccess>(
        access: &A,
        devices: &[PciDeviceInfo],
        direct_map: DirectMapOffset,
        cfg: ProbeConfig,
    ) -> Option<I6300esbWatchdog> {
        let secs = cfg.watchdog_heartbeat_secs?;
        for dev in devices {
            if I6300esbWatchdog::matches(dev) {
                // SAFETY: Caller guarantees mapped BAR 0 MMIO.
                if let Ok(wdt) = unsafe { I6300esbWatchdog::init(access, dev, direct_map, secs) } {
                    return Some(wdt);
                }
            }
        }
        None
    }

    unsafe fn probe_block<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        devices: &[PciDeviceInfo],
        direct_map: DirectMapOffset,
        pages: &mut P,
        cfg: ProbeConfig,
        desired_nvme_queues: u16,
    ) -> (
        Option<MetalBlockDevice>,
        Vec<NvmeIoQueue>,
        Option<NvmeCrashSink>,
    ) {
        let mut block: Option<MetalBlockDevice> = None;
        let mut extra_nvme_queues: Vec<NvmeIoQueue> = Vec::new();
        let mut crash_sink: Option<NvmeCrashSink> = None;
        let desired_queues = if cfg.reserve_crash_nvme_queue {
            desired_nvme_queues.max(1).saturating_add(1)
        } else {
            desired_nvme_queues.max(1)
        };
        let dma_pages = cfg.nvme_dma_pages.max(1);

        for dev in devices {
            if NvmeController::matches(dev) && block.is_none() {
                // SAFETY: Caller guarantees mapped MMIO BAR 0.
                if let Ok(mut ctrl) =
                    unsafe { NvmeController::init(access, dev, direct_map, pages, desired_queues) }
                {
                    let ns = ctrl.namespace();
                    let lba_ok =
                        ns.lba_size > 0 && (PAGE_SIZE_4K as usize).is_multiple_of(ns.lba_size);
                    let size_ok = cfg.accepts_block_capacity(ns.capacity_bytes());
                    let check_raw_nvme = !size_ok
                        && cfg.allow_unpartitioned_nvme
                        && ns.capacity_bytes() >= cfg.min_block_bytes;
                    if lba_ok && (size_ok || check_raw_nvme) {
                        let mut qs = ctrl.take_io_queues();
                        let queue_count = qs.len();
                        let mut raw_safe = size_ok;
                        if check_raw_nvme
                            && let Some(probe_q) = qs.last_mut()
                            && let Some((probe_virt, probe_phys)) = pages.alloc_pages(1)
                        {
                            let lbas_per_page = (PAGE_SIZE_4K as usize / ns.lba_size) as u16;
                            if probe_q.read_page_dma(0, probe_phys, lbas_per_page).is_ok() {
                                let mut page0 = [0u8; 4096];
                                // SAFETY: NVMe controller DMA-wrote 4 KiB into `probe_virt`.
                                unsafe {
                                    ptr::copy_nonoverlapping(
                                        probe_virt.as_ptr(),
                                        page0.as_mut_ptr(),
                                        4096,
                                    );
                                }
                                raw_safe = is_unpartitioned_or_wal_page0(&page0);
                            }
                        }
                        if raw_safe
                            && let Some(primary) = qs.pop()
                            && let Some((dma_virt, dma_phys)) = pages.alloc_pages(dma_pages)
                        {
                            // Zero the DMA ring once at init so `dma_dirty_len` starts at 0.
                            // SAFETY: Exclusively owned contiguous `dma_pages * 4 KiB` DMA buffer.
                            unsafe {
                                ptr::write_bytes(
                                    dma_virt.as_ptr(),
                                    0,
                                    dma_pages * PAGE_SIZE_4K as usize,
                                );
                            }
                            if cfg.reserve_crash_nvme_queue
                                && let Some(crash_q) = qs.pop()
                                && let Some((crash_virt, crash_phys)) = pages.alloc_pages(1)
                            {
                                // SAFETY: Exclusively owned 4 KiB DMA page for `NvmeCrashSink`.
                                crash_sink = unsafe {
                                    NvmeCrashSink::new(crash_q, ns, crash_virt, crash_phys)
                                };
                            }
                            let label = format!(
                                "PCIe NVMe ({}, {}q, QD={}, {} MiB WAL)",
                                ctrl.serial_str(),
                                queue_count,
                                primary.max_queue_depth(),
                                (ns.capacity_bytes() / (1024 * 1024)).max(1)
                            );
                            extra_nvme_queues = qs;
                            block = Some(MetalBlockDevice::Nvme {
                                queue: primary,
                                namespace: ns,
                                dma_virt,
                                dma_phys,
                                dma_pages,
                                dma_dirty_len: alloc::vec![0u16; dma_pages],
                                dma_slot: 0,
                                queue_count,
                                label,
                            });
                        }
                    }
                }
            }
        }

        if block.is_none() {
            for dev in devices {
                if VirtioBlk::matches(dev) && block.is_none() {
                    // SAFETY: Caller guarantees mapped MMIO BARs.
                    if let Ok(blk) = unsafe { VirtioBlk::init(access, dev, direct_map, pages) }
                        && cfg.accepts_block_capacity(blk.capacity_bytes())
                    {
                        let label = format!(
                            "virtio-blk ({} MiB WAL)",
                            (blk.capacity_bytes() / (1024 * 1024)).max(1)
                        );
                        block = Some(MetalBlockDevice::Virtio { blk, label });
                    }
                }
            }
        }

        (block, extra_nvme_queues, crash_sink)
    }
}
