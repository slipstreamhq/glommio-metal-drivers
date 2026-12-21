//! VirtIO 1.x Block Device driver (`virtio-blk`).

use core::ptr::{self, NonNull};

use glommio_metal_hal::{
    addr::{DirectMapOffset, PAGE_SIZE_4K, PhysAddr},
    slab::PageProvider,
};

use crate::{
    pci::{PciConfigAccess, PciDeviceInfo, VIRTIO_PCI_VENDOR_ID},
    virtio::{
        VirtioError, VirtioPciTransport,
        queue::{DescBuf, SplitVirtqueue},
    },
};

/// Standard VirtIO block sector size (`512` bytes).
pub const SECTOR_SIZE: usize = 512;

/// PCI device ID for modern VirtIO 1.0+ block device.
pub const VIRTIO_BLK_DEVICE_ID_MODERN: u16 = 0x1042;
/// PCI device ID for transitional VirtIO block device.
pub const VIRTIO_BLK_DEVICE_ID_TRANSITIONAL: u16 = 0x1001;

const VIRTIO_BLK_F_FLUSH: u64 = 1 << 9;

const VIRTIO_BLK_T_IN: u32 = 0;
const VIRTIO_BLK_T_OUT: u32 = 1;
const VIRTIO_BLK_T_FLUSH: u32 = 4;

const VIRTIO_BLK_S_OK: u8 = 0;

/// Maximum bytes transferred per single DMA bounce request (`4096` = 8 sectors).
const BOUNCE_DATA_BYTES: usize = PAGE_SIZE_4K as usize;

#[repr(C)]
struct VirtioBlkReqHeader {
    req_type: u32,
    reserved: u32,
    sector: u64,
}

/// Pure-Rust VirtIO 1.x block device driver using a dedicated DMA bounce page
/// pair (`1 page` header+status + `1 page` 4 KiB data buffer).
#[derive(Debug)]
pub struct VirtioBlk {
    queue: SplitVirtqueue,
    capacity_sectors: u64,
    supports_flush: bool,
    /// Page 0: `[0..16]` = `VirtioBlkReqHeader`, `[64]` = status byte.
    meta_virt: NonNull<u8>,
    meta_phys: PhysAddr,
    /// Page 1: 4 KiB DMA data bounce buffer.
    data_virt: NonNull<u8>,
    data_phys: PhysAddr,
}

// SAFETY: `VirtioBlk` exclusively owns its virtqueue rings and DMA bounce
// pages (and is `!Sync`), so transferring ownership to a dedicated worker core
// is safe.
unsafe impl Send for VirtioBlk {}

impl VirtioBlk {
    /// Returns `true` if `dev` is a VirtIO block PCI device (modern or transitional).
    #[inline]
    pub const fn matches(dev: &PciDeviceInfo) -> bool {
        dev.vendor_id == VIRTIO_PCI_VENDOR_ID
            && (dev.device_id == VIRTIO_BLK_DEVICE_ID_MODERN
                || dev.device_id == VIRTIO_BLK_DEVICE_ID_TRANSITIONAL)
    }

    /// Initializes a [`VirtioBlk`] device on `dev` using DMA pages from `pages`.
    ///
    /// # Safety
    ///
    /// `dev`'s memory BARs must be mapped writable as uncacheable MMIO via
    /// `direct_map`.
    pub unsafe fn init<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        dev: &PciDeviceInfo,
        direct_map: DirectMapOffset,
        pages: &mut P,
    ) -> Result<Self, VirtioError> {
        if !Self::matches(dev) {
            return Err(VirtioError::NotModernVirtio);
        }
        // SAFETY: Caller guarantees mapped MMIO BARs.
        let transport = unsafe { VirtioPciTransport::from_pci(access, dev, direct_map)? };
        let negotiated = transport.begin_init(VIRTIO_BLK_F_FLUSH)?;
        let supports_flush = (negotiated & VIRTIO_BLK_F_FLUSH) != 0;
        let capacity_sectors = transport
            .read_device_cfg_u64(0)
            .ok_or(VirtioError::MissingCapability)?;

        let queue = SplitVirtqueue::new(&transport, 0, pages)?;

        let (meta_virt, meta_phys) = pages.alloc_pages(1).ok_or(VirtioError::OutOfMemory)?;
        let (data_virt, data_phys) = pages.alloc_pages(1).ok_or(VirtioError::OutOfMemory)?;
        // SAFETY: Freshly allocated exclusive 4 KiB pages.
        unsafe {
            ptr::write_bytes(meta_virt.as_ptr(), 0, PAGE_SIZE_4K as usize);
            ptr::write_bytes(data_virt.as_ptr(), 0, PAGE_SIZE_4K as usize);
        }

        transport.finish_init();

        Ok(Self {
            queue,
            capacity_sectors,
            supports_flush,
            meta_virt,
            meta_phys,
            data_virt,
            data_phys,
        })
    }

    /// Total capacity of the block device in 512-byte sectors.
    #[inline]
    pub const fn capacity_sectors(&self) -> u64 {
        self.capacity_sectors
    }

    /// Total capacity of the block device in bytes.
    #[inline]
    pub const fn capacity_bytes(&self) -> u64 {
        self.capacity_sectors.saturating_mul(SECTOR_SIZE as u64)
    }

    /// Whether the device negotiated `VIRTIO_BLK_F_FLUSH`.
    #[inline]
    pub const fn supports_flush(&self) -> bool {
        self.supports_flush
    }

    fn execute_chunk(
        &mut self,
        req_type: u32,
        sector: u64,
        data_len: usize,
        device_writable: bool,
    ) -> Result<(), VirtioError> {
        let hdr = VirtioBlkReqHeader {
            req_type,
            reserved: 0,
            sector,
        };
        let status_off = 64usize;
        // SAFETY: `meta_virt` is an exclusively owned 4 KiB DMA page.
        unsafe {
            ptr::write_volatile(self.meta_virt.as_ptr().cast::<VirtioBlkReqHeader>(), hdr);
            ptr::write_volatile(self.meta_virt.as_ptr().add(status_off), 0xFFu8);
        }

        let status_phys = PhysAddr::new(self.meta_phys.as_u64() + status_off as u64);
        let head = if data_len > 0 {
            self.queue.push_chain(&[
                DescBuf {
                    phys: self.meta_phys,
                    len: core::mem::size_of::<VirtioBlkReqHeader>() as u32,
                    device_writable: false,
                },
                DescBuf {
                    phys: self.data_phys,
                    len: data_len as u32,
                    device_writable,
                },
                DescBuf {
                    phys: status_phys,
                    len: 1,
                    device_writable: true,
                },
            ])?
        } else {
            self.queue.push_chain(&[
                DescBuf {
                    phys: self.meta_phys,
                    len: core::mem::size_of::<VirtioBlkReqHeader>() as u32,
                    device_writable: false,
                },
                DescBuf {
                    phys: status_phys,
                    len: 1,
                    device_writable: true,
                },
            ])?
        };
        self.queue.notify();

        loop {
            if let Some((done_id, _)) = self.queue.pop_used() {
                debug_assert_eq!(done_id, head);
                break;
            }
            core::hint::spin_loop();
        }

        // SAFETY: Device completed request and Acquire fence ran in `pop_used`.
        let status = unsafe { ptr::read_volatile(self.meta_virt.as_ptr().add(status_off)) };
        if status == VIRTIO_BLK_S_OK {
            Ok(())
        } else {
            Err(VirtioError::IoError(status))
        }
    }

    /// Reads `buf.len()` bytes (must be a non-zero multiple of `512`) starting
    /// at 512-byte sector `start_sector`.
    pub fn read_sectors(&mut self, start_sector: u64, buf: &mut [u8]) -> Result<(), VirtioError> {
        if buf.is_empty() || !buf.len().is_multiple_of(SECTOR_SIZE) {
            return Err(VirtioError::InvalidRequest);
        }
        let sectors = (buf.len() / SECTOR_SIZE) as u64;
        if start_sector.saturating_add(sectors) > self.capacity_sectors {
            return Err(VirtioError::InvalidRequest);
        }

        let mut offset = 0usize;
        let mut cur_sector = start_sector;
        while offset < buf.len() {
            let chunk_len = (buf.len() - offset).min(BOUNCE_DATA_BYTES);
            self.execute_chunk(VIRTIO_BLK_T_IN, cur_sector, chunk_len, true)?;
            // SAFETY: Device wrote `chunk_len` bytes into `data_virt`.
            unsafe {
                ptr::copy_nonoverlapping(
                    self.data_virt.as_ptr(),
                    buf.as_mut_ptr().add(offset),
                    chunk_len,
                );
            }
            offset += chunk_len;
            cur_sector += (chunk_len / SECTOR_SIZE) as u64;
        }
        Ok(())
    }

    /// Writes `buf.len()` bytes (must be a non-zero multiple of `512`) starting
    /// at 512-byte sector `start_sector`.
    pub fn write_sectors(&mut self, start_sector: u64, buf: &[u8]) -> Result<(), VirtioError> {
        if buf.is_empty() || !buf.len().is_multiple_of(SECTOR_SIZE) {
            return Err(VirtioError::InvalidRequest);
        }
        let sectors = (buf.len() / SECTOR_SIZE) as u64;
        if start_sector.saturating_add(sectors) > self.capacity_sectors {
            return Err(VirtioError::InvalidRequest);
        }

        let mut offset = 0usize;
        let mut cur_sector = start_sector;
        while offset < buf.len() {
            let chunk_len = (buf.len() - offset).min(BOUNCE_DATA_BYTES);
            // SAFETY: `data_virt` is an exclusive 4 KiB DMA bounce page.
            unsafe {
                ptr::copy_nonoverlapping(
                    buf.as_ptr().add(offset),
                    self.data_virt.as_ptr(),
                    chunk_len,
                );
            }
            self.execute_chunk(VIRTIO_BLK_T_OUT, cur_sector, chunk_len, false)?;
            offset += chunk_len;
            cur_sector += (chunk_len / SECTOR_SIZE) as u64;
        }
        Ok(())
    }

    /// Issues a VirtIO volatile-write-cache flush (`VIRTIO_BLK_T_FLUSH`) if
    /// supported by the device.
    pub fn flush(&mut self) -> Result<(), VirtioError> {
        if !self.supports_flush {
            return Ok(());
        }
        self.execute_chunk(VIRTIO_BLK_T_FLUSH, 0, 0, false)
    }
}
