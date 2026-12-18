//! Pure-Rust VirtIO 1.x modern PCI transport, split virtqueues, and device
//! drivers (`blk`, `net`, `rng`).

pub mod blk;
pub mod net;
pub mod queue;
pub mod rng;

use core::ptr;

use glommio_metal_hal::addr::{DirectMapOffset, PhysAddr};

use crate::pci::{
    PciBar, PciConfigAccess, PciDeviceInfo, VIRTIO_PCI_VENDOR_ID, VirtioPciCapType,
    enable_memory_and_bus_master, find_virtio_caps,
};

/// VirtIO 1.0+ version feature bit (`VIRTIO_F_VERSION_1`, bit 32).
pub const VIRTIO_F_VERSION_1: u64 = 1u64 << 32;

/// VirtIO MSI-X vector sentinel meaning "no interrupt vector assigned" (VirtIO 1.2 4.1.4.3).
pub const VIRTIO_MSI_NO_VECTOR: u16 = 0xFFFF;

/// Device status bits (VirtIO 1.2 Section 2.1).
pub mod status {
    /// Guest OS has found the device and recognized it as a valid VirtIO device.
    pub const ACKNOWLEDGE: u8 = 1;
    /// Guest OS knows how to drive the device.
    pub const DRIVER: u8 = 2;
    /// Driver is set up and ready to drive the device.
    pub const DRIVER_OK: u8 = 4;
    /// Driver has acknowledged all the features it understands.
    pub const FEATURES_OK: u8 = 8;
    /// Something went wrong in the guest, and it has given up on the device.
    pub const FAILED: u8 = 128;
}

/// VirtIO PCI `common_cfg` register offsets (VirtIO 1.2 Section 4.1.4.3).
mod common_reg {
    pub const DEVICE_FEATURE_SELECT: usize = 0x00;
    pub const DEVICE_FEATURE: usize = 0x04;
    pub const DRIVER_FEATURE_SELECT: usize = 0x08;
    pub const DRIVER_FEATURE: usize = 0x0C;
    pub const CONFIG_MSIX_VECTOR: usize = 0x10;
    pub const NUM_QUEUES: usize = 0x12;
    pub const DEVICE_STATUS: usize = 0x14;
    pub const QUEUE_SELECT: usize = 0x16;
    pub const QUEUE_SIZE: usize = 0x18;
    pub const QUEUE_MSIX_VECTOR: usize = 0x1A;
    pub const QUEUE_ENABLE: usize = 0x1C;
    pub const QUEUE_NOTIFY_OFF: usize = 0x1E;
    pub const QUEUE_DESC_LO: usize = 0x20;
    pub const QUEUE_DESC_HI: usize = 0x24;
    pub const QUEUE_AVAIL_LO: usize = 0x28;
    pub const QUEUE_AVAIL_HI: usize = 0x2C;
    pub const QUEUE_USED_LO: usize = 0x30;
    pub const QUEUE_USED_HI: usize = 0x34;
}

/// Error returned during VirtIO device discovery, initialization, or I/O.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtioError {
    /// PCI device is not a VirtIO 1.x modern PCI device.
    NotModernVirtio,
    /// Required VirtIO PCI capability (`common`, `notify`, or `device`) missing.
    MissingCapability,
    /// Device BAR could not be translated through `DirectMapOffset`.
    UnmappedBar,
    /// Device rejected negotiated feature flags (`FEATURES_OK` cleared).
    FeaturesRejected,
    /// Requested virtqueue does not exist or has zero size.
    QueueUnavailable,
    /// Failed to allocate DMA pages for virtqueue or buffers.
    OutOfMemory,
    /// Queue currently has no free descriptor slots.
    QueueFull,
    /// Device reported an I/O failure status.
    IoError(u8),
    /// Invalid buffer length or alignment for the requested device operation.
    InvalidRequest,
    /// Device rejected an MSI-X vector assignment (`readback == VIRTIO_MSI_NO_VECTOR`).
    MsixRejected,
}

/// Resolved MMIO windows for a VirtIO 1.x modern PCI device.
#[derive(Debug, Clone, Copy)]
pub struct VirtioPciTransport {
    common_base: usize,
    notify_base: usize,
    notify_off_multiplier: u32,
    device_cfg_base: usize,
    device_cfg_len: u32,
}

impl VirtioPciTransport {
    /// Resolves a VirtIO 1.x modern PCI transport from `dev` and enables PCI
    /// Memory Space and Bus Master DMA.
    ///
    /// # Safety
    ///
    /// Every memory BAR referenced by `dev`'s VirtIO PCI capabilities must be
    /// mapped as uncacheable MMIO writable at `direct_map.phys_to_virt(bar_phys)`.
    pub unsafe fn from_pci<A: PciConfigAccess>(
        access: &A,
        dev: &PciDeviceInfo,
        direct_map: DirectMapOffset,
    ) -> Result<Self, VirtioError> {
        if dev.vendor_id != VIRTIO_PCI_VENDOR_ID {
            return Err(VirtioError::NotModernVirtio);
        }

        let caps = find_virtio_caps(access, dev.addr);
        if caps.is_empty() {
            return Err(VirtioError::NotModernVirtio);
        }

        let resolve_bar = |bar_idx: u8, offset: u32| -> Result<usize, VirtioError> {
            let bar = dev
                .bars
                .get(usize::from(bar_idx))
                .and_then(|b| *b)
                .ok_or(VirtioError::MissingCapability)?;
            match bar {
                PciBar::Memory { base, .. } => {
                    let phys = base
                        .checked_add(u64::from(offset))
                        .ok_or(VirtioError::UnmappedBar)?;
                    let virt = direct_map
                        .phys_to_virt(phys)
                        .ok_or(VirtioError::UnmappedBar)?;
                    Ok(virt.as_u64() as usize)
                }
                PciBar::Io { .. } => Err(VirtioError::NotModernVirtio),
            }
        };

        let mut common_base = None;
        let mut notify_base = None;
        let mut notify_off_multiplier = 0u32;
        let mut device_cfg_base = 0usize;
        let mut device_cfg_len = 0u32;

        for cap in caps {
            match cap.cfg_type {
                VirtioPciCapType::CommonCfg if common_base.is_none() => {
                    common_base = Some(resolve_bar(cap.bar, cap.offset)?);
                }
                VirtioPciCapType::NotifyCfg if notify_base.is_none() => {
                    notify_base = Some(resolve_bar(cap.bar, cap.offset)?);
                    notify_off_multiplier = cap.notify_off_multiplier;
                }
                VirtioPciCapType::DeviceCfg if device_cfg_base == 0 => {
                    device_cfg_base = resolve_bar(cap.bar, cap.offset)?;
                    device_cfg_len = cap.length;
                }
                _ => {}
            }
        }

        let common_base = common_base.ok_or(VirtioError::MissingCapability)?;
        let notify_base = notify_base.ok_or(VirtioError::MissingCapability)?;

        enable_memory_and_bus_master(access, dev.addr);

        Ok(Self {
            common_base,
            notify_base,
            notify_off_multiplier,
            device_cfg_base,
            device_cfg_len,
        })
    }

    #[inline]
    fn common_read_u8(&self, offset: usize) -> u8 {
        let p = ptr::with_exposed_provenance::<u8>(self.common_base + offset);
        // SAFETY: `from_pci` guarantees mapped MMIO `common_cfg`.
        unsafe { ptr::read_volatile(p) }
    }

    #[inline]
    fn common_write_u8(&self, offset: usize, val: u8) {
        let p = ptr::with_exposed_provenance_mut::<u8>(self.common_base + offset);
        // SAFETY: `from_pci` guarantees mapped MMIO `common_cfg`.
        unsafe { ptr::write_volatile(p, val) };
    }

    #[inline]
    fn common_read_u16(&self, offset: usize) -> u16 {
        let p = ptr::with_exposed_provenance::<u16>(self.common_base + offset);
        // SAFETY: `from_pci` guarantees mapped MMIO `common_cfg`.
        unsafe { ptr::read_volatile(p) }
    }

    #[inline]
    fn common_write_u16(&self, offset: usize, val: u16) {
        let p = ptr::with_exposed_provenance_mut::<u16>(self.common_base + offset);
        // SAFETY: `from_pci` guarantees mapped MMIO `common_cfg`.
        unsafe { ptr::write_volatile(p, val) };
    }

    #[inline]
    fn common_read_u32(&self, offset: usize) -> u32 {
        let p = ptr::with_exposed_provenance::<u32>(self.common_base + offset);
        // SAFETY: `from_pci` guarantees mapped MMIO `common_cfg`.
        unsafe { ptr::read_volatile(p) }
    }

    #[inline]
    fn common_write_u32(&self, offset: usize, val: u32) {
        let p = ptr::with_exposed_provenance_mut::<u32>(self.common_base + offset);
        // SAFETY: `from_pci` guarantees mapped MMIO `common_cfg`.
        unsafe { ptr::write_volatile(p, val) };
    }

    /// Reads a byte from the device-specific configuration window.
    #[inline]
    pub fn read_device_cfg_u8(&self, offset: usize) -> Option<u8> {
        if self.device_cfg_base == 0 || offset >= (self.device_cfg_len as usize) {
            return None;
        }
        let p = ptr::with_exposed_provenance::<u8>(self.device_cfg_base + offset);
        // SAFETY: `offset < device_cfg_len` within mapped device config BAR.
        Some(unsafe { ptr::read_volatile(p) })
    }

    /// Reads a little-endian `u16` from the device-specific configuration window.
    #[inline]
    pub fn read_device_cfg_u16(&self, offset: usize) -> Option<u16> {
        if self.device_cfg_base == 0 || offset + 2 > (self.device_cfg_len as usize) {
            return None;
        }
        let p = ptr::with_exposed_provenance::<u16>(self.device_cfg_base + offset);
        // SAFETY: `offset + 2 <= device_cfg_len` within mapped device config BAR.
        Some(unsafe { ptr::read_volatile(p) })
    }

    /// Reads the 64-bit device feature bitmask without resetting the device.
    #[inline]
    pub fn read_device_features(&self) -> u64 {
        self.common_write_u32(common_reg::DEVICE_FEATURE_SELECT, 0);
        let lo = self.common_read_u32(common_reg::DEVICE_FEATURE);
        self.common_write_u32(common_reg::DEVICE_FEATURE_SELECT, 1);
        let hi = self.common_read_u32(common_reg::DEVICE_FEATURE);
        u64::from(lo) | (u64::from(hi) << 32)
    }

    /// Reads a little-endian `u64` from the device-specific configuration window
    /// as two 32-bit reads.
    #[inline]
    pub fn read_device_cfg_u64(&self, offset: usize) -> Option<u64> {
        if self.device_cfg_base == 0 || offset + 8 > (self.device_cfg_len as usize) {
            return None;
        }
        let lo = ptr::with_exposed_provenance::<u32>(self.device_cfg_base + offset);
        let hi = ptr::with_exposed_provenance::<u32>(self.device_cfg_base + offset + 4);
        // SAFETY: `offset + 8 <= device_cfg_len` within mapped device config BAR.
        unsafe {
            Some(u64::from(ptr::read_volatile(lo)) | (u64::from(ptr::read_volatile(hi)) << 32))
        }
    }

    /// Returns the total number of virtqueues advertised by the device.
    #[inline]
    pub fn num_queues(&self) -> u16 {
        self.common_read_u16(common_reg::NUM_QUEUES)
    }

    /// Resets the device and negotiates `desired_features | VIRTIO_F_VERSION_1`,
    /// returning the final accepted 64-bit feature mask.
    pub fn begin_init(&self, desired_features: u64) -> Result<u64, VirtioError> {
        // 1. Reset device (`status = 0`) and wait until device reports 0.
        self.common_write_u8(common_reg::DEVICE_STATUS, 0);
        while self.common_read_u8(common_reg::DEVICE_STATUS) != 0 {
            core::hint::spin_loop();
        }

        // 2. ACKNOWLEDGE | DRIVER.
        self.common_write_u8(common_reg::DEVICE_STATUS, status::ACKNOWLEDGE);
        self.common_write_u8(
            common_reg::DEVICE_STATUS,
            status::ACKNOWLEDGE | status::DRIVER,
        );

        // 3. Read 64-bit device features and intersect with requested features + VERSION_1.
        self.common_write_u32(common_reg::DEVICE_FEATURE_SELECT, 0);
        let dev_lo = self.common_read_u32(common_reg::DEVICE_FEATURE);
        self.common_write_u32(common_reg::DEVICE_FEATURE_SELECT, 1);
        let dev_hi = self.common_read_u32(common_reg::DEVICE_FEATURE);
        let device_features = u64::from(dev_lo) | (u64::from(dev_hi) << 32);

        if (device_features & VIRTIO_F_VERSION_1) == 0 {
            self.fail();
            return Err(VirtioError::NotModernVirtio);
        }

        let negotiated = (device_features & desired_features) | VIRTIO_F_VERSION_1;
        self.common_write_u32(common_reg::DRIVER_FEATURE_SELECT, 0);
        self.common_write_u32(common_reg::DRIVER_FEATURE, negotiated as u32);
        self.common_write_u32(common_reg::DRIVER_FEATURE_SELECT, 1);
        self.common_write_u32(common_reg::DRIVER_FEATURE, (negotiated >> 32) as u32);

        // 4. Set FEATURES_OK and verify device retained it.
        let feat_status = status::ACKNOWLEDGE | status::DRIVER | status::FEATURES_OK;
        self.common_write_u8(common_reg::DEVICE_STATUS, feat_status);
        if (self.common_read_u8(common_reg::DEVICE_STATUS) & status::FEATURES_OK) == 0 {
            self.fail();
            return Err(VirtioError::FeaturesRejected);
        }

        Ok(negotiated)
    }

    /// Assigns `vector` (or [`VIRTIO_MSI_NO_VECTOR`]) as the device's
    /// configuration-change MSI-X table entry and verifies the readback.
    pub fn set_config_msix_vector(&self, vector: u16) -> Result<(), VirtioError> {
        self.common_write_u16(common_reg::CONFIG_MSIX_VECTOR, vector);
        let readback = self.common_read_u16(common_reg::CONFIG_MSIX_VECTOR);
        if vector != VIRTIO_MSI_NO_VECTOR && readback == VIRTIO_MSI_NO_VECTOR {
            return Err(VirtioError::MsixRejected);
        }
        Ok(())
    }

    /// Selects `queue_idx`, returns its negotiated queue size (`<= max_size`),
    /// programs its physical ring addresses, enables the queue, and returns its
    /// doorbell MMIO virtual address.
    pub fn setup_queue(
        &self,
        queue_idx: u16,
        max_size: u16,
        desc_phys: PhysAddr,
        avail_phys: PhysAddr,
        used_phys: PhysAddr,
    ) -> Result<(u16, usize), VirtioError> {
        self.setup_queue_with_msix(queue_idx, max_size, desc_phys, avail_phys, used_phys, None)
    }

    /// Like [`Self::setup_queue`], additionally programming `QUEUE_MSIX_VECTOR`
    /// to `msix_entry` (when `Some`) before asserting `QUEUE_ENABLE`.
    ///
    /// PCIe MSI-X must already be enabled on the PCI function before passing
    /// `Some(entry)` (VirtIO 1.2 Section 4.1.5.1.3).
    pub fn setup_queue_with_msix(
        &self,
        queue_idx: u16,
        max_size: u16,
        desc_phys: PhysAddr,
        avail_phys: PhysAddr,
        used_phys: PhysAddr,
        msix_entry: Option<u16>,
    ) -> Result<(u16, usize), VirtioError> {
        self.common_write_u16(common_reg::QUEUE_SELECT, queue_idx);
        let dev_size = self.common_read_u16(common_reg::QUEUE_SIZE);
        if dev_size == 0 {
            return Err(VirtioError::QueueUnavailable);
        }
        let chosen = dev_size.min(max_size);
        self.common_write_u16(common_reg::QUEUE_SIZE, chosen);

        if let Some(entry) = msix_entry {
            self.common_write_u16(common_reg::QUEUE_MSIX_VECTOR, entry);
            let readback = self.common_read_u16(common_reg::QUEUE_MSIX_VECTOR);
            if readback == VIRTIO_MSI_NO_VECTOR {
                return Err(VirtioError::MsixRejected);
            }
        } else {
            self.common_write_u16(common_reg::QUEUE_MSIX_VECTOR, VIRTIO_MSI_NO_VECTOR);
        }

        let desc = desc_phys.as_u64();
        let avail = avail_phys.as_u64();
        let used = used_phys.as_u64();
        self.common_write_u32(common_reg::QUEUE_DESC_LO, desc as u32);
        self.common_write_u32(common_reg::QUEUE_DESC_HI, (desc >> 32) as u32);
        self.common_write_u32(common_reg::QUEUE_AVAIL_LO, avail as u32);
        self.common_write_u32(common_reg::QUEUE_AVAIL_HI, (avail >> 32) as u32);
        self.common_write_u32(common_reg::QUEUE_USED_LO, used as u32);
        self.common_write_u32(common_reg::QUEUE_USED_HI, (used >> 32) as u32);

        let notify_off = self.common_read_u16(common_reg::QUEUE_NOTIFY_OFF);
        let doorbell_virt =
            self.notify_base + (usize::from(notify_off) * (self.notify_off_multiplier as usize));

        self.common_write_u16(common_reg::QUEUE_ENABLE, 1);
        Ok((chosen, doorbell_virt))
    }

    /// Queries the maximum supported size of `queue_idx` before allocating ring pages.
    #[inline]
    pub fn max_queue_size(&self, queue_idx: u16) -> u16 {
        self.common_write_u16(common_reg::QUEUE_SELECT, queue_idx);
        self.common_read_u16(common_reg::QUEUE_SIZE)
    }

    /// Completes VirtIO initialization by setting `DRIVER_OK`.
    #[inline]
    pub fn finish_init(&self) {
        let cur = self.common_read_u8(common_reg::DEVICE_STATUS);
        self.common_write_u8(common_reg::DEVICE_STATUS, cur | status::DRIVER_OK);
    }

    /// Marks the device `FAILED` on unrecoverable initialization error.
    #[inline]
    pub fn fail(&self) {
        let cur = self.common_read_u8(common_reg::DEVICE_STATUS);
        self.common_write_u8(common_reg::DEVICE_STATUS, cur | status::FAILED);
    }
}
