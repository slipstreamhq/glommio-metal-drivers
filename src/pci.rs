//! PCIe Enhanced Configuration Access Mechanism (ECAM) enumeration, 64-bit BAR
//! decoding, and VirtIO 1.x vendor-specific PCI capability discovery.

use alloc::vec::Vec;
use core::ptr;

use glommio_metal_hal::{
    acpi::PciEcamRegion,
    addr::{DirectMapOffset, PhysAddr},
};

/// Standard VirtIO PCI vendor ID (`Red Hat / Qumranet`).
pub const VIRTIO_PCI_VENDOR_ID: u16 = 0x1AF4;

/// PCI capability ID for vendor-specific capabilities (used by VirtIO 1.0+).
pub const PCI_CAP_ID_VENDOR: u8 = 0x09;

/// VirtIO 1.x PCI capability types (`cfg_type` byte at cap offset +3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VirtioPciCapType {
    /// Common configuration (`virtio_pci_common_cfg`).
    CommonCfg = 1,
    /// Notification doorbell region (`virtio_pci_notify_cap`).
    NotifyCfg = 2,
    /// ISR status byte.
    IsrCfg = 3,
    /// Device-specific configuration space.
    DeviceCfg = 4,
    /// Alternative PCI configuration access window.
    PciCfg = 5,
}

impl VirtioPciCapType {
    /// Converts a raw capability `cfg_type` byte into a [`VirtioPciCapType`].
    #[inline]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::CommonCfg),
            2 => Some(Self::NotifyCfg),
            3 => Some(Self::IsrCfg),
            4 => Some(Self::DeviceCfg),
            5 => Some(Self::PciCfg),
            _ => None,
        }
    }
}

/// Bus/Device/Function address of a PCIe function within a segment group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PciAddress {
    /// PCI segment group (usually `0`).
    pub segment: u16,
    /// PCI bus number (`0..=255`).
    pub bus: u8,
    /// PCI device number (`0..=31`).
    pub device: u8,
    /// PCI function number (`0..=7`).
    pub function: u8,
}

impl PciAddress {
    /// Creates a [`PciAddress`].
    #[inline]
    pub const fn new(segment: u16, bus: u8, device: u8, function: u8) -> Self {
        Self {
            segment,
            bus,
            device,
            function,
        }
    }
}

/// Decoded PCI Base Address Register (BAR).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PciBar {
    /// Memory-mapped I/O BAR (32-bit or 64-bit).
    Memory {
        /// Physical base address of the BAR window.
        base: PhysAddr,
        /// Size of the BAR window in bytes.
        size: u64,
        /// Whether the BAR is 64-bit capable.
        is_64bit: bool,
        /// Whether the BAR is prefetchable.
        prefetchable: bool,
    },
    /// Legacy x86 I/O port BAR.
    Io {
        /// Base I/O port address.
        port: u32,
        /// Window size in bytes.
        size: u32,
    },
}

/// Summary descriptor for an enumerated PCIe function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PciDeviceInfo {
    /// Bus/Device/Function location.
    pub addr: PciAddress,
    /// PCI vendor ID.
    pub vendor_id: u16,
    /// PCI device ID.
    pub device_id: u16,
    /// Base class code.
    pub class_code: u8,
    /// Subclass code.
    pub subclass: u8,
    /// Programming interface byte.
    pub prog_if: u8,
    /// Revision ID.
    pub revision_id: u8,
    /// Header type (masked to lower 7 bits).
    pub header_type: u8,
    /// Decoded BARs (`0..6` for type-0 endpoint headers).
    pub bars: [Option<PciBar>; 6],
}

/// Decoded VirtIO 1.x PCI capability entry pointing into one of the device's BARs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtioPciCap {
    /// VirtIO capability kind.
    pub cfg_type: VirtioPciCapType,
    /// BAR index (`0..=5`) containing the mapped structure.
    pub bar: u8,
    /// Byte offset from the start of `bar`.
    pub offset: u32,
    /// Length of the structure in bytes.
    pub length: u32,
    /// For [`VirtioPciCapType::NotifyCfg`], multiplier applied to `queue_notify_off`.
    pub notify_off_multiplier: u32,
}

/// Low-level PCIe configuration space access abstraction (implemented by
/// [`EcamRegion`] for real hardware MMIO and by mock buffers in host tests).
pub trait PciConfigAccess {
    /// Reads a 32-bit little-endian dword at 4-byte-aligned `offset` (`0..4096`).
    fn read_u32(&self, addr: PciAddress, offset: u16) -> Option<u32>;
    /// Writes a 32-bit little-endian dword at 4-byte-aligned `offset` (`0..4096`).
    fn write_u32(&self, addr: PciAddress, offset: u16, val: u32);

    /// Reads an 8-bit byte at `offset`.
    #[inline]
    fn read_u8(&self, addr: PciAddress, offset: u16) -> Option<u8> {
        let shift = (offset & 3) * 8;
        Some(((self.read_u32(addr, offset & !3)? >> shift) & 0xFF) as u8)
    }

    /// Reads a 16-bit word at 2-byte-aligned `offset`.
    #[inline]
    fn read_u16(&self, addr: PciAddress, offset: u16) -> Option<u16> {
        let shift = (offset & 2) * 8;
        Some(((self.read_u32(addr, offset & !3)? >> shift) & 0xFFFF) as u16)
    }

    /// Writes a 16-bit word at 2-byte-aligned `offset` via read-modify-write.
    #[inline]
    fn write_u16(&self, addr: PciAddress, offset: u16, val: u16) {
        let aligned = offset & !3;
        let shift = (offset & 2) * 8;
        if let Some(cur) = self.read_u32(addr, aligned) {
            let mask = !(0xFFFFu32 << shift);
            self.write_u32(addr, aligned, (cur & mask) | (u32::from(val) << shift));
        }
    }
}

/// Memory-mapped PCIe ECAM window parsed from ACPI `MCFG`.
#[derive(Debug, Clone, Copy)]
pub struct EcamRegion {
    region: PciEcamRegion,
    virt_base: usize,
}

impl EcamRegion {
    /// Creates an [`EcamRegion`] mapped through `direct_map`.
    ///
    /// # Safety
    ///
    /// The entire ECAM physical range for `region.start_bus..=region.end_bus`
    /// must be mapped readable/writable as uncacheable MMIO at
    /// `direct_map.phys_to_virt(region.base_addr)`.
    pub unsafe fn new(region: PciEcamRegion, direct_map: DirectMapOffset) -> Option<Self> {
        let virt = direct_map.phys_to_virt(region.base_addr)?;
        Some(Self {
            region,
            virt_base: virt.as_u64() as usize,
        })
    }

    /// Underlying ACPI `MCFG` descriptor.
    #[inline]
    pub const fn region(&self) -> PciEcamRegion {
        self.region
    }

    #[inline]
    fn ecam_ptr(&self, addr: PciAddress, offset: u16) -> Option<*mut u32> {
        if addr.segment != self.region.segment_group
            || addr.bus < self.region.start_bus
            || addr.bus > self.region.end_bus
            || addr.device >= 32
            || addr.function >= 8
            || offset >= 4096
            || (offset & 3) != 0
        {
            return None;
        }
        let bus_off = usize::from(addr.bus - self.region.start_bus) << 20;
        let dev_off = usize::from(addr.device) << 15;
        let fn_off = usize::from(addr.function) << 12;
        let total = bus_off | dev_off | fn_off | usize::from(offset);
        Some(ptr::with_exposed_provenance_mut::<u32>(
            self.virt_base + total,
        ))
    }

    /// Scans every bus/device/function covered by this ECAM region and returns
    /// all present PCIe endpoints (type-0 headers).
    pub fn enumerate_devices(&self) -> Vec<PciDeviceInfo> {
        enumerate_region(
            self,
            self.region.segment_group,
            self.region.start_bus,
            self.region.end_bus,
        )
    }
}

impl PciConfigAccess for EcamRegion {
    #[inline]
    fn read_u32(&self, addr: PciAddress, offset: u16) -> Option<u32> {
        let p = self.ecam_ptr(addr, offset)?;
        // SAFETY: `EcamRegion::new` guarantees valid uncacheable ECAM MMIO mapping.
        Some(unsafe { ptr::read_volatile(p) })
    }

    #[inline]
    fn write_u32(&self, addr: PciAddress, offset: u16, val: u32) {
        if let Some(p) = self.ecam_ptr(addr, offset) {
            // SAFETY: `EcamRegion::new` guarantees valid uncacheable ECAM MMIO mapping.
            unsafe { ptr::write_volatile(p, val) };
        }
    }
}

/// Enumerates all present PCIe functions in `start_bus..=end_bus` over any
/// [`PciConfigAccess`] implementation.
pub fn enumerate_region<A: PciConfigAccess>(
    access: &A,
    segment: u16,
    start_bus: u8,
    end_bus: u8,
) -> Vec<PciDeviceInfo> {
    let mut devices = Vec::new();
    for bus in start_bus..=end_bus {
        for device in 0..32u8 {
            let fn0 = PciAddress::new(segment, bus, device, 0);
            let Some(vendor0) = access.read_u16(fn0, 0x00) else {
                continue;
            };
            if vendor0 == 0xFFFF || vendor0 == 0x0000 {
                continue;
            }
            let header0 = access.read_u8(fn0, 0x0E).unwrap_or(0);
            let max_fn = if (header0 & 0x80) != 0 { 8 } else { 1 };
            for function in 0..max_fn {
                let addr = PciAddress::new(segment, bus, device, function);
                if let Some(info) = probe_function(access, addr) {
                    devices.push(info);
                }
            }
        }
    }
    devices
}

/// Probes a single PCIe function and decodes its header and BARs.
pub fn probe_function<A: PciConfigAccess>(access: &A, addr: PciAddress) -> Option<PciDeviceInfo> {
    let id = access.read_u32(addr, 0x00)?;
    let vendor_id = (id & 0xFFFF) as u16;
    if vendor_id == 0xFFFF || vendor_id == 0x0000 {
        return None;
    }
    let device_id = (id >> 16) as u16;
    let class_rev = access.read_u32(addr, 0x08)?;
    let revision_id = (class_rev & 0xFF) as u8;
    let prog_if = ((class_rev >> 8) & 0xFF) as u8;
    let subclass = ((class_rev >> 16) & 0xFF) as u8;
    let class_code = ((class_rev >> 24) & 0xFF) as u8;
    let header_type = access.read_u8(addr, 0x0E)? & 0x7F;

    let mut bars = [None; 6];
    if header_type == 0x00 {
        // Save PCI Command register and disable memory/IO decoding while probing BAR sizes.
        let orig_cmd = access.read_u16(addr, 0x04).unwrap_or(0);
        access.write_u16(addr, 0x04, orig_cmd & !0x03);

        let mut i = 0usize;
        while i < 6 {
            let bar_off = 0x10 + (i as u16) * 4;
            let orig_lo = access.read_u32(addr, bar_off).unwrap_or(0);
            if orig_lo == 0 {
                // Probe anyway in case firmware assigned address 0 or unallocated 64-bit BAR.
                access.write_u32(addr, bar_off, 0xFFFF_FFFF);
                let mask_lo = access.read_u32(addr, bar_off).unwrap_or(0);
                access.write_u32(addr, bar_off, orig_lo);
                if mask_lo == 0 {
                    i += 1;
                    continue;
                }
            }
            if (orig_lo & 1) != 0 {
                // I/O space BAR.
                access.write_u32(addr, bar_off, 0xFFFF_FFFF);
                let mask = access.read_u32(addr, bar_off).unwrap_or(0);
                access.write_u32(addr, bar_off, orig_lo);
                let size_mask = mask & !0x3;
                if size_mask != 0 {
                    let size = (!size_mask).wrapping_add(1);
                    bars[i] = Some(PciBar::Io {
                        port: orig_lo & !0x3,
                        size,
                    });
                }
                i += 1;
            } else {
                // Memory space BAR.
                let bar_type = (orig_lo >> 1) & 0x3;
                let prefetchable = (orig_lo & 0x8) != 0;
                let is_64bit = bar_type == 0x2 && i + 1 < 6;
                if is_64bit {
                    let hi_off = bar_off + 4;
                    let orig_hi = access.read_u32(addr, hi_off).unwrap_or(0);
                    access.write_u32(addr, bar_off, 0xFFFF_FFFF);
                    access.write_u32(addr, hi_off, 0xFFFF_FFFF);
                    let mask_lo = access.read_u32(addr, bar_off).unwrap_or(0);
                    let mask_hi = access.read_u32(addr, hi_off).unwrap_or(0);
                    access.write_u32(addr, bar_off, orig_lo);
                    access.write_u32(addr, hi_off, orig_hi);

                    let base = (u64::from(orig_hi) << 32) | u64::from(orig_lo & !0xFu32);
                    let mask = (u64::from(mask_hi) << 32) | u64::from(mask_lo & !0xFu32);
                    if mask != 0 && base != 0 {
                        let size = (!mask).wrapping_add(1);
                        if let Some(phys) = PhysAddr::try_new(base) {
                            bars[i] = Some(PciBar::Memory {
                                base: phys,
                                size,
                                is_64bit: true,
                                prefetchable,
                            });
                        }
                    }
                    i += 2;
                } else {
                    access.write_u32(addr, bar_off, 0xFFFF_FFFF);
                    let mask_lo = access.read_u32(addr, bar_off).unwrap_or(0);
                    access.write_u32(addr, bar_off, orig_lo);
                    let base = u64::from(orig_lo & !0xFu32);
                    let mask = mask_lo & !0xFu32;
                    if mask != 0 && base != 0 {
                        let size = u64::from((!mask).wrapping_add(1));
                        if let Some(phys) = PhysAddr::try_new(base) {
                            bars[i] = Some(PciBar::Memory {
                                base: phys,
                                size,
                                is_64bit: false,
                                prefetchable,
                            });
                        }
                    }
                    i += 1;
                }
            }
        }

        access.write_u16(addr, 0x04, orig_cmd);
    }

    Some(PciDeviceInfo {
        addr,
        vendor_id,
        device_id,
        class_code,
        subclass,
        prog_if,
        revision_id,
        header_type,
        bars,
    })
}

/// Enables PCI Memory Space decoding (bit 1) and DMA Bus Master (bit 2) on `addr`,
/// and disables legacy INTx interrupts (bit 10) for polling/MSI-X operation.
pub fn enable_memory_and_bus_master<A: PciConfigAccess>(access: &A, addr: PciAddress) {
    if let Some(cmd) = access.read_u16(addr, 0x04) {
        // Bit 1 = Memory Space, Bit 2 = Bus Master, Bit 10 = Interrupt Disable.
        access.write_u16(addr, 0x04, (cmd | 0x0006) | (1 << 10));
    }
}

/// Walks the PCI capability list of `addr` and returns all VirtIO 1.x
/// vendor-specific capabilities (`cap_id == 0x09`).
pub fn find_virtio_caps<A: PciConfigAccess>(access: &A, addr: PciAddress) -> Vec<VirtioPciCap> {
    let mut caps = Vec::new();
    let Some(status) = access.read_u16(addr, 0x06) else {
        return caps;
    };
    // Status bit 4 = Capabilities List present.
    if (status & (1 << 4)) == 0 {
        return caps;
    }
    let mut ptr_off = access.read_u8(addr, 0x34).unwrap_or(0) & !0x3;
    let mut visited = 0usize;
    while ptr_off >= 0x40 && visited < 48 {
        visited += 1;
        let Some(dw0) = access.read_u32(addr, u16::from(ptr_off)) else {
            break;
        };
        let cap_id = (dw0 & 0xFF) as u8;
        let next = ((dw0 >> 8) & 0xFF) as u8 & !0x3;
        let cap_len = ((dw0 >> 16) & 0xFF) as u8;
        let cfg_type_raw = ((dw0 >> 24) & 0xFF) as u8;

        if cap_id == PCI_CAP_ID_VENDOR
            && cap_len >= 16
            && let Some(cfg_type) = VirtioPciCapType::from_raw(cfg_type_raw)
            && let (Some(dw1), Some(offset), Some(length)) = (
                access.read_u32(addr, u16::from(ptr_off) + 4),
                access.read_u32(addr, u16::from(ptr_off) + 8),
                access.read_u32(addr, u16::from(ptr_off) + 12),
            )
        {
            let bar = (dw1 & 0xFF) as u8;
            let notify_off_multiplier = if cfg_type == VirtioPciCapType::NotifyCfg && cap_len >= 20
            {
                access.read_u32(addr, u16::from(ptr_off) + 16).unwrap_or(0)
            } else {
                0
            };
            caps.push(VirtioPciCap {
                cfg_type,
                bar,
                offset,
                length,
                notify_off_multiplier,
            });
        }

        if next == 0 || next == ptr_off {
            break;
        }
        ptr_off = next;
    }
    caps
}
