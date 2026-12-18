//! Pure-Rust Intel 6300ESB (`i6300esb`) PCIe hardware watchdog timer driver.
//!
//! Supported natively by QEMU/KVM (`-device i6300esb -watchdog-action reset`)
//! and virtualized cloud platforms. Programs the two-stage 20-bit hardware
//! countdown timer (`PRELOAD1` + `PRELOAD2` at ~1 kHz) so an unresponsive or
//! deadlocked unikernel triggers an automatic hardware reset unless
//! [`I6300esbWatchdog::pet`] is called within the configured heartbeat window.

use core::{error::Error, fmt, ptr};

use glommio_metal_hal::addr::DirectMapOffset;

use crate::pci::{PciBar, PciConfigAccess, PciDeviceInfo};

/// PCI vendor ID for Intel (`0x8086`).
pub const INTEL_PCI_VENDOR_ID: u16 = 0x8086;
/// PCI device ID for the Intel 6300ESB watchdog timer (`0x25AB`).
pub const I6300ESB_PCI_DEVICE_ID: u16 = 0x25AB;

// PCI configuration registers (`drivers/watchdog/i6300esb.c`).
const PCI_CMD_REG: u16 = 0x04;
const PCI_CMD_MEM_ENABLE: u16 = 1 << 1;
const ESB_CONFIG_REG: u16 = 0x60;
const ESB_LOCK_REG: u16 = 0x68;

/// Watchdog mode (`WDT_TOUT_CNF_WTMODE = 0`), ~1 kHz prescaler (`WDT_PRE_SEL = 0`),
/// interrupt disabled (`WDT_INT_TYPE = 0b11` -> Stage 1 advances silently to Stage 2 -> reset).
const ESB_CONFIG_WDT_1KHZ_NO_IRQ: u16 = 0x0003;

/// Enable watchdog in reset mode (`ESB_WDT_ENABLE = bit 1`, `ESB_WDT_FUNC = 0`, unlocked).
const ESB_LOCK_ENABLE_WATCHDOG: u8 = 0x02;
/// Disable watchdog cleanly.
const ESB_LOCK_DISABLE: u8 = 0x00;

// BAR 0 MMIO register offsets.
const ESB_TIMER1_REG: usize = 0x00;
const ESB_TIMER2_REG: usize = 0x04;
const ESB_RELOAD_REG: usize = 0x0C;

const ESB_UNLOCK1: u16 = 0x0080;
const ESB_UNLOCK2: u16 = 0x0086;
const ESB_WDT_RELOAD: u16 = 0x0100;
const ESB_WDT_TIMEOUT_W1C: u16 = 0x0200;

/// Minimum heartbeat timeout in seconds (`1` second).
pub const I6300ESB_MIN_HEARTBEAT_SECS: u32 = 1;
/// Maximum heartbeat timeout in seconds (`2046` seconds, fitting two 20-bit ~1 kHz stages).
pub const I6300ESB_MAX_HEARTBEAT_SECS: u32 = 2046;

/// Error returned by [`I6300esbWatchdog::init`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchdogError {
    /// PCI device is not an Intel 6300ESB watchdog (`8086:25AB`).
    NotWatchdogDevice,
    /// PCI BAR 0 is missing, I/O-mapped, too small, or outside `direct_map`.
    InvalidBar,
}

impl fmt::Display for WatchdogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotWatchdogDevice => f.write_str("PCI device is not an Intel 6300ESB watchdog"),
            Self::InvalidBar => f.write_str("invalid or unmapped i6300esb BAR 0"),
        }
    }
}

impl Error for WatchdogError {}

/// Active Intel 6300ESB PCIe hardware watchdog timer.
#[derive(Debug)]
pub struct I6300esbWatchdog {
    mmio_virt: usize,
    pci_addr: crate::pci::PciAddress,
    heartbeat_secs: u32,
    armed: bool,
    pets: u64,
}

// SAFETY: Exclusively owns its BAR 0 MMIO register block.
unsafe impl Send for I6300esbWatchdog {}

impl I6300esbWatchdog {
    /// Returns `true` if `dev` is an Intel 6300ESB watchdog (`8086:25AB`).
    #[inline]
    pub const fn matches(dev: &PciDeviceInfo) -> bool {
        dev.vendor_id == INTEL_PCI_VENDOR_ID && dev.device_id == I6300ESB_PCI_DEVICE_ID
    }

    /// Initializes and arms the `i6300esb` hardware watchdog with a total
    /// two-stage timeout of `heartbeat_secs` (clamped to `1..=2046` seconds).
    ///
    /// # Safety
    ///
    /// `dev`'s BAR 0 must be mapped readable/writable as uncacheable MMIO via
    /// `direct_map`.
    pub unsafe fn init<A: PciConfigAccess>(
        access: &A,
        dev: &PciDeviceInfo,
        direct_map: DirectMapOffset,
        heartbeat_secs: u32,
    ) -> Result<Self, WatchdogError> {
        if !Self::matches(dev) {
            return Err(WatchdogError::NotWatchdogDevice);
        }
        let bar0_phys = match dev.bars[0] {
            Some(PciBar::Memory { base, size, .. }) if size >= 0x10 => base,
            _ => return Err(WatchdogError::InvalidBar),
        };
        let mmio_virt = direct_map
            .phys_to_virt(bar0_phys)
            .ok_or(WatchdogError::InvalidBar)?
            .as_u64() as usize;

        // Enable Memory Space decoding in PCI Command register.
        let cmd = access.read_u16(dev.addr, PCI_CMD_REG).unwrap_or(0);
        access.write_u16(dev.addr, PCI_CMD_REG, cmd | PCI_CMD_MEM_ENABLE);

        // Disable while reconfiguring.
        write_pci_u8(access, dev.addr, ESB_LOCK_REG, ESB_LOCK_DISABLE);
        access.write_u16(dev.addr, ESB_CONFIG_REG, ESB_CONFIG_WDT_1KHZ_NO_IRQ);

        let secs = heartbeat_secs.clamp(I6300ESB_MIN_HEARTBEAT_SECS, I6300ESB_MAX_HEARTBEAT_SECS);
        // Each stage runs at ~1007 Hz (33 MHz / 2^15); splitting `secs` equally
        // across Stage 1 + Stage 2 gives `preload = secs * 512` (20-bit masked).
        let preload = (secs << 9).min(0x000F_FFFF);

        let mut wdt = Self {
            mmio_virt,
            pci_addr: dev.addr,
            heartbeat_secs: secs,
            armed: false,
            pets: 0,
        };

        wdt.unlock_registers();
        wdt.write_u32(ESB_TIMER1_REG, preload);
        wdt.unlock_registers();
        wdt.write_u32(ESB_TIMER2_REG, preload);
        wdt.unlock_registers();
        wdt.write_u16(ESB_RELOAD_REG, ESB_WDT_RELOAD | ESB_WDT_TIMEOUT_W1C);

        // Enable hardware watchdog in reset mode.
        write_pci_u8(access, dev.addr, ESB_LOCK_REG, ESB_LOCK_ENABLE_WATCHDOG);
        wdt.armed = true;
        Ok(wdt)
    }

    /// Resets (pets) the hardware watchdog countdown timer.
    ///
    /// Call periodically at an interval comfortably below [`Self::heartbeat_secs`].
    #[inline]
    pub fn pet(&mut self) {
        if !self.armed {
            return;
        }
        self.unlock_registers();
        self.write_u16(ESB_RELOAD_REG, ESB_WDT_RELOAD);
        self.pets = self.pets.saturating_add(1);
    }

    /// Disarms the hardware watchdog cleanly (for example right before a
    /// graceful shutdown).
    pub fn disable<A: PciConfigAccess>(&mut self, access: &A) {
        write_pci_u8(access, self.pci_addr, ESB_LOCK_REG, ESB_LOCK_DISABLE);
        self.armed = false;
    }

    /// Configured watchdog heartbeat timeout in seconds.
    #[inline]
    pub const fn heartbeat_secs(&self) -> u32 {
        self.heartbeat_secs
    }

    /// Returns `true` if the watchdog is currently armed.
    #[inline]
    pub const fn is_armed(&self) -> bool {
        self.armed
    }

    /// Total number of successful [`Self::pet`] calls since initialization.
    #[inline]
    pub const fn pet_count(&self) -> u64 {
        self.pets
    }

    #[inline]
    fn unlock_registers(&self) {
        self.write_u16(ESB_RELOAD_REG, ESB_UNLOCK1);
        self.write_u16(ESB_RELOAD_REG, ESB_UNLOCK2);
    }

    #[inline]
    fn write_u16(&self, offset: usize, val: u16) {
        // SAFETY: `mmio_virt` points to validated BAR 0 MMIO region (`>= 0x10` bytes).
        unsafe {
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u16>(self.mmio_virt + offset),
                val,
            );
        }
    }

    #[inline]
    fn write_u32(&self, offset: usize, val: u32) {
        // SAFETY: `mmio_virt` points to validated BAR 0 MMIO region (`>= 0x10` bytes).
        unsafe {
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u32>(self.mmio_virt + offset),
                val,
            );
        }
    }
}

/// Read-modify-write helper for an 8-bit PCI configuration register using
/// 32-bit aligned `PciConfigAccess`.
fn write_pci_u8<A: PciConfigAccess>(
    access: &A,
    addr: crate::pci::PciAddress,
    offset: u16,
    val: u8,
) {
    let aligned = offset & !3;
    let shift = u32::from(offset & 3) * 8;
    let cur = access.read_u32(addr, aligned).unwrap_or(0);
    let updated = (cur & !(0xFFu32 << shift)) | (u32::from(val) << shift);
    access.write_u32(addr, aligned, updated);
}
