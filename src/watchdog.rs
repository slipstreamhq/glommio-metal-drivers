//! Pure-Rust Intel 6300ESB (`i6300esb`) PCIe hardware watchdog timer driver.
//!
//! Supported natively by QEMU/KVM (`-device i6300esb -watchdog-action reset`)
//! and virtualized cloud platforms. Programs the two-stage 20-bit hardware
//! countdown timer (`PRELOAD1` + `PRELOAD2` at ~1 kHz) so an unresponsive or
//! deadlocked unikernel triggers an automatic hardware reset unless
//! [`I6300esbWatchdog::pet`] is called within the configured heartbeat window.

use core::{error::Error, fmt, ptr};

use glommio_metal_hal::{
    acpi::{SbsaWatchdogInfo, WdatEntry, WdatGas, WdatInfo},
    addr::{DirectMapOffset, PhysAddr},
};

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

// ACPI WDAT standard action IDs.
const WDAT_ACTION_RESET: u8 = 0x01;
const WDAT_ACTION_SET_COUNTDOWN: u8 = 0x06;
const WDAT_ACTION_SET_RUNNING: u8 = 0x09;
const WDAT_ACTION_SET_STOPPED: u8 = 0x0B;

// ACPI WDAT instruction opcodes.
const WDAT_INSN_WRITE_VALUE: u8 = 0x02;
const WDAT_INSN_WRITE_COUNTDOWN: u8 = 0x03;
const WDAT_INSN_PRESERVE_REG: u8 = 0x80;

/// ACPI Hardware Watchdog Action Table (`"WDAT"`) driver executing platform
/// watchdog action sequences via MMIO or HAL x86_64 port I/O (zero inline assembly).
#[derive(Debug)]
pub struct AcpiWdatWatchdog {
    info: WdatInfo,
    direct_map: DirectMapOffset,
    heartbeat_secs: u32,
    armed: bool,
    pets: u64,
}

impl AcpiWdatWatchdog {
    /// Initializes and arms an ACPI `WDAT` hardware watchdog with `heartbeat_secs`.
    ///
    /// # Safety
    ///
    /// Any MMIO registers referenced by `info` must be mapped readable/writable
    /// via `direct_map`, and any System I/O registers must be valid CPL 0 ports.
    pub unsafe fn init(
        info: WdatInfo,
        direct_map: DirectMapOffset,
        heartbeat_secs: u32,
    ) -> Result<Self, WatchdogError> {
        let period_ms = info.timer_period_ms.max(1);
        let raw_ticks = u64::from(heartbeat_secs.max(1))
            .saturating_mul(1000)
            .div_ceil(u64::from(period_ms))
            .min(u64::from(u32::MAX)) as u32;
        let ticks = raw_ticks.clamp(info.min_count.max(1), info.max_count.max(1));
        let eff_secs =
            (u64::from(ticks).saturating_mul(u64::from(period_ms)) / 1000).max(1) as u32;

        let mut wdt = Self {
            info,
            direct_map,
            heartbeat_secs: eff_secs,
            armed: false,
            pets: 0,
        };
        // SAFETY: Caller guarantees valid mapped WDAT registers.
        unsafe {
            wdt.run_action(WDAT_ACTION_SET_COUNTDOWN, ticks);
            wdt.run_action(WDAT_ACTION_RESET, ticks);
            wdt.run_action(WDAT_ACTION_SET_RUNNING, 0);
        }
        wdt.armed = true;
        Ok(wdt)
    }

    /// Pets (resets) the ACPI WDAT watchdog countdown timer.
    pub fn pet(&mut self) {
        if !self.armed {
            return;
        }
        // SAFETY: Registers validated at `init`.
        unsafe {
            self.run_action(WDAT_ACTION_RESET, 0);
        }
        self.pets = self.pets.saturating_add(1);
    }

    /// Disables the ACPI WDAT watchdog cleanly before graceful shutdown.
    pub fn disable(&mut self) {
        // SAFETY: Registers validated at `init`.
        unsafe {
            self.run_action(WDAT_ACTION_SET_STOPPED, 0);
        }
        self.armed = false;
    }

    /// Configured heartbeat interval in seconds.
    #[inline]
    pub const fn heartbeat_secs(&self) -> u32 {
        self.heartbeat_secs
    }

    /// Returns `true` if armed.
    #[inline]
    pub const fn is_armed(&self) -> bool {
        self.armed
    }

    /// Total number of [`Self::pet`] calls.
    #[inline]
    pub const fn pet_count(&self) -> u64 {
        self.pets
    }

    unsafe fn run_action(&self, action: u8, param: u32) {
        for entry in self.info.entries() {
            if entry.action != action {
                continue;
            }
            // SAFETY: Caller guarantees valid mapped WDAT registers.
            unsafe { self.exec_entry(entry, param) };
        }
    }

    unsafe fn exec_entry(&self, entry: &WdatEntry, param: u32) {
        let base_op = entry.instruction & !WDAT_INSN_PRESERVE_REG;
        let preserve = (entry.instruction & WDAT_INSN_PRESERVE_REG) != 0;
        let val = match base_op {
            WDAT_INSN_WRITE_VALUE => entry.value,
            WDAT_INSN_WRITE_COUNTDOWN => param,
            _ => return,
        };
        let shifted = (val & entry.mask).wrapping_shl(u32::from(entry.register.bit_offset));
        let mask_shifted = entry.mask.wrapping_shl(u32::from(entry.register.bit_offset));
        let final_val = if preserve {
            // SAFETY: Valid register read.
            let old = unsafe { self.read_gas(entry.register) };
            (old & !mask_shifted) | shifted
        } else {
            shifted
        };
        // SAFETY: Valid register write.
        unsafe { self.write_gas(entry.register, final_val) };
    }

    unsafe fn read_gas(&self, gas: WdatGas) -> u32 {
        match gas.address_space_id {
            // System Memory MMIO
            0 => {
                let Some(phys) = PhysAddr::try_new(gas.address) else {
                    return 0;
                };
                let Some(virt) = self.direct_map.phys_to_virt(phys) else {
                    return 0;
                };
                let addr = virt.as_u64() as usize;
                // SAFETY: Mapped MMIO register.
                unsafe {
                    match gas.access_size {
                        1 => u32::from(ptr::read_volatile(ptr::with_exposed_provenance::<u8>(addr))),
                        2 => u32::from(ptr::read_volatile(ptr::with_exposed_provenance::<u16>(addr))),
                        _ => ptr::read_volatile(ptr::with_exposed_provenance::<u32>(addr)),
                    }
                }
            }
            // System I/O Port (x86_64)
            #[cfg(target_arch = "x86_64")]
            1 => {
                let port = gas.address as u16;
                // SAFETY: Valid x86_64 I/O port via HAL.
                unsafe {
                    match gas.access_size {
                        1 => u32::from(glommio_metal_hal::arch::x86_64::inb(port)),
                        2 => u32::from(glommio_metal_hal::arch::x86_64::inw(port)),
                        _ => glommio_metal_hal::arch::x86_64::inl(port),
                    }
                }
            }
            _ => 0,
        }
    }

    unsafe fn write_gas(&self, gas: WdatGas, val: u32) {
        match gas.address_space_id {
            0 => {
                let Some(phys) = PhysAddr::try_new(gas.address) else {
                    return;
                };
                let Some(virt) = self.direct_map.phys_to_virt(phys) else {
                    return;
                };
                let addr = virt.as_u64() as usize;
                // SAFETY: Mapped MMIO register.
                unsafe {
                    match gas.access_size {
                        1 => ptr::write_volatile(
                            ptr::with_exposed_provenance_mut::<u8>(addr),
                            val as u8,
                        ),
                        2 => ptr::write_volatile(
                            ptr::with_exposed_provenance_mut::<u16>(addr),
                            val as u16,
                        ),
                        _ => ptr::write_volatile(ptr::with_exposed_provenance_mut::<u32>(addr), val),
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            1 => {
                let port = gas.address as u16;
                // SAFETY: Valid x86_64 I/O port via HAL.
                unsafe {
                    match gas.access_size {
                        1 => glommio_metal_hal::arch::x86_64::outb(port, val as u8),
                        2 => glommio_metal_hal::arch::x86_64::outw(port, val as u16),
                        _ => glommio_metal_hal::arch::x86_64::outl(port, val),
                    }
                }
            }
            _ => {}
        }
    }
}

/// ARM SBSA Generic Watchdog MMIO driver (discovered via ACPI `GTDT` Type 1).
#[derive(Debug)]
pub struct ArmSbsaWatchdog {
    refresh_virt: usize,
    control_virt: usize,
    heartbeat_secs: u32,
    armed: bool,
    pets: u64,
}

// SAFETY: Exclusively owns its SBSA refresh and control MMIO frames.
unsafe impl Send for ArmSbsaWatchdog {}

impl ArmSbsaWatchdog {
    const WRR_OFFSET: usize = 0x000;
    const WCS_OFFSET: usize = 0x000;
    const WOR_LO_OFFSET: usize = 0x008;
    const WCS_EN: u32 = 1 << 0;

    /// Computes the SBSA 32-bit `WOR` reload ticks from `heartbeat_secs` and
    /// ARM Generic Timer `cntfrq_hz` (splitting two stages: `WS0` + `WS1` reset).
    #[must_use]
    pub fn compute_wor_ticks(heartbeat_secs: u32, cntfrq_hz: u64) -> u32 {
        let half_secs = u64::from(heartbeat_secs.max(2)) / 2;
        half_secs
            .saturating_mul(cntfrq_hz.max(1))
            .min(u64::from(u32::MAX)) as u32
    }

    /// Initializes and arms the ARM SBSA Generic Watchdog using `info` and
    /// Generic Timer frequency `cntfrq_hz`.
    ///
    /// # Safety
    ///
    /// Both `info.refresh_frame` and `info.control_frame` must be mapped as
    /// `Device-nGnRnE` MMIO via `direct_map`.
    pub unsafe fn init(
        info: SbsaWatchdogInfo,
        direct_map: DirectMapOffset,
        cntfrq_hz: u64,
        heartbeat_secs: u32,
    ) -> Result<Self, WatchdogError> {
        let refresh_virt = direct_map
            .phys_to_virt(info.refresh_frame)
            .ok_or(WatchdogError::InvalidBar)?
            .as_u64() as usize;
        let control_virt = direct_map
            .phys_to_virt(info.control_frame)
            .ok_or(WatchdogError::InvalidBar)?
            .as_u64() as usize;
        let wor = Self::compute_wor_ticks(heartbeat_secs, cntfrq_hz).max(1);

        // SAFETY: Mapped SBSA control & refresh frames.
        unsafe {
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u32>(control_virt + Self::WCS_OFFSET),
                0,
            );
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u32>(control_virt + Self::WOR_LO_OFFSET),
                wor,
            );
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u32>(control_virt + Self::WCS_OFFSET),
                Self::WCS_EN,
            );
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u32>(refresh_virt + Self::WRR_OFFSET),
                0,
            );
        }

        Ok(Self {
            refresh_virt,
            control_virt,
            heartbeat_secs: heartbeat_secs.max(2),
            armed: true,
            pets: 0,
        })
    }

    /// Explicit watchdog refresh (`WRR` write) resetting both SBSA stages.
    #[inline]
    pub fn pet(&mut self) {
        if !self.armed {
            return;
        }
        // SAFETY: Valid mapped SBSA refresh frame.
        unsafe {
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u32>(self.refresh_virt + Self::WRR_OFFSET),
                0,
            );
        }
        self.pets = self.pets.saturating_add(1);
    }

    /// Disarms the SBSA Generic Watchdog cleanly (`WCS.EN = 0`).
    pub fn disable(&mut self) {
        // SAFETY: Valid mapped SBSA control frame.
        unsafe {
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u32>(self.control_virt + Self::WCS_OFFSET),
                0,
            );
        }
        self.armed = false;
    }

    /// Configured heartbeat interval in seconds.
    #[inline]
    pub const fn heartbeat_secs(&self) -> u32 {
        self.heartbeat_secs
    }

    /// Returns `true` if armed.
    #[inline]
    pub const fn is_armed(&self) -> bool {
        self.armed
    }

    /// Total number of [`Self::pet`] calls.
    #[inline]
    pub const fn pet_count(&self) -> u64 {
        self.pets
    }
}

/// Platform-neutral hardware watchdog uniting Intel `i6300esb`, ACPI `WDAT`,
/// and ARM `SBSA` Generic Watchdog timers.
#[derive(Debug)]
pub enum MetalWatchdog {
    /// Intel 6300ESB PCIe watchdog (QEMU/KVM and cloud x86_64).
    I6300esb(I6300esbWatchdog),
    /// ACPI WDAT platform watchdog table (x86_64 and ARM64).
    AcpiWdat(alloc::boxed::Box<AcpiWdatWatchdog>),
    /// ARM SBSA Generic Watchdog (Graviton / Neoverse / QEMU SBSA).
    ArmSbsa(ArmSbsaWatchdog),
}

impl MetalWatchdog {
    /// Pets (resets) whichever hardware watchdog is active.
    #[inline]
    pub fn pet(&mut self) {
        match self {
            Self::I6300esb(w) => w.pet(),
            Self::AcpiWdat(w) => w.pet(),
            Self::ArmSbsa(w) => w.pet(),
        }
    }

    /// Configured watchdog timeout in seconds.
    #[inline]
    pub fn heartbeat_secs(&self) -> u32 {
        match self {
            Self::I6300esb(w) => w.heartbeat_secs(),
            Self::AcpiWdat(w) => w.heartbeat_secs(),
            Self::ArmSbsa(w) => w.heartbeat_secs(),
        }
    }

    /// Returns `true` if the watchdog is armed.
    #[inline]
    pub fn is_armed(&self) -> bool {
        match self {
            Self::I6300esb(w) => w.is_armed(),
            Self::AcpiWdat(w) => w.is_armed(),
            Self::ArmSbsa(w) => w.is_armed(),
        }
    }

    /// Total number of [`Self::pet`] calls performed.
    #[inline]
    pub fn pet_count(&self) -> u64 {
        match self {
            Self::I6300esb(w) => w.pet_count(),
            Self::AcpiWdat(w) => w.pet_count(),
            Self::ArmSbsa(w) => w.pet_count(),
        }
    }
}
