//! VirtIO 1.x Network Device driver (`virtio-net`) with PCIe MSI-X support and
//! zero-copy DMA RX/TX buffer pools.

use alloc::{boxed::Box, vec, vec::Vec};
use core::{
    ptr::{self, NonNull},
    slice,
};

use glommio_metal_hal::{
    addr::{DirectMapOffset, PAGE_SIZE_4K, PhysAddr},
    slab::PageProvider,
};

use crate::{
    pci::{MsixRoute, PciConfigAccess, PciDeviceInfo, VIRTIO_PCI_VENDOR_ID, configure_msix},
    virtio::{
        VIRTIO_MSI_NO_VECTOR, VirtioError, VirtioPciTransport,
        queue::{DescBuf, MAX_QUEUE_SIZE, SplitVirtqueue},
    },
};

/// PCI device ID for modern VirtIO 1.0+ network device.
pub const VIRTIO_NET_DEVICE_ID_MODERN: u16 = 0x1041;
/// PCI device ID for transitional VirtIO network device.
pub const VIRTIO_NET_DEVICE_ID_TRANSITIONAL: u16 = 0x1000;

/// Device has a given MAC address in its device config bytes `0..6`.
const VIRTIO_NET_F_MAC: u64 = 1 << 5;

/// VirtIO 1.0+ network packet header size (`12` bytes when `VIRTIO_F_VERSION_1`).
pub const VIRTIO_NET_HDR_LEN: usize = 12;

/// Maximum Ethernet frame length (1514 B Ethernet header + 1500 B payload + VLAN margin).
pub const MAX_FRAME_LEN: usize = 1536;

/// Per-buffer DMA slot stride (`2048` bytes: fits 12-byte header + full Ethernet frame).
const SLOT_STRIDE: usize = 2048;
const RX_SLOTS: usize = 32;
const TX_SLOTS: usize = 16;

/// Disjoint RX ring and pre-posted DMA buffer pool for [`VirtioNet`].
#[derive(Debug)]
pub struct VirtioNetRx {
    rxq: SplitVirtqueue,
    rx_pool_virt: NonNull<u8>,
    rx_pool_phys: PhysAddr,
    rx_slot_by_desc: [u16; MAX_QUEUE_SIZE as usize],
}

// SAFETY: `VirtioNetRx` exclusively owns its virtqueue and RX DMA pool.
unsafe impl Send for VirtioNetRx {}

impl VirtioNetRx {
    fn post_rx_slot(&mut self, slot: u16) -> Result<(), VirtioError> {
        let phys =
            PhysAddr::new(self.rx_pool_phys.as_u64() + (usize::from(slot) * SLOT_STRIDE) as u64);
        let head = self.rxq.push_chain(&[DescBuf {
            phys,
            len: SLOT_STRIDE as u32,
            device_writable: true,
        }])?;
        self.rx_slot_by_desc[usize::from(head)] = slot;
        Ok(())
    }

    /// Returns `true` if the RX used ring has at least one unconsumed packet.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.rxq.has_used()
    }

    /// Pops one received Ethernet frame directly out of the RX DMA ring with
    /// zero copying and zero heap allocation.
    ///
    /// Dropping the returned [`VirtioRxBuffer`] automatically reposts the DMA
    /// slot back to hardware and rings the RX doorbell.
    pub fn try_recv_zero_copy(&mut self) -> Option<VirtioRxBuffer<'_>> {
        loop {
            let (head, total_len) = self.rxq.pop_used()?;
            let slot = self.rx_slot_by_desc[usize::from(head)];
            let total_len = total_len as usize;

            if total_len > VIRTIO_NET_HDR_LEN {
                let payload_len =
                    (total_len - VIRTIO_NET_HDR_LEN).min(SLOT_STRIDE - VIRTIO_NET_HDR_LEN);
                return Some(VirtioRxBuffer {
                    rx: self,
                    slot,
                    len: payload_len,
                });
            }

            // Degenerate header-only completion: recycle immediately and check next.
            let _ = self.post_rx_slot(slot);
            self.rxq.notify();
        }
    }

    #[cfg(test)]
    pub(crate) unsafe fn from_raw_for_test(
        rxq: SplitVirtqueue,
        rx_pool_virt: NonNull<u8>,
        rx_pool_phys: PhysAddr,
        slots: u16,
    ) -> Self {
        let mut rx = Self {
            rxq,
            rx_pool_virt,
            rx_pool_phys,
            rx_slot_by_desc: [0; MAX_QUEUE_SIZE as usize],
        };
        for slot in 0..slots {
            rx.post_rx_slot(slot).expect("pre-post test RX slot");
        }
        rx
    }
}

/// Zero-copy guard borrowing a received Ethernet frame directly inside the
/// [`VirtioNet`] RX DMA ring.
///
/// Reposts the underlying DMA slot back to the RX virtqueue when dropped.
#[derive(Debug)]
pub struct VirtioRxBuffer<'a> {
    rx: &'a mut VirtioNetRx,
    slot: u16,
    len: usize,
}

impl VirtioRxBuffer<'_> {
    /// Returns the received Ethernet frame bytes (with the 12-byte VirtIO net
    /// header stripped) directly from the DMA RX page.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        let src_off = usize::from(self.slot) * SLOT_STRIDE + VIRTIO_NET_HDR_LEN;
        // SAFETY: `self.slot` was popped from `rxq.used` (with `Acquire` fence)
        // and will not be reposted to hardware until `Drop`.
        unsafe { slice::from_raw_parts(self.rx.rx_pool_virt.as_ptr().add(src_off), self.len) }
    }
}

impl Drop for VirtioRxBuffer<'_> {
    fn drop(&mut self) {
        let _ = self.rx.post_rx_slot(self.slot);
        self.rx.rxq.notify();
    }
}

/// Disjoint TX ring and zero-copy DMA buffer pool for [`VirtioNet`].
#[derive(Debug)]
pub struct VirtioNetTx {
    txq: SplitVirtqueue,
    tx_pool_virt: NonNull<u8>,
    tx_pool_phys: PhysAddr,
    tx_slot_by_desc: [u16; MAX_QUEUE_SIZE as usize],
    tx_free_slots: Vec<u16>,
    /// Pre-allocated fallback scratch buffer used only if TX is full when a
    /// paired `smoltcp` `receive()` `TxToken` is consumed (zero heap alloc).
    tx_drop_scratch: Box<[u8; MAX_FRAME_LEN]>,
    tx_drops: u64,
}

// SAFETY: `VirtioNetTx` exclusively owns its virtqueue and TX DMA pool.
unsafe impl Send for VirtioNetTx {}

struct TxSlotGuard<'a> {
    free_slots: &'a mut Vec<u16>,
    slot: Option<u16>,
}

impl Drop for TxSlotGuard<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            self.free_slots.push(slot);
        }
    }
}

impl VirtioNetTx {
    /// Reclaims any completed TX DMA buffers back to the free pool.
    #[inline]
    pub fn reclaim_tx(&mut self) -> usize {
        let mut reclaimed = 0usize;
        while let Some((head, _)) = self.txq.pop_used() {
            let slot = self.tx_slot_by_desc[usize::from(head)];
            self.tx_free_slots.push(slot);
            reclaimed += 1;
        }
        reclaimed
    }

    /// Returns `true` if at least one TX DMA buffer slot is free (after reclaiming).
    #[inline]
    pub fn has_free_slot(&mut self) -> bool {
        self.reclaim_tx();
        !self.tx_free_slots.is_empty()
    }

    /// Total frames dropped due to TX ring exhaustion or oversized frame length.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.tx_drops
    }

    /// Zero-copy transmit: passes a mutable slice directly inside a free TX DMA
    /// slot to `f`, prepends a zeroed 12-byte `VirtioNetHdr`, submits the DMA
    /// descriptor, and rings the TX doorbell.
    ///
    /// If the TX ring is momentarily full (possible only when invoked through a
    /// paired `smoltcp` `receive()` token), `f` writes into a pre-allocated
    /// scratch buffer with zero heap allocation and increments [`Self::tx_drops`].
    pub fn send_in_place<R, F>(&mut self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        self.reclaim_tx();
        let valid_len = len > 0 && VIRTIO_NET_HDR_LEN + len <= SLOT_STRIDE;
        let maybe_slot = if valid_len {
            self.tx_free_slots.pop()
        } else {
            None
        };

        if let Some(slot) = maybe_slot {
            let off = usize::from(slot) * SLOT_STRIDE;
            let mut guard = TxSlotGuard {
                free_slots: &mut self.tx_free_slots,
                slot: Some(slot),
            };
            // SAFETY: `slot` is exclusively owned in `tx_pool_virt` until pushed to `txq`.
            let result = unsafe {
                let dst = self.tx_pool_virt.as_ptr().add(off);
                ptr::write_bytes(dst, 0, VIRTIO_NET_HDR_LEN);
                let frame_slice = slice::from_raw_parts_mut(dst.add(VIRTIO_NET_HDR_LEN), len);
                f(frame_slice)
            };

            let phys = PhysAddr::new(self.tx_pool_phys.as_u64() + off as u64);
            match self.txq.push_chain(&[DescBuf {
                phys,
                len: (VIRTIO_NET_HDR_LEN + len) as u32,
                device_writable: false,
            }]) {
                Ok(head) => {
                    guard.slot = None;
                    self.tx_slot_by_desc[usize::from(head)] = slot;
                    self.txq.notify();
                }
                Err(_) => {
                    self.tx_drops = self.tx_drops.saturating_add(1);
                }
            }
            result
        } else {
            self.tx_drops = self.tx_drops.saturating_add(1);
            if len <= self.tx_drop_scratch.len() {
                f(&mut self.tx_drop_scratch[..len])
            } else {
                let mut oversized = vec![0u8; len];
                f(&mut oversized)
            }
        }
    }

    /// Non-blocking transmit copying `frame` into a free TX DMA slot.
    pub fn send(&mut self, frame: &[u8]) -> Result<(), VirtioError> {
        if frame.is_empty() || VIRTIO_NET_HDR_LEN + frame.len() > SLOT_STRIDE {
            return Err(VirtioError::InvalidRequest);
        }
        self.reclaim_tx();
        let slot = self.tx_free_slots.pop().ok_or(VirtioError::QueueFull)?;
        let off = usize::from(slot) * SLOT_STRIDE;

        // SAFETY: `slot` is exclusively owned in `tx_pool_virt` until `txq.pop_used`.
        unsafe {
            let dst = self.tx_pool_virt.as_ptr().add(off);
            ptr::write_bytes(dst, 0, VIRTIO_NET_HDR_LEN);
            ptr::copy_nonoverlapping(frame.as_ptr(), dst.add(VIRTIO_NET_HDR_LEN), frame.len());
        }

        let phys = PhysAddr::new(self.tx_pool_phys.as_u64() + off as u64);
        let head = match self.txq.push_chain(&[DescBuf {
            phys,
            len: (VIRTIO_NET_HDR_LEN + frame.len()) as u32,
            device_writable: false,
        }]) {
            Ok(h) => h,
            Err(e) => {
                self.tx_free_slots.push(slot);
                return Err(e);
            }
        };
        self.tx_slot_by_desc[usize::from(head)] = slot;
        self.txq.notify();
        Ok(())
    }

    #[cfg(test)]
    pub(crate) unsafe fn from_raw_for_test(
        txq: SplitVirtqueue,
        tx_pool_virt: NonNull<u8>,
        tx_pool_phys: PhysAddr,
        slots: u16,
    ) -> Self {
        let mut tx_free_slots = Vec::with_capacity(usize::from(slots));
        for s in (0..slots).rev() {
            tx_free_slots.push(s);
        }
        Self {
            txq,
            tx_pool_virt,
            tx_pool_phys,
            tx_slot_by_desc: [0; MAX_QUEUE_SIZE as usize],
            tx_free_slots,
            tx_drop_scratch: Box::new([0u8; MAX_FRAME_LEN]),
            tx_drops: 0,
        }
    }
}

/// Pure-Rust VirtIO 1.x network driver with pre-posted DMA RX rings,
/// zero-copy DMA RX/TX pools, and optional PCIe MSI-X RX interrupts.
#[derive(Debug)]
pub struct VirtioNet {
    mac: [u8; 6],
    msix_enabled: bool,
    rx: VirtioNetRx,
    tx: VirtioNetTx,
}

impl VirtioNet {
    /// Returns `true` if `dev` is a VirtIO network PCI device (modern or transitional).
    #[inline]
    pub const fn matches(dev: &PciDeviceInfo) -> bool {
        dev.vendor_id == VIRTIO_PCI_VENDOR_ID
            && (dev.device_id == VIRTIO_NET_DEVICE_ID_MODERN
                || dev.device_id == VIRTIO_NET_DEVICE_ID_TRANSITIONAL)
    }

    /// Initializes a poll-mode [`VirtioNet`] device on `dev`, allocates DMA
    /// RX/TX rings from `pages`, pre-posts all RX buffers, and sets `DRIVER_OK`.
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
        // SAFETY: Caller guarantees mapped MMIO BARs.
        unsafe { Self::init_with_msix(access, dev, direct_map, pages, None) }
    }

    /// Initializes a [`VirtioNet`] device on `dev` and, when `rx_msix` is
    /// `Some(route)`, enables PCIe MSI-X and binds the RX virtqueue (queue 0)
    /// to `route` before asserting `QUEUE_ENABLE` and `DRIVER_OK`.
    ///
    /// Falls back cleanly to poll mode (`msix_enabled() == false`) if the PCI
    /// function does not advertise MSI-X.
    ///
    /// # Safety
    ///
    /// `dev`'s memory BARs (including its MSI-X vector table BAR when `rx_msix`
    /// is `Some`) must be mapped writable as uncacheable MMIO via `direct_map`,
    /// and an IDT handler must already be installed at `route.cpu_vector`.
    pub unsafe fn init_with_msix<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        dev: &PciDeviceInfo,
        direct_map: DirectMapOffset,
        pages: &mut P,
        rx_msix: Option<MsixRoute>,
    ) -> Result<Self, VirtioError> {
        if !Self::matches(dev) {
            return Err(VirtioError::NotModernVirtio);
        }
        // SAFETY: Caller guarantees mapped MMIO BARs.
        let transport = unsafe { VirtioPciTransport::from_pci(access, dev, direct_map)? };
        let negotiated = transport.begin_init(VIRTIO_NET_F_MAC)?;

        let mut mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
        if (negotiated & VIRTIO_NET_F_MAC) != 0 {
            for (i, byte) in mac.iter_mut().enumerate() {
                *byte = transport
                    .read_device_cfg_u8(i)
                    .ok_or(VirtioError::MissingCapability)?;
            }
        }

        // Enable PCIe MSI-X before programming `QUEUE_MSIX_VECTOR` (VirtIO 1.2 4.1.5.1.3).
        let mut rx_msix_entry = None;
        if let Some(route) = rx_msix {
            // SAFETY: Caller guarantees mapped MSI-X BAR and installed IDT stub.
            if unsafe { configure_msix(access, dev, direct_map, &[(0, route)]) }.is_ok() {
                let _ = transport.set_config_msix_vector(VIRTIO_MSI_NO_VECTOR);
                rx_msix_entry = Some(0);
            }
        }

        let rxq = SplitVirtqueue::new_with_msix(&transport, 0, pages, rx_msix_entry)?;
        let txq = SplitVirtqueue::new_with_msix(&transport, 1, pages, None)?;

        let rx_pages = (RX_SLOTS * SLOT_STRIDE).div_ceil(PAGE_SIZE_4K as usize);
        let tx_pages = (TX_SLOTS * SLOT_STRIDE).div_ceil(PAGE_SIZE_4K as usize);
        let (rx_pool_virt, rx_pool_phys) = pages
            .alloc_pages(rx_pages)
            .ok_or(VirtioError::OutOfMemory)?;
        let (tx_pool_virt, tx_pool_phys) = pages
            .alloc_pages(tx_pages)
            .ok_or(VirtioError::OutOfMemory)?;
        // SAFETY: Freshly allocated exclusive DMA pools.
        unsafe {
            ptr::write_bytes(rx_pool_virt.as_ptr(), 0, rx_pages * (PAGE_SIZE_4K as usize));
            ptr::write_bytes(tx_pool_virt.as_ptr(), 0, tx_pages * (PAGE_SIZE_4K as usize));
        }

        let mut tx_free_slots = Vec::with_capacity(TX_SLOTS);
        for s in (0..TX_SLOTS as u16).rev() {
            tx_free_slots.push(s);
        }

        let mut net = Self {
            mac,
            msix_enabled: rx_msix_entry.is_some(),
            rx: VirtioNetRx {
                rxq,
                rx_pool_virt,
                rx_pool_phys,
                rx_slot_by_desc: [0; MAX_QUEUE_SIZE as usize],
            },
            tx: VirtioNetTx {
                txq,
                tx_pool_virt,
                tx_pool_phys,
                tx_slot_by_desc: [0; MAX_QUEUE_SIZE as usize],
                tx_free_slots,
                tx_drop_scratch: Box::new([0u8; MAX_FRAME_LEN]),
                tx_drops: 0,
            },
        };

        // Pre-post RX buffers before enabling DRIVER_OK, then ring RX doorbell.
        let post_count = RX_SLOTS.min(usize::from(net.rx.rxq.size()));
        for slot in 0..post_count as u16 {
            net.rx.post_rx_slot(slot)?;
        }
        transport.finish_init();
        net.rx.rxq.notify();

        Ok(net)
    }

    /// Returns the 6-byte Ethernet MAC address of this NIC.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        self.mac
    }

    /// Returns `true` if PCIe MSI-X interrupts are active for the RX queue.
    #[inline]
    pub const fn msix_enabled(&self) -> bool {
        self.msix_enabled
    }

    /// Returns `true` if the RX used ring has at least one unconsumed packet.
    #[inline]
    pub fn has_rx_pending(&self) -> bool {
        self.rx.has_pending()
    }

    /// Arms RX MSI-X interrupts (clears `VRING_AVAIL_F_NO_INTERRUPT` + `SeqCst`)
    /// right before checking [`Self::has_rx_pending`] and halting.
    #[inline]
    pub fn arm_rx_irq(&self) {
        if self.msix_enabled {
            self.rx.rxq.enable_interrupts();
        }
    }

    /// Suppresses RX MSI-X interrupts (`VRING_AVAIL_F_NO_INTERRUPT = 1`) during
    /// NAPI packet drain bursts.
    #[inline]
    pub fn disarm_rx_irq(&self) {
        if self.msix_enabled {
            self.rx.rxq.disable_interrupts();
        }
    }

    /// Total frames dropped due to TX queue exhaustion.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.tx.tx_drops()
    }

    /// Reclaims any completed TX DMA buffers back to the free pool.
    #[inline]
    pub fn reclaim_tx(&mut self) -> usize {
        self.tx.reclaim_tx()
    }

    /// Pops one received frame zero-copy along with a disjoint mutable handle
    /// to the TX ring (matching `smoltcp::phy::Device::receive`).
    #[inline]
    pub fn receive_zero_copy(&mut self) -> Option<(VirtioRxBuffer<'_>, &mut VirtioNetTx)> {
        let rx_buf = self.rx.try_recv_zero_copy()?;
        Some((rx_buf, &mut self.tx))
    }

    /// Returns a mutable TX handle if at least one TX DMA slot is free.
    #[inline]
    pub fn transmit_handle(&mut self) -> Option<&mut VirtioNetTx> {
        self.tx.has_free_slot().then_some(&mut self.tx)
    }

    /// Non-blocking receive: polls the RX used ring, copies one Ethernet frame
    /// (with the 12-byte VirtIO net header stripped) into `out`, and
    /// immediately reposts the RX DMA buffer.
    ///
    /// Returns `Some(frame_len)` if a frame was received, or `None` if empty.
    pub fn try_recv(&mut self, out: &mut [u8]) -> Option<usize> {
        loop {
            let buf = self.rx.try_recv_zero_copy()?;
            let slice = buf.as_slice();
            if slice.len() <= out.len() {
                out[..slice.len()].copy_from_slice(slice);
                return Some(slice.len());
            }
            // Oversized frame: `buf` drops and reposts the slot; try next frame.
        }
    }

    /// Non-blocking transmit: submits an Ethernet frame (prepended with a zeroed
    /// 12-byte `VirtioNetHdr`) to the TX virtqueue and rings the TX doorbell.
    #[inline]
    pub fn send(&mut self, frame: &[u8]) -> Result<(), VirtioError> {
        self.tx.send(frame)
    }
}
