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

/// Device handles packets with partial TX L4 checksums (`VIRTIO_NET_HDR_F_NEEDS_CSUM`).
const VIRTIO_NET_F_CSUM: u64 = 1 << 0;
/// Device has a given MAC address in its device config bytes `0..6`.
const VIRTIO_NET_F_MAC: u64 = 1 << 5;
/// Device provides a control virtqueue (`2 * max_virtqueue_pairs`).
const VIRTIO_NET_F_CTRL_VQ: u64 = 1 << 17;
/// Device supports multi-queue RX/TX pairs (`max_virtqueue_pairs` at cfg offset 8).
const VIRTIO_NET_F_MQ: u64 = 1 << 22;

const VIRTIO_NET_HDR_F_NEEDS_CSUM: u8 = 1;
const VIRTIO_NET_CTRL_MQ: u8 = 4;
const VIRTIO_NET_CTRL_MQ_VQ_PAIRS_SET: u8 = 0;
const VIRTIO_NET_OK: u8 = 0;

/// VirtIO 1.0+ network packet header size (`12` bytes when `VIRTIO_F_VERSION_1`).
pub const VIRTIO_NET_HDR_LEN: usize = 12;

/// Maximum Ethernet frame length (1514 B Ethernet header + 1500 B payload + VLAN margin).
pub const MAX_FRAME_LEN: usize = 1536;

/// Per-buffer DMA slot stride (`2048` bytes: fits 12-byte header + full Ethernet frame).
const SLOT_STRIDE: usize = 2048;
/// Pre-posted RX DMA buffer slots per queue (matches `MAX_QUEUE_SIZE = 128`).
const RX_SLOTS: usize = 128;
/// Pre-allocated TX DMA buffer slots per queue (matches `MAX_QUEUE_SIZE = 128`).
const TX_SLOTS: usize = 128;

/// Populates a 12-byte `VirtioNetHdr` for hardware/hypervisor TX TCP/UDP
/// checksum offload (`VIRTIO_NET_F_CSUM`) in O(1) time by seeding the L4
/// checksum field with the uninverted IPv4 or IPv6 pseudo-header sum
/// (VirtIO 1.2 §5.1.6.2, RFC 8200 §8.1).
///
/// Returns a zeroed header for non-IP, fragmented, ICMP/ICMPv6, or non-TCP/UDP
/// frames.
pub(crate) fn prepare_virtio_tx_csum_hdr(frame: &mut [u8]) -> [u8; VIRTIO_NET_HDR_LEN] {
    let mut hdr = [0u8; VIRTIO_NET_HDR_LEN];
    if frame.len() < 14 {
        return hdr;
    }
    let ethertype = u16::from_be_bytes([frame[12], frame[13]]);
    match ethertype {
        0x0800 => {
            // Minimum Ethernet (14) + IPv4 (20) header.
            if frame.len() < 34 {
                return hdr;
            }
            let ver = frame[14] >> 4;
            let ihl = usize::from(frame[14] & 0x0F) * 4;
            if ver != 4 || ihl < 20 || 14 + ihl > frame.len() {
                return hdr;
            }
            // Skip fragmented IPv4 packets (MF flag or non-zero fragment offset).
            let flags_frag = u16::from_be_bytes([frame[20], frame[21]]);
            if (flags_frag & 0x3FFF) != 0 {
                return hdr;
            }
            let ip_total_len = usize::from(u16::from_be_bytes([frame[16], frame[17]]));
            if ip_total_len < ihl || 14 + ip_total_len > frame.len() {
                return hdr;
            }
            let csum_start = 14 + ihl;
            let l4_len = ip_total_len - ihl;
            let proto = frame[23];
            let csum_offset: usize = match proto {
                6 if l4_len >= 20 => 16, // TCP checksum offset
                17 if l4_len >= 8 => 6,  // UDP checksum offset
                _ => return hdr,
            };

            // Uninverted 16-bit one's-complement sum of the 12-byte IPv4 pseudo-header.
            let mut sum = u32::from(u16::from_be_bytes([frame[26], frame[27]]))
                + u32::from(u16::from_be_bytes([frame[28], frame[29]]))
                + u32::from(u16::from_be_bytes([frame[30], frame[31]]))
                + u32::from(u16::from_be_bytes([frame[32], frame[33]]))
                + u32::from(proto)
                + (l4_len as u32);
            while (sum >> 16) != 0 {
                sum = (sum & 0xFFFF) + (sum >> 16);
            }
            let seed = (sum as u16).to_be_bytes();
            frame[csum_start + csum_offset] = seed[0];
            frame[csum_start + csum_offset + 1] = seed[1];

            hdr[0] = VIRTIO_NET_HDR_F_NEEDS_CSUM;
            hdr[6..8].copy_from_slice(&(csum_start as u16).to_le_bytes());
            hdr[8..10].copy_from_slice(&(csum_offset as u16).to_le_bytes());
            hdr
        }
        0x86DD => {
            // Minimum Ethernet (14) + fixed IPv6 (40) header.
            if frame.len() < 54 || (frame[14] >> 4) != 6 {
                return hdr;
            }
            let payload_len = usize::from(u16::from_be_bytes([frame[18], frame[19]]));
            let csum_start = 54usize;
            if csum_start + payload_len > frame.len() {
                return hdr;
            }
            let next_hdr = frame[20];
            let csum_offset: usize = match next_hdr {
                6 if payload_len >= 20 => 16, // TCP checksum offset
                17 if payload_len >= 8 => 6,  // UDP checksum offset
                _ => return hdr,
            };

            // Uninverted 16-bit one's-complement sum of the 40-byte IPv6 pseudo-header
            // (src 16B + dst 16B + upper-layer length + next header).
            let mut sum = (payload_len as u32) + u32::from(next_hdr);
            let mut off = 22usize;
            while off < 54 {
                sum += u32::from(u16::from_be_bytes([frame[off], frame[off + 1]]));
                off += 2;
            }
            while (sum >> 16) != 0 {
                sum = (sum & 0xFFFF) + (sum >> 16);
            }
            let seed = (sum as u16).to_be_bytes();
            frame[csum_start + csum_offset] = seed[0];
            frame[csum_start + csum_offset + 1] = seed[1];

            hdr[0] = VIRTIO_NET_HDR_F_NEEDS_CSUM;
            hdr[6..8].copy_from_slice(&(csum_start as u16).to_le_bytes());
            hdr[8..10].copy_from_slice(&(csum_offset as u16).to_le_bytes());
            hdr
        }
        _ => hdr,
    }
}

/// Number of RX descriptor refills accumulated before ringing the RX MMIO
/// doorbell under steady-state load (the 128-slot RX ring already has `avail.idx`
/// published in guest RAM with a release fence on every refill).
const RX_REFILL_DOORBELL_THRESHOLD: u16 = 16;

/// Disjoint RX ring and pre-posted DMA buffer pool for [`VirtioNet`].
#[derive(Debug)]
pub struct VirtioNetRx {
    rxq: SplitVirtqueue,
    rx_pool_virt: NonNull<u8>,
    rx_pool_phys: PhysAddr,
    rx_slot_by_desc: [u16; MAX_QUEUE_SIZE as usize],
    defer_doorbell: bool,
    rx_refills_pending: u16,
    doorbell_rings: u64,
    rx_packets: u64,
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

    #[inline]
    fn notify_or_defer(&mut self) {
        self.rx_refills_pending = self.rx_refills_pending.saturating_add(1);
        if !self.defer_doorbell {
            self.flush_doorbell();
        }
    }

    #[inline]
    fn flush_doorbell(&mut self) {
        let low_water = self.rxq.free_count() >= usize::from(self.rxq.size()) / 4;
        if self.rx_refills_pending >= RX_REFILL_DOORBELL_THRESHOLD
            || (self.rx_refills_pending > 0 && low_water)
        {
            self.rx_refills_pending = 0;
            self.rxq.notify();
            self.doorbell_rings = self.doorbell_rings.saturating_add(1);
        }
    }

    #[inline]
    fn flush_doorbell_force(&mut self) {
        if self.rx_refills_pending > 0 {
            self.rx_refills_pending = 0;
            self.rxq.notify();
            self.doorbell_rings = self.doorbell_rings.saturating_add(1);
        }
    }

    /// Pops one received Ethernet frame directly out of the RX DMA ring with
    /// zero copying and zero heap allocation.
    ///
    /// Dropping the returned [`VirtioRxBuffer`] automatically reposts the DMA
    /// slot back to hardware (and rings or batches the RX doorbell).
    pub fn try_recv_zero_copy(&mut self) -> Option<VirtioRxBuffer<'_>> {
        loop {
            let (head, total_len) = self.rxq.pop_used()?;
            let slot = self.rx_slot_by_desc[usize::from(head)];
            let total_len = total_len as usize;

            if total_len > VIRTIO_NET_HDR_LEN {
                let payload_len =
                    (total_len - VIRTIO_NET_HDR_LEN).min(SLOT_STRIDE - VIRTIO_NET_HDR_LEN);
                self.rx_packets = self.rx_packets.saturating_add(1);
                return Some(VirtioRxBuffer {
                    rx: self,
                    slot,
                    len: payload_len,
                });
            }

            // Degenerate header-only completion: recycle immediately and check next.
            let _ = self.post_rx_slot(slot);
            self.notify_or_defer();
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
            defer_doorbell: false,
            rx_refills_pending: 0,
            doorbell_rings: 0,
            rx_packets: 0,
        };
        for slot in 0..slots {
            rx.post_rx_slot(slot).expect("pre-post test RX slot");
        }
        rx
    }

    #[cfg(test)]
    pub(crate) const fn doorbell_rings_for_test(&self) -> u64 {
        self.doorbell_rings
    }

    #[cfg(test)]
    pub(crate) fn flush_doorbell_force_for_test(&mut self) {
        self.flush_doorbell_force();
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
        self.rx.notify_or_defer();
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
    tx_csum_offload: bool,
    defer_doorbell: bool,
    doorbell_dirty: bool,
    doorbell_rings: u64,
    tx_packets: u64,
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
        if self.tx_free_slots.is_empty() && self.doorbell_dirty {
            self.flush_doorbell();
            self.reclaim_tx();
        }
        !self.tx_free_slots.is_empty()
    }

    /// Total frames dropped due to TX ring exhaustion or oversized frame length.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.tx_drops
    }

    #[inline]
    fn notify_or_defer(&mut self) {
        if self.defer_doorbell {
            self.doorbell_dirty = true;
        } else {
            self.txq.notify();
            self.doorbell_rings = self.doorbell_rings.saturating_add(1);
        }
    }

    #[inline]
    fn flush_doorbell(&mut self) {
        if self.doorbell_dirty {
            self.doorbell_dirty = false;
            self.txq.notify();
            self.doorbell_rings = self.doorbell_rings.saturating_add(1);
        }
    }

    /// Zero-copy transmit: passes a mutable slice directly inside a free TX DMA
    /// slot to `f`, populates the 12-byte `VirtioNetHdr` (including O(1) L4 TX
    /// checksum offload when `VIRTIO_NET_F_CSUM` was negotiated), submits the
    /// DMA descriptor, and rings or batches the TX doorbell.
    ///
    /// If the TX ring is momentarily full (possible only when invoked through a
    /// paired `smoltcp` `receive()` token), `f` writes into a pre-allocated
    /// scratch buffer with zero heap allocation and increments [`Self::tx_drops`].
    pub fn send_in_place<R, F>(&mut self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        self.reclaim_tx();
        if self.tx_free_slots.is_empty() && self.doorbell_dirty {
            self.flush_doorbell();
            self.reclaim_tx();
        }
        let valid_len = len > 0 && VIRTIO_NET_HDR_LEN + len <= SLOT_STRIDE;
        let maybe_slot = if valid_len {
            self.tx_free_slots.pop()
        } else {
            None
        };

        if let Some(slot) = maybe_slot {
            let off = usize::from(slot) * SLOT_STRIDE;
            let tx_csum = self.tx_csum_offload;
            let mut guard = TxSlotGuard {
                free_slots: &mut self.tx_free_slots,
                slot: Some(slot),
            };
            // SAFETY: `slot` is exclusively owned in `tx_pool_virt` until pushed to `txq`.
            let result = unsafe {
                let dst = self.tx_pool_virt.as_ptr().add(off);
                let frame_slice = slice::from_raw_parts_mut(dst.add(VIRTIO_NET_HDR_LEN), len);
                let res = f(frame_slice);
                if tx_csum {
                    let hdr = prepare_virtio_tx_csum_hdr(frame_slice);
                    ptr::copy_nonoverlapping(hdr.as_ptr(), dst, VIRTIO_NET_HDR_LEN);
                } else {
                    ptr::write_bytes(dst, 0, VIRTIO_NET_HDR_LEN);
                }
                res
            };

            let phys = PhysAddr::new(self.tx_pool_phys.as_u64() + off as u64);
            let pushed = self.txq.push_chain(&[DescBuf {
                phys,
                len: (VIRTIO_NET_HDR_LEN + len) as u32,
                device_writable: false,
            }]);
            match pushed {
                Ok(head) => {
                    guard.slot = None;
                    drop(guard);
                    self.tx_slot_by_desc[usize::from(head)] = slot;
                    self.tx_packets = self.tx_packets.saturating_add(1);
                    self.notify_or_defer();
                }
                Err(_) => {
                    drop(guard);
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
        if self.tx_free_slots.is_empty() && self.doorbell_dirty {
            self.flush_doorbell();
            self.reclaim_tx();
        }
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
        self.tx_packets = self.tx_packets.saturating_add(1);
        self.notify_or_defer();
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
            tx_csum_offload: false,
            defer_doorbell: false,
            doorbell_dirty: false,
            doorbell_rings: 0,
            tx_packets: 0,
        }
    }
}

/// Pure-Rust VirtIO 1.x network driver with pre-posted DMA RX rings,
/// zero-copy DMA RX/TX pools, multi-queue (`VIRTIO_NET_F_MQ`) support, and
/// optional PCIe MSI-X RX interrupts.
#[derive(Debug)]
pub struct VirtioNet {
    mac: [u8; 6],
    queue_index: u16,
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

    /// Inspects the VirtIO-Net device's advertised maximum RX/TX queue pairs
    /// (`VIRTIO_NET_F_MQ` + `VIRTIO_NET_F_CTRL_VQ`) without resetting the device.
    ///
    /// Returns `1` on single-queue devices.
    ///
    /// # Safety
    ///
    /// `dev`'s memory BARs must be mapped readable as MMIO via `direct_map`.
    pub unsafe fn probe_max_queues<A: PciConfigAccess>(
        access: &A,
        dev: &PciDeviceInfo,
        direct_map: DirectMapOffset,
    ) -> u16 {
        if !Self::matches(dev) {
            return 1;
        }
        // SAFETY: Caller guarantees mapped MMIO BARs.
        let Ok(transport) = (unsafe { VirtioPciTransport::from_pci(access, dev, direct_map) })
        else {
            return 1;
        };
        let feats = transport.read_device_features();
        if (feats & (VIRTIO_NET_F_MQ | VIRTIO_NET_F_CTRL_VQ))
            == (VIRTIO_NET_F_MQ | VIRTIO_NET_F_CTRL_VQ)
        {
            transport.read_device_cfg_u16(8).unwrap_or(1).max(1)
        } else {
            1
        }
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

    /// Initializes a single-queue [`VirtioNet`] device on `dev` and, when
    /// `rx_msix` is `Some(route)`, enables PCIe MSI-X on queue 0.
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
        let routes_buf;
        let routes: &[MsixRoute] = match rx_msix {
            Some(r) => {
                routes_buf = [r];
                &routes_buf
            }
            None => &[],
        };
        // SAFETY: Caller upholds MMIO BAR and IDT contracts.
        let mut queues =
            unsafe { Self::init_multi_queue(access, dev, direct_map, pages, 1, routes) }?;
        Ok(queues.remove(0))
    }

    /// Initializes up to `desired_queues` independent per-core [`VirtioNet`]
    /// RX/TX queue pairs (`VIRTIO_NET_F_MQ` + `VIRTIO_NET_F_CTRL_VQ`) with
    /// optional per-queue PCIe MSI-X routes (`rx_msix_routes[i]` -> RX queue `2*i`).
    ///
    /// Gracefully falls back to 1 queue pair if the hypervisor does not
    /// advertise `VIRTIO_NET_F_MQ` + `VIRTIO_NET_F_CTRL_VQ`, and falls back to
    /// poll mode if MSI-X is unavailable.
    ///
    /// # Safety
    ///
    /// `dev`'s memory BARs (and MSI-X vector table BAR when `rx_msix_routes` is
    /// non-empty) must be mapped writable as uncacheable MMIO via `direct_map`,
    /// and valid IDT handlers must be installed for every vector in
    /// `rx_msix_routes`.
    pub unsafe fn init_multi_queue<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        dev: &PciDeviceInfo,
        direct_map: DirectMapOffset,
        pages: &mut P,
        desired_queues: u16,
        rx_msix_routes: &[MsixRoute],
    ) -> Result<Vec<Self>, VirtioError> {
        if !Self::matches(dev) {
            return Err(VirtioError::NotModernVirtio);
        }
        let desired = desired_queues.max(1);
        // SAFETY: Caller guarantees mapped MMIO BARs.
        let transport = unsafe { VirtioPciTransport::from_pci(access, dev, direct_map)? };
        let req_features = if desired > 1 {
            VIRTIO_NET_F_CSUM | VIRTIO_NET_F_MAC | VIRTIO_NET_F_CTRL_VQ | VIRTIO_NET_F_MQ
        } else {
            VIRTIO_NET_F_CSUM | VIRTIO_NET_F_MAC
        };
        let negotiated = transport.begin_init(req_features)?;
        let tx_csum_offload = (negotiated & VIRTIO_NET_F_CSUM) != 0;

        let mut mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
        if (negotiated & VIRTIO_NET_F_MAC) != 0 {
            for (i, byte) in mac.iter_mut().enumerate() {
                *byte = transport
                    .read_device_cfg_u8(i)
                    .ok_or(VirtioError::MissingCapability)?;
            }
        }

        let mq_negotiated = (negotiated & (VIRTIO_NET_F_MQ | VIRTIO_NET_F_CTRL_VQ))
            == (VIRTIO_NET_F_MQ | VIRTIO_NET_F_CTRL_VQ);
        let max_pairs = if mq_negotiated {
            transport.read_device_cfg_u16(8).unwrap_or(1).max(1)
        } else {
            1
        };
        let active_pairs = if mq_negotiated {
            desired.min(max_pairs).max(1)
        } else {
            1
        };

        // Enable PCIe MSI-X before programming `QUEUE_MSIX_VECTOR` (VirtIO 1.2 §4.1.5.1.3).
        let mut msix_entries: Vec<Option<u16>> = vec![None; usize::from(active_pairs)];
        if !rx_msix_routes.is_empty() {
            let count = rx_msix_routes.len().min(usize::from(active_pairs));
            let mut pairs: Vec<(u16, MsixRoute)> = Vec::with_capacity(count);
            for (i, &route) in rx_msix_routes.iter().take(count).enumerate() {
                pairs.push((i as u16, route));
            }
            // SAFETY: Caller guarantees mapped MSI-X BAR and installed IDT stubs.
            if unsafe { configure_msix(access, dev, direct_map, &pairs) }.is_ok() {
                let _ = transport.set_config_msix_vector(VIRTIO_MSI_NO_VECTOR);
                for (i, slot) in msix_entries.iter_mut().take(count).enumerate() {
                    *slot = Some(i as u16);
                }
            }
        }

        let rx_pages = (RX_SLOTS * SLOT_STRIDE).div_ceil(PAGE_SIZE_4K as usize);
        let tx_pages = (TX_SLOTS * SLOT_STRIDE).div_ceil(PAGE_SIZE_4K as usize);
        let mut queues = Vec::with_capacity(usize::from(active_pairs));

        for i in 0..active_pairs {
            let rx_idx = i * 2;
            let tx_idx = i * 2 + 1;
            let rx_msix = msix_entries[usize::from(i)];
            let rxq = SplitVirtqueue::new_with_msix(&transport, rx_idx, pages, rx_msix)?;
            let txq = SplitVirtqueue::new_with_msix(&transport, tx_idx, pages, None)?;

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

            let tx_slot_count = TX_SLOTS.min(usize::from(txq.size()));
            let mut tx_free_slots = Vec::with_capacity(tx_slot_count);
            for s in (0..tx_slot_count as u16).rev() {
                tx_free_slots.push(s);
            }

            let mut net = Self {
                mac,
                queue_index: i,
                msix_enabled: rx_msix.is_some(),
                rx: VirtioNetRx {
                    rxq,
                    rx_pool_virt,
                    rx_pool_phys,
                    rx_slot_by_desc: [0; MAX_QUEUE_SIZE as usize],
                    defer_doorbell: false,
                    rx_refills_pending: 0,
                    doorbell_rings: 0,
                    rx_packets: 0,
                },
                tx: VirtioNetTx {
                    txq,
                    tx_pool_virt,
                    tx_pool_phys,
                    tx_slot_by_desc: [0; MAX_QUEUE_SIZE as usize],
                    tx_free_slots,
                    tx_drop_scratch: Box::new([0u8; MAX_FRAME_LEN]),
                    tx_drops: 0,
                    tx_csum_offload,
                    defer_doorbell: false,
                    doorbell_dirty: false,
                    doorbell_rings: 0,
                    tx_packets: 0,
                },
            };

            let post_count = RX_SLOTS.min(usize::from(net.rx.rxq.size()));
            for slot in 0..post_count as u16 {
                net.rx.post_rx_slot(slot)?;
            }
            queues.push(net);
        }

        // Control VQ resides at queue index `2 * max_pairs` per VirtIO 1.2 §5.1.2.
        let mut ctrl_vq = if active_pairs > 1 {
            Some(SplitVirtqueue::new_with_msix(
                &transport,
                max_pairs * 2,
                pages,
                None,
            )?)
        } else {
            None
        };

        transport.finish_init();

        // Enable `active_pairs` via `VIRTIO_NET_CTRL_MQ_VQ_PAIRS_SET`.
        if let Some(ctrl) = &mut ctrl_vq {
            let mut mq_ok = false;
            if let Some((cmd_virt, cmd_phys)) = pages.alloc_pages(1) {
                // Layout inside 4 KiB page: [0..2] hdr, [16..18] vq_pairs, [32] ack.
                let pair_le = active_pairs.to_le_bytes();
                // SAFETY: Freshly allocated exclusive 4 KiB DMA page.
                unsafe {
                    ptr::write_bytes(cmd_virt.as_ptr(), 0, PAGE_SIZE_4K as usize);
                    ptr::write_volatile(cmd_virt.as_ptr(), VIRTIO_NET_CTRL_MQ);
                    ptr::write_volatile(cmd_virt.as_ptr().add(1), VIRTIO_NET_CTRL_MQ_VQ_PAIRS_SET);
                    ptr::write_volatile(cmd_virt.as_ptr().add(16), pair_le[0]);
                    ptr::write_volatile(cmd_virt.as_ptr().add(17), pair_le[1]);
                    ptr::write_volatile(cmd_virt.as_ptr().add(32), 0xFFu8);
                }
                if ctrl
                    .push_chain(&[
                        DescBuf {
                            phys: cmd_phys,
                            len: 2,
                            device_writable: false,
                        },
                        DescBuf {
                            phys: PhysAddr::new(cmd_phys.as_u64() + 16),
                            len: 2,
                            device_writable: false,
                        },
                        DescBuf {
                            phys: PhysAddr::new(cmd_phys.as_u64() + 32),
                            len: 1,
                            device_writable: true,
                        },
                    ])
                    .is_ok()
                {
                    ctrl.notify();
                    for _ in 0..1_000_000u32 {
                        if ctrl.pop_used().is_some() {
                            // SAFETY: Control VQ completed; `Acquire` fence ran in `pop_used`.
                            let ack = unsafe { ptr::read_volatile(cmd_virt.as_ptr().add(32)) };
                            mq_ok = ack == VIRTIO_NET_OK;
                            break;
                        }
                        core::hint::spin_loop();
                    }
                }
            }
            if !mq_ok {
                queues.truncate(1);
            }
        }

        for q in &queues {
            q.rx.rxq.notify();
        }

        Ok(queues)
    }

    /// Returns the 0-based RX/TX queue pair index owned by this handle.
    #[inline]
    pub const fn queue_index(&self) -> u16 {
        self.queue_index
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

    /// Returns `true` if `VIRTIO_NET_F_CSUM` TX checksum offload was negotiated.
    #[inline]
    pub const fn tx_csum_offload(&self) -> bool {
        self.tx.tx_csum_offload
    }

    /// Total Ethernet frames received on this queue.
    #[inline]
    pub const fn rx_packets(&self) -> u64 {
        self.rx.rx_packets
    }

    /// Total Ethernet frames transmitted on this queue.
    #[inline]
    pub const fn tx_packets(&self) -> u64 {
        self.tx.tx_packets
    }

    /// Total RX + TX PCIe MMIO doorbell writes issued on this queue.
    #[inline]
    pub const fn doorbell_rings(&self) -> u64 {
        self.rx
            .doorbell_rings
            .saturating_add(self.tx.doorbell_rings)
    }

    /// Enables SPDK-style RX/TX doorbell coalescing for the duration of a poll
    /// burst; pair with [`Self::commit_batch`] to issue at most one RX and one
    /// TX MMIO doorbell write for the entire burst.
    #[inline]
    pub fn begin_batch(&mut self) {
        self.rx.defer_doorbell = true;
        self.tx.defer_doorbell = true;
    }

    /// Ends doorbell coalescing and rings any dirty RX/TX doorbells once.
    #[inline]
    pub fn commit_batch(&mut self) {
        self.rx.defer_doorbell = false;
        self.tx.defer_doorbell = false;
        self.rx.flush_doorbell();
        self.tx.flush_doorbell();
    }

    /// Force-rings the RX MMIO doorbell if any lazy RX buffer refills have not
    /// yet been notified (typically called right before parking on MSI-X `HLT`).
    #[inline]
    pub fn flush_rx_doorbell(&mut self) {
        self.rx.flush_doorbell_force();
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
