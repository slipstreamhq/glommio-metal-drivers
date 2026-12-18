//! VirtIO 1.x Network Device driver (`virtio-net`).

use alloc::vec::Vec;
use core::ptr::{self, NonNull};

use glommio_metal_hal::{
    addr::{DirectMapOffset, PAGE_SIZE_4K, PhysAddr},
    slab::PageProvider,
};

use crate::{
    pci::{PciConfigAccess, PciDeviceInfo, VIRTIO_PCI_VENDOR_ID},
    virtio::{
        VirtioError, VirtioPciTransport,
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

/// Pure-Rust VirtIO 1.x poll-mode network driver with pre-posted DMA RX rings
/// and zero-allocation TX buffer recycling.
#[derive(Debug)]
pub struct VirtioNet {
    mac: [u8; 6],
    rxq: SplitVirtqueue,
    txq: SplitVirtqueue,
    rx_pool_virt: NonNull<u8>,
    rx_pool_phys: PhysAddr,
    tx_pool_virt: NonNull<u8>,
    tx_pool_phys: PhysAddr,
    rx_slot_by_desc: [u16; MAX_QUEUE_SIZE as usize],
    tx_slot_by_desc: [u16; MAX_QUEUE_SIZE as usize],
    tx_free_slots: Vec<u16>,
}

impl VirtioNet {
    /// Returns `true` if `dev` is a VirtIO network PCI device (modern or transitional).
    #[inline]
    pub const fn matches(dev: &PciDeviceInfo) -> bool {
        dev.vendor_id == VIRTIO_PCI_VENDOR_ID
            && (dev.device_id == VIRTIO_NET_DEVICE_ID_MODERN
                || dev.device_id == VIRTIO_NET_DEVICE_ID_TRANSITIONAL)
    }

    /// Initializes a [`VirtioNet`] device on `dev`, allocates DMA RX/TX rings
    /// from `pages`, pre-posts all RX buffers, and sets `DRIVER_OK`.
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
        let negotiated = transport.begin_init(VIRTIO_NET_F_MAC)?;

        let mut mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
        if (negotiated & VIRTIO_NET_F_MAC) != 0 {
            for (i, byte) in mac.iter_mut().enumerate() {
                *byte = transport
                    .read_device_cfg_u8(i)
                    .ok_or(VirtioError::MissingCapability)?;
            }
        }

        let rxq = SplitVirtqueue::new(&transport, 0, pages)?;
        let txq = SplitVirtqueue::new(&transport, 1, pages)?;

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
            rxq,
            txq,
            rx_pool_virt,
            rx_pool_phys,
            tx_pool_virt,
            tx_pool_phys,
            rx_slot_by_desc: [0; MAX_QUEUE_SIZE as usize],
            tx_slot_by_desc: [0; MAX_QUEUE_SIZE as usize],
            tx_free_slots,
        };

        // Pre-post RX buffers before enabling DRIVER_OK, then ring RX doorbell.
        let post_count = RX_SLOTS.min(usize::from(net.rxq.size()));
        for slot in 0..post_count as u16 {
            net.post_rx_slot(slot)?;
        }
        transport.finish_init();
        net.rxq.notify();

        Ok(net)
    }

    /// Returns the 6-byte Ethernet MAC address of this NIC.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        self.mac
    }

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

    /// Non-blocking receive: polls the RX used ring, copies one Ethernet frame
    /// (with the 12-byte VirtIO net header stripped) into `out`, and
    /// immediately reposts the RX DMA buffer.
    ///
    /// Returns `Some(frame_len)` if a frame was received, or `None` if empty.
    pub fn try_recv(&mut self, out: &mut [u8]) -> Option<usize> {
        loop {
            let (head, total_len) = self.rxq.pop_used()?;
            let slot = self.rx_slot_by_desc[usize::from(head)];
            let total_len = total_len as usize;

            let frame_len = if total_len > VIRTIO_NET_HDR_LEN {
                let payload_len =
                    (total_len - VIRTIO_NET_HDR_LEN).min(SLOT_STRIDE - VIRTIO_NET_HDR_LEN);
                if payload_len <= out.len() {
                    let src_off = usize::from(slot) * SLOT_STRIDE + VIRTIO_NET_HDR_LEN;
                    // SAFETY: `rx_pool_virt` holds the received DMA packet; Acquire
                    // fence ran inside `pop_used`.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            self.rx_pool_virt.as_ptr().add(src_off),
                            out.as_mut_ptr(),
                            payload_len,
                        );
                    }
                    Some(payload_len)
                } else {
                    None
                }
            } else {
                None
            };

            let _ = self.post_rx_slot(slot);
            self.rxq.notify();
            if let Some(len) = frame_len {
                return Some(len);
            }
        }
    }

    /// Non-blocking transmit: submits an Ethernet frame (prepended with a zeroed
    /// 12-byte `VirtioNetHdr`) to the TX virtqueue and rings the TX doorbell.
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
}
