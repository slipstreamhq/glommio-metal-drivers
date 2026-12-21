//! Unified pure-hardware bare-metal NIC handle ([`MetalNic`]) wrapping
//! [`VirtioNet`], AWS Nitro [`EnaDevice`], and secondary per-core RSS
//! [`EnaQueuePair`] handles without depending on any Layer 3 TCP/IP stack.

#![forbid(unsafe_code)]

use crate::{
    ena::{EnaDevice, EnaQueuePair},
    virtio::net::VirtioNet,
};

/// Runtime-selected pure-hardware bare-metal NIC queue supporting both VirtIO
/// (`QEMU` / `Firecracker` / `GCE`) and AWS Nitro `ENA` (single-queue or
/// per-core multi-queue RSS) in one binary.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum MetalNic {
    /// VirtIO 1.x network device (queue 0 or secondary per-core MQ pair).
    Virtio(VirtioNet),
    /// Amazon EC2 Nitro ENA primary network device (queue 0).
    Ena(EnaDevice),
    /// Amazon EC2 Nitro ENA secondary per-core RSS queue pair (`queue >= 1`).
    EnaQueue(EnaQueuePair),
}

impl MetalNic {
    /// Returns the active NIC's 6-byte Ethernet MAC address.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        match self {
            Self::Virtio(n) => n.mac_address(),
            Self::Ena(n) => n.mac_address(),
            Self::EnaQueue(n) => n.mac_address(),
        }
    }

    /// Returns the 0-based hardware RX/TX queue pair index owned by this NIC handle.
    #[inline]
    pub const fn queue_index(&self) -> u16 {
        match self {
            Self::Virtio(n) => n.queue_index(),
            Self::Ena(_) => 0,
            Self::EnaQueue(n) => n.queue_index(),
        }
    }

    /// Returns a human-readable driver label (`"virtio-net"` or `"aws-ena"`).
    #[inline]
    pub const fn driver_name(&self) -> &'static str {
        match self {
            Self::Virtio(_) => "virtio-net",
            Self::Ena(_) | Self::EnaQueue(_) => "aws-ena",
        }
    }

    /// Returns `true` if PCIe MSI-X interrupts are active for RX on this NIC.
    #[inline]
    pub const fn msix_enabled(&self) -> bool {
        match self {
            Self::Virtio(n) => n.msix_enabled(),
            Self::Ena(n) => n.msix_enabled(),
            Self::EnaQueue(n) => n.msix_enabled(),
        }
    }

    /// Returns `true` if the NIC RX ring currently has at least one pending packet.
    #[inline]
    pub fn has_rx_pending(&self) -> bool {
        match self {
            Self::Virtio(n) => n.has_rx_pending(),
            Self::Ena(n) => n.has_rx_pending(),
            Self::EnaQueue(n) => n.has_rx_pending(),
        }
    }

    /// Arms NIC RX MSI-X interrupts right before checking [`Self::has_rx_pending`] and parking.
    #[inline]
    pub fn arm_rx_irq(&self) {
        match self {
            Self::Virtio(n) => n.arm_rx_irq(),
            Self::Ena(n) => n.arm_rx_irq(),
            Self::EnaQueue(n) => n.arm_rx_irq(),
        }
    }

    /// Suppresses NIC RX MSI-X interrupts during NAPI packet drain bursts.
    #[inline]
    pub fn disarm_rx_irq(&self) {
        match self {
            Self::Virtio(n) => n.disarm_rx_irq(),
            Self::Ena(n) => n.disarm_rx_irq(),
            Self::EnaQueue(n) => n.disarm_rx_irq(),
        }
    }

    /// Returns total TX frames dropped due to ring exhaustion.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        match self {
            Self::Virtio(n) => n.tx_drops(),
            Self::Ena(n) => n.tx_drops(),
            Self::EnaQueue(n) => n.tx_drops(),
        }
    }

    /// Returns `true` if hardware/hypervisor TX L4 checksum offload is active.
    #[inline]
    pub const fn tx_csum_offload(&self) -> bool {
        match self {
            Self::Virtio(n) => n.tx_csum_offload(),
            Self::Ena(_) | Self::EnaQueue(_) => false,
        }
    }

    /// Total Ethernet frames received on this queue.
    #[inline]
    pub const fn rx_packets(&self) -> u64 {
        match self {
            Self::Virtio(n) => n.rx_packets(),
            Self::Ena(n) => n.rx_packets(),
            Self::EnaQueue(n) => n.rx_packets(),
        }
    }

    /// Total Ethernet frames transmitted on this queue.
    #[inline]
    pub const fn tx_packets(&self) -> u64 {
        match self {
            Self::Virtio(n) => n.tx_packets(),
            Self::Ena(n) => n.tx_packets(),
            Self::EnaQueue(n) => n.tx_packets(),
        }
    }

    /// Total RX + TX PCIe MMIO doorbell writes issued on this queue.
    #[inline]
    pub const fn doorbell_rings(&self) -> u64 {
        match self {
            Self::Virtio(n) => n.doorbell_rings(),
            Self::Ena(n) => n.doorbell_rings(),
            Self::EnaQueue(n) => n.doorbell_rings(),
        }
    }

    /// Begins an SPDK-style batched poll/flush window (coalescing all RX repost
    /// and TX submit MMIO doorbell writes until [`Self::commit_batch`]).
    #[inline]
    pub fn begin_batch(&mut self) {
        match self {
            Self::Virtio(n) => n.begin_batch(),
            Self::Ena(n) => n.begin_batch(),
            Self::EnaQueue(n) => n.begin_batch(),
        }
    }

    /// Commits any deferred RX/TX MMIO doorbell writes from the current batch.
    #[inline]
    pub fn commit_batch(&mut self) {
        match self {
            Self::Virtio(n) => n.commit_batch(),
            Self::Ena(n) => n.commit_batch(),
            Self::EnaQueue(n) => n.commit_batch(),
        }
    }

    /// Force-rings the RX MMIO doorbell if any lazy RX refills are pending
    /// (called before parking on MSI-X `HLT`).
    #[inline]
    pub fn flush_rx_doorbell(&mut self) {
        if let Self::Virtio(n) = self {
            n.flush_rx_doorbell();
        }
    }
}
