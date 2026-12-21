//! Zero-copy, zero-allocation [`smoltcp::phy::Device`] adapters over
//! [`VirtioNet`], [`EnaDevice`], and the unified [`MetalNetSmoltcp`] selector.
//!
//! RX tokens borrow received frames directly out of the NIC's DMA ring and
//! repost the DMA descriptor on drop; TX tokens let `smoltcp` serialize
//! Ethernet/IP/TCP frames straight into pre-allocated DMA TX slots.

#![forbid(unsafe_code)]

use smoltcp::{
    phy::{self, Checksum, ChecksumCapabilities, Device, DeviceCapabilities, Medium},
    time::Instant,
};

use crate::{
    ena::{EnaDevice, EnaQueuePair, EnaRxBuffer, EnaTx},
    virtio::net::{VirtioNet, VirtioNetTx, VirtioRxBuffer},
};

/// Wraps a [`VirtioNet`] device to implement [`smoltcp::phy::Device`] with
/// zero-copy DMA RX/TX pools.
#[derive(Debug)]
pub struct VirtioNetSmoltcp {
    inner: VirtioNet,
}

impl VirtioNetSmoltcp {
    /// Creates a [`VirtioNetSmoltcp`] adapter around `inner`.
    #[inline]
    pub const fn new(inner: VirtioNet) -> Self {
        Self { inner }
    }

    /// Returns a shared reference to the underlying [`VirtioNet`].
    #[inline]
    pub const fn inner(&self) -> &VirtioNet {
        &self.inner
    }

    /// Returns a mutable reference to the underlying [`VirtioNet`].
    #[inline]
    pub fn inner_mut(&mut self) -> &mut VirtioNet {
        &mut self.inner
    }

    /// Returns the NIC's Ethernet MAC address.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        self.inner.mac_address()
    }

    /// Returns `true` if PCIe MSI-X interrupts are enabled for RX.
    #[inline]
    pub const fn msix_enabled(&self) -> bool {
        self.inner.msix_enabled()
    }

    /// Returns `true` if the RX ring has an unconsumed packet.
    #[inline]
    pub fn has_rx_pending(&self) -> bool {
        self.inner.has_rx_pending()
    }

    /// Arms RX MSI-X interrupts before parking.
    #[inline]
    pub fn arm_rx_irq(&self) {
        self.inner.arm_rx_irq();
    }

    /// Suppresses RX MSI-X interrupts during NAPI drain bursts.
    #[inline]
    pub fn disarm_rx_irq(&self) {
        self.inner.disarm_rx_irq();
    }

    /// Returns total TX frames dropped due to ring exhaustion.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.inner.tx_drops()
    }
}

/// Zero-copy RX Ethernet frame token handed to `smoltcp` directly from the
/// [`VirtioNet`] DMA RX ring.
#[derive(Debug)]
pub struct VirtioRxToken<'a> {
    buf: VirtioRxBuffer<'a>,
}

impl phy::RxToken for VirtioRxToken<'_> {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        f(self.buf.as_slice())
    }
}

/// Zero-copy TX Ethernet frame token serializing straight into a [`VirtioNetTx`]
/// DMA buffer slot.
#[derive(Debug)]
pub struct VirtioTxToken<'a> {
    tx: &'a mut VirtioNetTx,
}

impl phy::TxToken for VirtioTxToken<'_> {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        self.tx.send_in_place(len, f)
    }
}

impl Device for VirtioNetSmoltcp {
    type RxToken<'a>
        = VirtioRxToken<'a>
    where
        Self: 'a;
    type TxToken<'a>
        = VirtioTxToken<'a>
    where
        Self: 'a;

    fn receive(&mut self, _timestamp: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        let (buf, tx) = self.inner.receive_zero_copy()?;
        Some((VirtioRxToken { buf }, VirtioTxToken { tx }))
    }

    fn transmit(&mut self, _timestamp: Instant) -> Option<Self::TxToken<'_>> {
        let tx = self.inner.transmit_handle()?;
        Some(VirtioTxToken { tx })
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps.max_burst_size = Some(32);
        let mut csum = ChecksumCapabilities::default();
        if self.inner.tx_csum_offload() {
            // VirtIO-Net `VIRTIO_NET_F_CSUM` offloads TX TCP/UDP checksums in O(1).
            csum.tcp = Checksum::Rx;
            csum.udp = Checksum::Rx;
        }
        caps.checksum = csum;
        caps
    }
}

/// Wraps an AWS [`EnaDevice`] to implement [`smoltcp::phy::Device`] with
/// zero-copy DMA RX/TX pools.
#[derive(Debug)]
pub struct EnaSmoltcp {
    inner: EnaDevice,
}

impl EnaSmoltcp {
    /// Creates an [`EnaSmoltcp`] adapter around `inner`.
    #[inline]
    pub const fn new(inner: EnaDevice) -> Self {
        Self { inner }
    }

    /// Returns a shared reference to the underlying [`EnaDevice`].
    #[inline]
    pub const fn inner(&self) -> &EnaDevice {
        &self.inner
    }

    /// Returns a mutable reference to the underlying [`EnaDevice`].
    #[inline]
    pub fn inner_mut(&mut self) -> &mut EnaDevice {
        &mut self.inner
    }

    /// Returns the NIC's Ethernet MAC address.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        self.inner.mac_address()
    }

    /// Returns `true` if PCIe MSI-X interrupts are enabled for RX.
    #[inline]
    pub const fn msix_enabled(&self) -> bool {
        self.inner.msix_enabled()
    }

    /// Returns `true` if the RX CQ has an unconsumed packet.
    #[inline]
    pub fn has_rx_pending(&self) -> bool {
        self.inner.has_rx_pending()
    }

    /// Unmasks RX CQ MSI-X interrupts before parking.
    #[inline]
    pub fn arm_rx_irq(&self) {
        self.inner.arm_rx_irq();
    }

    /// Masks RX CQ MSI-X interrupts during NAPI drain bursts.
    #[inline]
    pub fn disarm_rx_irq(&self) {
        self.inner.disarm_rx_irq();
    }

    /// Returns total TX frames dropped due to ring exhaustion.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.inner.tx_drops()
    }
}

/// Zero-copy RX Ethernet frame token handed from [`EnaDevice`] to `smoltcp`.
#[derive(Debug)]
pub struct EnaRxToken<'a> {
    buf: EnaRxBuffer<'a>,
}

impl phy::RxToken for EnaRxToken<'_> {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        f(self.buf.as_slice())
    }
}

/// Zero-copy TX Ethernet frame token serializing straight into an [`EnaTx`]
/// DMA buffer slot.
#[derive(Debug)]
pub struct EnaTxToken<'a> {
    tx: &'a mut EnaTx,
}

impl phy::TxToken for EnaTxToken<'_> {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        self.tx.send_in_place(len, f)
    }
}

impl Device for EnaSmoltcp {
    type RxToken<'a>
        = EnaRxToken<'a>
    where
        Self: 'a;
    type TxToken<'a>
        = EnaTxToken<'a>
    where
        Self: 'a;

    fn receive(&mut self, _timestamp: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        let (buf, tx) = self.inner.receive_zero_copy()?;
        Some((EnaRxToken { buf }, EnaTxToken { tx }))
    }

    fn transmit(&mut self, _timestamp: Instant) -> Option<Self::TxToken<'_>> {
        let tx = self.inner.transmit_handle()?;
        Some(EnaTxToken { tx })
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps.max_burst_size = Some(32);
        caps.checksum = ChecksumCapabilities::default();
        caps
    }
}

/// Runtime-selected bare-metal [`smoltcp::phy::Device`] supporting both VirtIO
/// (`QEMU` / `Firecracker` / `GCE`) and AWS Nitro `ENA` (single-queue or
/// per-core multi-queue RSS) in one binary.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum MetalNetSmoltcp {
    /// VirtIO 1.x network device (queue 0 or secondary per-core MQ pair).
    Virtio(VirtioNet),
    /// Amazon EC2 Nitro ENA primary network device (queue 0).
    Ena(EnaDevice),
    /// Amazon EC2 Nitro ENA secondary per-core RSS queue pair (`queue >= 1`).
    EnaQueue(EnaQueuePair),
}

impl MetalNetSmoltcp {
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

/// Zero-copy RX Ethernet frame token for [`MetalNetSmoltcp`].
#[derive(Debug)]
pub enum MetalRxToken<'a> {
    /// Zero-copy DMA buffer from [`VirtioNet`].
    Virtio(VirtioRxBuffer<'a>),
    /// Zero-copy DMA buffer from [`EnaDevice`].
    Ena(EnaRxBuffer<'a>),
}

impl phy::RxToken for MetalRxToken<'_> {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        match self {
            Self::Virtio(buf) => f(buf.as_slice()),
            Self::Ena(buf) => f(buf.as_slice()),
        }
    }
}

/// Zero-copy TX Ethernet frame token for [`MetalNetSmoltcp`].
#[derive(Debug)]
pub enum MetalTxToken<'a> {
    /// Transmit straight into [`VirtioNetTx`] DMA slots.
    Virtio(&'a mut VirtioNetTx),
    /// Transmit straight into [`EnaTx`] DMA slots.
    Ena(&'a mut EnaTx),
}

impl phy::TxToken for MetalTxToken<'_> {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        match self {
            Self::Virtio(tx) => tx.send_in_place(len, f),
            Self::Ena(tx) => tx.send_in_place(len, f),
        }
    }
}

impl Device for MetalNetSmoltcp {
    type RxToken<'a>
        = MetalRxToken<'a>
    where
        Self: 'a;
    type TxToken<'a>
        = MetalTxToken<'a>
    where
        Self: 'a;

    fn receive(&mut self, _timestamp: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        match self {
            Self::Virtio(n) => {
                let (buf, tx) = n.receive_zero_copy()?;
                Some((MetalRxToken::Virtio(buf), MetalTxToken::Virtio(tx)))
            }
            Self::Ena(n) => {
                let (buf, tx) = n.receive_zero_copy()?;
                Some((MetalRxToken::Ena(buf), MetalTxToken::Ena(tx)))
            }
            Self::EnaQueue(n) => {
                let (buf, tx) = n.receive_zero_copy()?;
                Some((MetalRxToken::Ena(buf), MetalTxToken::Ena(tx)))
            }
        }
    }

    fn transmit(&mut self, _timestamp: Instant) -> Option<Self::TxToken<'_>> {
        match self {
            Self::Virtio(n) => n.transmit_handle().map(MetalTxToken::Virtio),
            Self::Ena(n) => n.transmit_handle().map(MetalTxToken::Ena),
            Self::EnaQueue(n) => n.transmit_handle().map(MetalTxToken::Ena),
        }
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps.max_burst_size = Some(32);
        let mut csum = ChecksumCapabilities::default();
        if self.tx_csum_offload() {
            csum.tcp = Checksum::Rx;
            csum.udp = Checksum::Rx;
        }
        caps.checksum = csum;
        caps
    }
}
