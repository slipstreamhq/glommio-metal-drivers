//! [`smoltcp::phy::Device`] adapters over [`VirtioNet`], [`EnaDevice`], and
//! the unified [`MetalNetSmoltcp`] transport selector.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use smoltcp::{
    phy::{self, ChecksumCapabilities, Device, DeviceCapabilities, Medium},
    time::Instant,
};

use crate::{
    ena::{ENA_MAX_FRAME_LEN, EnaDevice},
    virtio::net::{MAX_FRAME_LEN, VirtioNet},
};

/// Wraps a [`VirtioNet`] device to implement [`smoltcp::phy::Device`].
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
}

/// Owned RX Ethernet frame token handed to `smoltcp`.
#[derive(Debug)]
pub struct VirtioRxToken {
    frame: Vec<u8>,
}

impl phy::RxToken for VirtioRxToken {
    fn consume<R, F>(mut self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        f(&mut self.frame)
    }
}

/// TX Ethernet frame token transmitting through [`VirtioNet`].
#[derive(Debug)]
pub struct VirtioTxToken<'a> {
    net: &'a mut VirtioNet,
}

impl phy::TxToken for VirtioTxToken<'_> {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        let mut buf = vec![0u8; len];
        let result = f(&mut buf);
        let _ = self.net.send(&buf);
        result
    }
}

impl Device for VirtioNetSmoltcp {
    type RxToken<'a>
        = VirtioRxToken
    where
        Self: 'a;
    type TxToken<'a>
        = VirtioTxToken<'a>
    where
        Self: 'a;

    fn receive(&mut self, _timestamp: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        let mut buf = vec![0u8; MAX_FRAME_LEN];
        let len = self.inner.try_recv(&mut buf)?;
        buf.truncate(len);
        Some((
            VirtioRxToken { frame: buf },
            VirtioTxToken {
                net: &mut self.inner,
            },
        ))
    }

    fn transmit(&mut self, _timestamp: Instant) -> Option<Self::TxToken<'_>> {
        self.inner.reclaim_tx();
        Some(VirtioTxToken {
            net: &mut self.inner,
        })
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps.max_burst_size = Some(16);
        caps.checksum = ChecksumCapabilities::default();
        caps
    }
}

/// Wraps an AWS [`EnaDevice`] to implement [`smoltcp::phy::Device`].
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
}

/// Owned RX Ethernet frame token handed from [`EnaDevice`] to `smoltcp`.
#[derive(Debug)]
pub struct EnaRxToken {
    frame: Vec<u8>,
}

impl phy::RxToken for EnaRxToken {
    fn consume<R, F>(mut self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        f(&mut self.frame)
    }
}

/// TX Ethernet frame token transmitting through [`EnaDevice`].
#[derive(Debug)]
pub struct EnaTxToken<'a> {
    net: &'a mut EnaDevice,
}

impl phy::TxToken for EnaTxToken<'_> {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        let mut buf = vec![0u8; len];
        let result = f(&mut buf);
        let _ = self.net.send(&buf);
        result
    }
}

impl Device for EnaSmoltcp {
    type RxToken<'a>
        = EnaRxToken
    where
        Self: 'a;
    type TxToken<'a>
        = EnaTxToken<'a>
    where
        Self: 'a;

    fn receive(&mut self, _timestamp: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        let mut buf = vec![0u8; ENA_MAX_FRAME_LEN];
        let len = self.inner.try_recv(&mut buf)?;
        buf.truncate(len);
        Some((
            EnaRxToken { frame: buf },
            EnaTxToken {
                net: &mut self.inner,
            },
        ))
    }

    fn transmit(&mut self, _timestamp: Instant) -> Option<Self::TxToken<'_>> {
        self.inner.reclaim_tx();
        Some(EnaTxToken {
            net: &mut self.inner,
        })
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps.max_burst_size = Some(16);
        caps.checksum = ChecksumCapabilities::default();
        caps
    }
}

/// Runtime-selected bare-metal [`smoltcp::phy::Device`] supporting both VirtIO
/// (`QEMU` / `Firecracker` / `GCE`) and AWS Nitro `ENA` in one binary.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum MetalNetSmoltcp {
    /// VirtIO 1.x network device.
    Virtio(VirtioNet),
    /// Amazon EC2 Nitro ENA network device.
    Ena(EnaDevice),
}

impl MetalNetSmoltcp {
    /// Returns the active NIC's 6-byte Ethernet MAC address.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        match self {
            Self::Virtio(n) => n.mac_address(),
            Self::Ena(n) => n.mac_address(),
        }
    }

    /// Returns a human-readable driver label (`"virtio-net"` or `"aws-ena"`).
    #[inline]
    pub const fn driver_name(&self) -> &'static str {
        match self {
            Self::Virtio(_) => "virtio-net",
            Self::Ena(_) => "aws-ena",
        }
    }
}

/// Owned RX Ethernet frame token for [`MetalNetSmoltcp`].
#[derive(Debug)]
pub struct MetalRxToken {
    frame: Vec<u8>,
}

impl phy::RxToken for MetalRxToken {
    fn consume<R, F>(mut self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        f(&mut self.frame)
    }
}

/// TX Ethernet frame token for [`MetalNetSmoltcp`].
#[derive(Debug)]
pub enum MetalTxToken<'a> {
    /// Transmit via [`VirtioNet`].
    Virtio(&'a mut VirtioNet),
    /// Transmit via [`EnaDevice`].
    Ena(&'a mut EnaDevice),
}

impl phy::TxToken for MetalTxToken<'_> {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        let mut buf = vec![0u8; len];
        let result = f(&mut buf);
        match self {
            Self::Virtio(n) => {
                let _ = n.send(&buf);
            }
            Self::Ena(n) => {
                let _ = n.send(&buf);
            }
        }
        result
    }
}

impl Device for MetalNetSmoltcp {
    type RxToken<'a>
        = MetalRxToken
    where
        Self: 'a;
    type TxToken<'a>
        = MetalTxToken<'a>
    where
        Self: 'a;

    fn receive(&mut self, _timestamp: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        match self {
            Self::Virtio(n) => {
                let mut buf = vec![0u8; MAX_FRAME_LEN];
                let len = n.try_recv(&mut buf)?;
                buf.truncate(len);
                Some((MetalRxToken { frame: buf }, MetalTxToken::Virtio(n)))
            }
            Self::Ena(n) => {
                let mut buf = vec![0u8; ENA_MAX_FRAME_LEN];
                let len = n.try_recv(&mut buf)?;
                buf.truncate(len);
                Some((MetalRxToken { frame: buf }, MetalTxToken::Ena(n)))
            }
        }
    }

    fn transmit(&mut self, _timestamp: Instant) -> Option<Self::TxToken<'_>> {
        match self {
            Self::Virtio(n) => {
                n.reclaim_tx();
                Some(MetalTxToken::Virtio(n))
            }
            Self::Ena(n) => {
                n.reclaim_tx();
                Some(MetalTxToken::Ena(n))
            }
        }
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps.max_burst_size = Some(16);
        caps.checksum = ChecksumCapabilities::default();
        caps
    }
}
