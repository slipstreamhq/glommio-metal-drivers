//! [`smoltcp::phy::Device`] adapter over [`crate::virtio::net::VirtioNet`].

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use smoltcp::{
    phy::{self, ChecksumCapabilities, Device, DeviceCapabilities, Medium},
    time::Instant,
};

use crate::virtio::net::{MAX_FRAME_LEN, VirtioNet};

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
