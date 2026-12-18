//! # `glommio-metal-drivers`
//!
//! Pure-Rust `#![no_std]` + `alloc` PCIe ECAM enumeration and VirtIO 1.x
//! modern drivers (`virtio-blk`, `virtio-net`, `virtio-rng`) with optional
//! [`smoltcp`] integration for bare-metal Glommio unikernels.

#![no_std]
#![warn(missing_docs, missing_debug_implementations)]

extern crate alloc;

#[cfg(test)]
extern crate std;

#[cfg(feature = "smoltcp")]
pub mod net_smoltcp;
pub mod pci;
#[cfg(test)]
mod tests;
pub mod virtio;

#[cfg(feature = "smoltcp")]
pub use crate::net_smoltcp::{VirtioNetSmoltcp, VirtioRxToken, VirtioTxToken};
pub use crate::{
    pci::{
        EcamRegion, PciAddress, PciBar, PciConfigAccess, PciDeviceInfo, VIRTIO_PCI_VENDOR_ID,
        VirtioPciCap, VirtioPciCapType, enumerate_region, find_virtio_caps,
    },
    virtio::{
        VIRTIO_F_VERSION_1, VirtioError, VirtioPciTransport,
        blk::{SECTOR_SIZE, VirtioBlk},
        net::{MAX_FRAME_LEN, VIRTIO_NET_HDR_LEN, VirtioNet},
        queue::{DescBuf, MAX_QUEUE_SIZE, SplitVirtqueue},
        rng::VirtioRng,
    },
};

pub use glommio_metal_hal;
#[cfg(feature = "smoltcp")]
pub use smoltcp;
