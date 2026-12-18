//! # `glommio-metal-drivers`
//!
//! Pure-Rust `#![no_std]` + `alloc` PCIe ECAM enumeration, VirtIO 1.x modern
//! drivers (`virtio-blk`, `virtio-net`, `virtio-rng`), PCIe NVMe 1.4+ storage
//! with per-core lock-free queues, and AWS Nitro ENA networking with optional
//! [`smoltcp`] integration for bare-metal Glommio unikernels.

#![no_std]
#![warn(missing_docs, missing_debug_implementations)]

extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod ena;
#[cfg(feature = "smoltcp")]
pub mod net_smoltcp;
pub mod nvme;
pub mod pci;
#[cfg(test)]
mod tests;
pub mod virtio;

#[cfg(feature = "smoltcp")]
pub use crate::net_smoltcp::{
    EnaRxToken, EnaSmoltcp, EnaTxToken, MetalNetSmoltcp, MetalRxToken, MetalTxToken,
    VirtioNetSmoltcp, VirtioRxToken, VirtioTxToken,
};
pub use crate::{
    ena::{
        AMAZON_PCI_VENDOR_ID, ENA_MAX_FRAME_LEN, ENA_PCI_DEVICE_ID_LLQ_PF,
        ENA_PCI_DEVICE_ID_LLQ_VF, ENA_PCI_DEVICE_ID_PF, ENA_PCI_DEVICE_ID_VF, EnaDevice,
        EnaDeviceAttributes, EnaError, EnaRx, EnaRxBuffer, EnaTx, EnaTxPlacement,
    },
    nvme::{
        NVME_QUEUE_DEPTH, NvmeCompletion, NvmeController, NvmeCqe, NvmeError, NvmeIoQueue,
        NvmeNamespaceInfo, NvmeSqe, PCI_CLASS_MASS_STORAGE, PCI_PROGIF_NVME, PCI_SUBCLASS_NVM,
    },
    pci::{
        EcamRegion, MsixError, MsixRoute, PCI_CAP_ID_MSIX, PciAddress, PciBar, PciConfigAccess,
        PciDeviceInfo, PciMsixCap, VIRTIO_PCI_VENDOR_ID, VirtioPciCap, VirtioPciCapType,
        configure_msix, enumerate_region, find_msix_cap, find_virtio_caps, x86_lapic_msix_message,
    },
    virtio::{
        VIRTIO_F_VERSION_1, VIRTIO_MSI_NO_VECTOR, VirtioError, VirtioPciTransport,
        blk::{SECTOR_SIZE, VirtioBlk},
        net::{
            MAX_FRAME_LEN, VIRTIO_NET_HDR_LEN, VirtioNet, VirtioNetRx, VirtioNetTx, VirtioRxBuffer,
        },
        queue::{DescBuf, MAX_QUEUE_SIZE, SplitVirtqueue},
        rng::VirtioRng,
    },
};

pub use glommio_metal_hal;
#[cfg(feature = "smoltcp")]
pub use smoltcp;
