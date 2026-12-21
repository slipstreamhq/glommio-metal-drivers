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

pub mod crash;
#[cfg(feature = "tls")]
pub mod crypto_hw;
pub mod ena;
#[cfg(feature = "smoltcp")]
pub mod net_smoltcp;
#[cfg(feature = "metal-net")]
pub mod net_stack;
pub mod nvme;
pub mod pci;
pub mod probe;
#[cfg(feature = "quic")]
pub mod quic_net;
#[cfg(test)]
mod tests;
#[cfg(feature = "tls")]
pub mod tls;
pub mod topology;
pub mod virtio;
pub mod watchdog;

#[cfg(feature = "tls")]
pub use crate::crypto_hw::{
    HwAes128Ecb, HwAes128Gcm, HwChaCha20Hp, HwChaCha20Poly1305, HwHmacSha256, HwSha256,
    metal_crypto_features, refresh_crypto_features,
};
#[cfg(feature = "smoltcp")]
pub use crate::net_smoltcp::{
    EnaRxToken, EnaSmoltcp, EnaTxToken, MetalNetSmoltcp, MetalRxToken, MetalTxToken,
    VirtioNetSmoltcp, VirtioRxToken, VirtioTxToken,
};
#[cfg(feature = "metal-net")]
pub use crate::net_stack::{
    ConnTimeoutConfig, DEFAULT_BUSY_POLL_WINDOW, DEFAULT_UDP_DATAGRAM_BYTES, IpChange,
    MetalNetPool, MetalNetStack, MetalNetWorkerSpec, MetalUdpSocket, NetPollOutcome,
    NetStackConfig, SharedIpConfig, StaticFallbackIpv4, configure_low_latency_tcp,
};
#[cfg(feature = "quic")]
pub use crate::quic_net::{MetalQuicCryptoProvider, MetalQuicEndpoint};
#[cfg(feature = "tls")]
pub use crate::tls::{
    MetalTimeProvider, MetalTlsSession, TLS13_AES_128_GCM_SHA256, TLS13_CHACHA20_POLY1305_SHA256,
    TlsPollStatus, build_tls13_server_config, fill_metal_random, generate_self_signed_ed25519,
    metal_crypto_provider, seed_metal_rng,
};
pub use crate::{
    crash::{
        CRASH_MAX_MSG_BYTES, CRASH_SECTOR_MAGIC, CRASH_SECTOR_VERSION, CrashDumpRecord,
        CrashRecordKind, NvmeCrashSink, clear_crash_sector, crash_sector_page_index, crc32c,
        read_crash_sector, write_crash_sector,
    },
    ena::{
        AMAZON_PCI_VENDOR_ID, ENA_MAX_FRAME_LEN, ENA_PCI_DEVICE_ID_LLQ_PF,
        ENA_PCI_DEVICE_ID_LLQ_VF, ENA_PCI_DEVICE_ID_PF, ENA_PCI_DEVICE_ID_VF, EnaDevice,
        EnaDeviceAttributes, EnaError, EnaQueuePair, EnaRx, EnaRxBuffer, EnaTx, EnaTxPlacement,
    },
    nvme::{
        NVM_RW_FUA, NVME_IO_QUEUE_DEPTH, NVME_QUEUE_DEPTH, NvmeCompletion, NvmeController, NvmeCqe,
        NvmeError, NvmeIoQueue, NvmeNamespaceInfo, NvmeSqe, PCI_CLASS_MASS_STORAGE,
        PCI_PROGIF_NVME, PCI_SUBCLASS_NVM,
    },
    pci::{
        EcamRegion, MsixError, MsixRoute, PCI_CAP_ID_MSIX, PciAddress, PciBar, PciConfigAccess,
        PciDeviceInfo, PciMsixCap, VIRTIO_PCI_VENDOR_ID, VirtioPciCap, VirtioPciCapType,
        configure_msix, enumerate_region, find_msix_cap, find_virtio_caps, x86_lapic_msix_message,
    },
    probe::{
        DEFAULT_MAX_SCRATCH_BLOCK_BYTES, DEFAULT_NVME_DMA_PAGES, MetalBlockDevice, MetalBlockError,
        MetalDevices, ProbeConfig, collect_pci_mmio_ranges,
    },
    topology::{
        DEFAULT_DEDICATED_IO_CORE_THRESHOLD, HardwareIoCaps, IoTopologyPlan, IoTopologyPolicy,
        MAX_IO_TOPOLOGY_QUEUES, ResolvedIoMode, resolve_io_topology,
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
    watchdog::{
        I6300ESB_MAX_HEARTBEAT_SECS, I6300ESB_MIN_HEARTBEAT_SECS, I6300ESB_PCI_DEVICE_ID,
        I6300esbWatchdog, INTEL_PCI_VENDOR_ID, WatchdogError,
    },
};

pub use glommio_metal_hal;
#[cfg(feature = "metal-net")]
pub use glommio_metal_runtime;
#[cfg(feature = "quic")]
pub use quic_core;
#[cfg(feature = "tls")]
pub use rustls;
#[cfg(feature = "tls")]
pub use rustls_pki_types;
#[cfg(feature = "smoltcp")]
pub use smoltcp;
