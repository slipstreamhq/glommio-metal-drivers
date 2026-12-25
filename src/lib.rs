//! # `glommio-metal-drivers`
//!
//! Pure-Rust `#![no_std]` + `alloc` Layer 2 bare-metal hardware drivers:
//! PCIe ECAM enumeration & MSI-X routing, VirtIO 1.x modern drivers
//! (`virtio-blk`, `virtio-net`, `virtio-rng`), PCIe NVMe 1.4+ per-core lock-free
//! queues (`QD=256` + `FUA`), AWS Nitro ENA (`BAR 0` + LLQ `BAR 2`), Intel
//! `i6300esb` hardware watchdog, automated I/O topology policy, and persistent
//! NVMe CRC32C crash-dump sector.
//!
//! Layer 3 networking (`smoltcp`), hardware TLS 1.3 / QUIC crypto kernels, and
//! HTTP/WS/HTTP3 servers live in `glommio-metal-net`.

#![no_std]
#![warn(missing_docs, missing_debug_implementations)]

extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod crash;
pub mod ena;
pub mod nic;
pub mod nvme;
pub mod pci;
pub mod probe;
#[cfg(test)]
mod tests;
pub mod topology;
pub mod virtio;
pub mod watchdog;

#[cfg(feature = "runtime")]
pub use crate::crash::{install_nvme_crash_hook, update_crash_uptime_ms};
#[cfg(target_arch = "x86_64")]
pub use crate::pci::PciIoPortAccess;
pub use crate::{
    crash::{
        CRASH_MAX_MSG_BYTES, CRASH_SECTOR_MAGIC, CRASH_SECTOR_VERSION, CrashDumpRecord,
        CrashRecordKind, NvmeCrashSink, clear_crash_sector, crash_sector_page_index, crc32c,
        format_crash_record_json, read_crash_sector, write_crash_sector,
    },
    ena::{
        AMAZON_PCI_VENDOR_ID, ENA_JUMBO_MTU, ENA_MAX_FRAME_LEN, ENA_PCI_DEVICE_ID_LLQ_PF,
        ENA_PCI_DEVICE_ID_LLQ_VF, ENA_PCI_DEVICE_ID_PF, ENA_PCI_DEVICE_ID_VF, EnaAdminAenqEntry,
        EnaAenqEvent, EnaDevice, EnaDeviceAttributes, EnaError, EnaOffloadCaps, EnaQueuePair,
        EnaRx, EnaRxBuffer, EnaTx, EnaTxPlacement, decode_aenq_entry,
    },
    nic::MetalNic,
    nvme::{
        NVM_RW_FUA, NVME_IO_QUEUE_DEPTH, NVME_MAX_DSM_RANGES, NVME_MAX_PRP_PAGES,
        NVME_QUEUE_DEPTH, NvmeCompletion, NvmeController, NvmeCqe, NvmeDsmRange, NvmeError,
        NvmeIoQueue, NvmeNamespaceInfo, NvmeSmartHealth, NvmeSqe, PCI_CLASS_MASS_STORAGE,
        PCI_PROGIF_NVME, PCI_SUBCLASS_NVM, build_prp_entries,
    },
    pci::{
        EcamRegion, MsixError, MsixRoute, PCI_CAP_ID_MSIX, PciAddress, PciBar, PciBusAccess,
        PciConfigAccess, PciDeviceInfo, PciMsixCap, VIRTIO_PCI_VENDOR_ID, VirtioPciCap,
        VirtioPciCapType, configure_msix, configure_msix_messages, enumerate_region, find_msix_cap,
        find_virtio_caps, pci_requester_id, x86_lapic_msix_message,
    },
    probe::{
        DEFAULT_MAX_SCRATCH_BLOCK_BYTES, DEFAULT_NVME_DMA_PAGES, MetalBlockDevice, MetalBlockError,
        MetalDevices, ProbeConfig, collect_pci_mmio_ranges, is_unpartitioned_or_wal_page0,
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
        AcpiWdatWatchdog, ArmSbsaWatchdog, I6300ESB_MAX_HEARTBEAT_SECS,
        I6300ESB_MIN_HEARTBEAT_SECS, I6300ESB_PCI_DEVICE_ID, I6300esbWatchdog,
        INTEL_PCI_VENDOR_ID, MetalWatchdog, WatchdogError,
    },
};

pub use glommio_metal_hal;
#[cfg(feature = "runtime")]
pub use glommio_metal_runtime;
