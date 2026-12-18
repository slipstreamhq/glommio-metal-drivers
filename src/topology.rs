//! Automated bare-metal I/O topology and IRQ isolation policy engine
//! (`mq-per-core` vs `sq-dedicated-io` vs `sq-shared-bsp` vs `poll-mode`).
//!
//! Mirrors ScyllaDB/Seastar's `perftune` model natively on bare metal without
//! requiring an OS or external scripts:
//!
//! - On multi-core machines with a multi-queue RSS NIC (AWS Nitro ENA with
//!   multiple queues or VirtIO-Net `mq=on`) and sufficient MSI-X vectors,
//!   [`IoTopologyPolicy::Auto`] selects **`MultiQueuePerCore`** (1-to-1 per-core
//!   NIC RX/TX queues, per-core MSI-X vectors `0x40 + core`, and per-core NVMe
//!   queues).
//! - On larger machines (`online_cores >= dedicated_io_core_threshold`, default
//!   `8`) with a single-queue NIC, [`IoTopologyPolicy::Auto`] selects
//!   **`SingleQueueDedicatedIo`**, isolating all NIC/storage IRQs and network
//!   processing onto Core 0 so Cores `1..N-1` run 100% IRQ-free compute shards.
//! - On smaller single-queue machines (`1..7` cores), [`IoTopologyPolicy::Auto`]
//!   selects **`SingleQueueShared`**, pinning device IRQs to Core 0 while still
//!   running Shard 0 on Core 0 so small VMs do not sacrifice 25% to 50% of CPU.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::pci::MsixRoute;

/// Default core-count threshold at which [`IoTopologyPolicy::Auto`] switches a
/// single-queue NIC from [`ResolvedIoMode::SingleQueueShared`] to
/// [`ResolvedIoMode::SingleQueueDedicatedIo`].
pub const DEFAULT_DEDICATED_IO_CORE_THRESHOLD: usize = 8;

/// Maximum per-core NIC queues / IRQ slots supported (`0..64`, matching
/// `glommio-metal-runtime::DEVICE_IRQ_SLOTS`).
pub const MAX_IO_TOPOLOGY_QUEUES: usize = 64;

/// High-level policy controlling NIC queue count, NVMe queue count, MSI-X
/// affinity, and Core 0 IRQ isolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IoTopologyPolicy {
    /// Automatically selects [`ResolvedIoMode::MultiQueuePerCore`],
    /// [`ResolvedIoMode::SingleQueueDedicatedIo`], or
    /// [`ResolvedIoMode::SingleQueueShared`] based on [`HardwareIoCaps`].
    #[default]
    Auto,
    /// Single NIC queue pinned to Core 0 while Core 0 also runs Shard 0.
    SingleQueueShared,
    /// Single NIC queue isolated onto dedicated Core 0; Cores `1..N-1` run
    /// pure IRQ-free compute shards (falls back to `SingleQueueShared` on 1 vCPU).
    SingleQueueDedicatedIo,
    /// Prefer 1-to-1 per-core NIC RSS queues + per-core MSI-X vectors when
    /// hardware exposes `>= 2` NIC queues (falls back to `SingleQueueShared`
    /// on single-queue hardware).
    MultiQueuePerCore,
    /// DPDK-style pure poll mode: disables NIC MSI-X interrupts and allocates
    /// up to `min(online_cores, nic_max_queues)` lock-free poll queues.
    PollMode,
}

/// Concrete hardware I/O layout resolved by [`resolve_io_topology`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedIoMode {
    /// Single NIC queue pinned to Core 0; Core 0 runs both I/O and Shard 0.
    SingleQueueShared,
    /// Single NIC queue isolated onto dedicated Core 0; Cores `1..N-1` are IRQ-free.
    SingleQueueDedicatedIo,
    /// Multi-queue 1-to-1 per-core NIC + NVMe queues with per-core MSI-X affinity.
    MultiQueuePerCore,
    /// Pure poll-mode NIC queues (MSI-X disabled on NIC RX queues).
    PollMode,
}

impl ResolvedIoMode {
    /// Short stable label suitable for telemetry and `/health` output.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleQueueShared => "sq-shared-bsp",
            Self::SingleQueueDedicatedIo => "sq-dedicated-io",
            Self::MultiQueuePerCore => "mq-per-core",
            Self::PollMode => "poll-mode",
        }
    }
}

/// Hardware capabilities discovered at boot and fed to [`resolve_io_topology`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareIoCaps {
    /// Hardware Local APIC IDs of all online cores (`index == logical core ID`).
    pub apic_ids: Vec<u32>,
    /// Maximum hardware RX/TX queue pairs advertised by the primary NIC (`>= 1`).
    pub nic_max_queues: u16,
    /// Total PCIe MSI-X table entries advertised by the primary NIC (`0` if absent).
    pub nic_msix_vectors: u16,
    /// `true` when the primary NIC is AWS Nitro ENA (which reserves MSI-X entry 0
    /// for Admin/AENQ when `table_size >= 2`).
    pub nic_is_ena: bool,
    /// `true` when a PCIe NVMe controller is present.
    pub nvme_present: bool,
    /// Minimum online core count at which `Auto` dedicates Core 0 purely to I/O
    /// on single-queue NICs. Defaults to [`DEFAULT_DEDICATED_IO_CORE_THRESHOLD`] (`8`).
    pub dedicated_io_core_threshold: usize,
}

impl HardwareIoCaps {
    /// Builds [`HardwareIoCaps`] with sensible defaults for `apic_ids`.
    pub fn new(apic_ids: Vec<u32>) -> Self {
        Self {
            apic_ids,
            nic_max_queues: 1,
            nic_msix_vectors: 0,
            nic_is_ena: false,
            nvme_present: false,
            dedicated_io_core_threshold: DEFAULT_DEDICATED_IO_CORE_THRESHOLD,
        }
    }

    /// Number of online CPU cores (`>= 1`).
    #[inline]
    pub fn online_cores(&self) -> usize {
        self.apic_ids.len().max(1)
    }

    /// Number of MSI-X vectors available for NIC RX data queues.
    #[inline]
    pub const fn usable_nic_msix_vectors(&self) -> u16 {
        if self.nic_is_ena && self.nic_msix_vectors >= 2 {
            self.nic_msix_vectors - 1
        } else {
            self.nic_msix_vectors
        }
    }
}

/// Resolved queue counts, per-queue MSI-X routes, IRQ slot assignments, and
/// compute shard placement returned by [`resolve_io_topology`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoTopologyPlan {
    /// Active resolved mode (`sq-shared-bsp`, `sq-dedicated-io`, `mq-per-core`, or `poll-mode`).
    pub mode: ResolvedIoMode,
    /// Number of NIC RX/TX queue pairs to initialize (`>= 1`).
    pub net_queue_count: u16,
    /// Runtime device IRQ slot (`0..64`) assigned to each NIC RX queue.
    pub net_irq_slots: Vec<u8>,
    /// Per-queue PCIe MSI-X routes (`empty` in `PollMode` or when MSI-X is absent).
    pub net_msix_routes: Vec<MsixRoute>,
    /// Number of per-core NVMe I/O queues to request (`>= 1`).
    pub nvme_queue_count: u16,
    /// Logical core index running the primary control-plane I/O / DHCPv4 loop (`0`).
    pub io_core_index: usize,
    /// Logical core indices assigned to application compute shards.
    ///
    /// - `0..online_cores` in `SingleQueueShared`, `MultiQueuePerCore`, and `PollMode`
    /// - `1..online_cores` in `SingleQueueDedicatedIo` (Core 0 is 100% dedicated to I/O)
    pub compute_core_indices: Vec<usize>,
}

impl IoTopologyPlan {
    /// Short telemetry label for this plan's mode.
    #[inline]
    pub const fn label(&self) -> &'static str {
        self.mode.as_str()
    }

    /// Returns `true` if multiple NIC RX/TX queue pairs are active.
    #[inline]
    pub const fn uses_multi_queue_net(&self) -> bool {
        self.net_queue_count > 1
    }

    /// Returns `true` if Core 0 is dedicated solely to I/O and excluded from compute shards.
    #[inline]
    pub const fn is_dedicated_io_core(&self) -> bool {
        matches!(self.mode, ResolvedIoMode::SingleQueueDedicatedIo)
    }

    /// Builds a minimal single-core / single-queue fallback plan when probing
    /// without an explicit topology policy.
    pub fn legacy_single_queue(route: Option<MsixRoute>, nvme_queues: u16) -> Self {
        Self {
            mode: ResolvedIoMode::SingleQueueShared,
            net_queue_count: 1,
            net_irq_slots: alloc::vec![0],
            net_msix_routes: route.into_iter().collect(),
            nvme_queue_count: nvme_queues.max(1),
            io_core_index: 0,
            compute_core_indices: alloc::vec![0],
        }
    }
}

/// Resolves an [`IoTopologyPolicy`] against discovered [`HardwareIoCaps`].
///
/// `slot_to_vector` maps a runtime device IRQ slot (`0..64`) to its CPU IDT
/// vector (for example `glommio_metal_runtime::device_irq_vector`).
pub fn resolve_io_topology(
    policy: IoTopologyPolicy,
    caps: &HardwareIoCaps,
    slot_to_vector: impl Fn(u8) -> Option<u8>,
) -> IoTopologyPlan {
    let online_cores = caps.online_cores();
    let max_hw_queues = usize::from(caps.nic_max_queues.max(1));
    let usable_msix = usize::from(caps.usable_nic_msix_vectors());
    let dedicated_threshold = caps.dedicated_io_core_threshold.max(2);

    let apic_for = |core_idx: usize| -> u32 {
        caps.apic_ids
            .get(core_idx)
            .copied()
            .unwrap_or(core_idx as u32)
    };

    let build_msix_routes = |count: usize| -> (Vec<u8>, Vec<MsixRoute>) {
        let mut slots = Vec::with_capacity(count);
        let mut routes = Vec::with_capacity(count);
        for i in 0..count {
            let slot = i as u8;
            slots.push(slot);
            if i < usable_msix
                && let Some(vec_num) = slot_to_vector(slot)
            {
                routes.push(MsixRoute::new(apic_for(i), vec_num));
            }
        }
        (slots, routes)
    };

    let mode = match policy {
        IoTopologyPolicy::Auto => {
            if online_cores >= 2 && max_hw_queues >= 2 && usable_msix >= 2 {
                ResolvedIoMode::MultiQueuePerCore
            } else if online_cores >= dedicated_threshold {
                ResolvedIoMode::SingleQueueDedicatedIo
            } else {
                ResolvedIoMode::SingleQueueShared
            }
        }
        IoTopologyPolicy::MultiQueuePerCore => {
            if online_cores >= 2 && max_hw_queues >= 2 {
                ResolvedIoMode::MultiQueuePerCore
            } else {
                ResolvedIoMode::SingleQueueShared
            }
        }
        IoTopologyPolicy::SingleQueueDedicatedIo => {
            if online_cores >= 2 {
                ResolvedIoMode::SingleQueueDedicatedIo
            } else {
                ResolvedIoMode::SingleQueueShared
            }
        }
        IoTopologyPolicy::SingleQueueShared => ResolvedIoMode::SingleQueueShared,
        IoTopologyPolicy::PollMode => ResolvedIoMode::PollMode,
    };

    let nvme_queue_count = online_cores.clamp(1, MAX_IO_TOPOLOGY_QUEUES) as u16;

    match mode {
        ResolvedIoMode::MultiQueuePerCore => {
            let msix_cap = if usable_msix >= 2 {
                usable_msix
            } else {
                MAX_IO_TOPOLOGY_QUEUES
            };
            let q = online_cores
                .min(max_hw_queues)
                .min(msix_cap)
                .clamp(1, MAX_IO_TOPOLOGY_QUEUES);
            let (net_irq_slots, net_msix_routes) = build_msix_routes(q);
            IoTopologyPlan {
                mode,
                net_queue_count: q as u16,
                net_irq_slots,
                net_msix_routes,
                nvme_queue_count,
                io_core_index: 0,
                compute_core_indices: (0..online_cores).collect(),
            }
        }
        ResolvedIoMode::SingleQueueDedicatedIo => {
            let (net_irq_slots, net_msix_routes) = build_msix_routes(1);
            IoTopologyPlan {
                mode,
                net_queue_count: 1,
                net_irq_slots,
                net_msix_routes,
                nvme_queue_count,
                io_core_index: 0,
                compute_core_indices: (1..online_cores).collect(),
            }
        }
        ResolvedIoMode::SingleQueueShared => {
            let (net_irq_slots, net_msix_routes) = build_msix_routes(1);
            IoTopologyPlan {
                mode,
                net_queue_count: 1,
                net_irq_slots,
                net_msix_routes,
                nvme_queue_count,
                io_core_index: 0,
                compute_core_indices: (0..online_cores).collect(),
            }
        }
        ResolvedIoMode::PollMode => {
            let q = online_cores
                .min(max_hw_queues)
                .clamp(1, MAX_IO_TOPOLOGY_QUEUES);
            IoTopologyPlan {
                mode,
                net_queue_count: q as u16,
                net_irq_slots: (0..q).map(|i| i as u8).collect(),
                net_msix_routes: Vec::new(),
                nvme_queue_count,
                io_core_index: 0,
                compute_core_indices: (0..online_cores).collect(),
            }
        }
    }
}
