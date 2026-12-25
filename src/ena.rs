//! Pure-Rust `#![no_std]` AWS Elastic Network Adapter (ENA) poll-mode driver.
//!
//! Implements the Amazon EC2 Nitro ENA register interface (`BAR 0` + optional
//! `BAR 2` Low Latency Queue memory), DMA read-less register reads, Admin Queue
//! (`AQ` / `ACQ` / `AENQ`), and TX/RX I/O submission and completion queues
//! matching the Linux/DPDK `ena_com` ABI.

use alloc::{boxed::Box, vec, vec::Vec};
use core::{
    ptr::{self, NonNull},
    slice,
    sync::atomic::{Ordering, fence},
};

use glommio_metal_hal::{
    addr::{DirectMapOffset, PAGE_SIZE_4K, PhysAddr},
    slab::PageProvider,
};

use crate::pci::{
    MsixRoute, PciBar, PciConfigAccess, PciDeviceInfo, configure_msix,
    enable_memory_and_bus_master, find_msix_cap,
};

/// Amazon PCI vendor ID (`0x1D0F`).
pub const AMAZON_PCI_VENDOR_ID: u16 = 0x1D0F;
/// ENA Physical Function PCI device ID.
pub const ENA_PCI_DEVICE_ID_PF: u16 = 0x0EC2;
/// ENA LLQ-capable Physical Function PCI device ID.
pub const ENA_PCI_DEVICE_ID_LLQ_PF: u16 = 0x1EC2;
/// ENA Virtual Function PCI device ID.
pub const ENA_PCI_DEVICE_ID_VF: u16 = 0xEC20;
/// ENA LLQ-capable Virtual Function PCI device ID (AWS Nitro).
pub const ENA_PCI_DEVICE_ID_LLQ_VF: u16 = 0xEC21;

/// Maximum Ethernet frame length supported by our standard single-slot DMA buffers.
pub const ENA_MAX_FRAME_LEN: usize = 1536;

/// AWS VPC jumbo frame L3 MTU (`9001` bytes, supported on Nitro ENA).
pub const ENA_JUMBO_MTU: u32 = 9001;

// BAR 0 register offsets (verified against Linux `ena_regs_defs.h`).
const REG_VERSION: u16 = 0x00;
const REG_CAPS: u16 = 0x08;
const REG_AQ_BASE_LO: u16 = 0x10;
const REG_AQ_BASE_HI: u16 = 0x14;
const REG_AQ_CAPS: u16 = 0x18;
const REG_ACQ_BASE_LO: u16 = 0x20;
const REG_ACQ_BASE_HI: u16 = 0x24;
const REG_ACQ_CAPS: u16 = 0x28;
const REG_AQ_DB: u16 = 0x2C;
const REG_AENQ_CAPS: u16 = 0x34;
const REG_AENQ_BASE_LO: u16 = 0x38;
const REG_AENQ_BASE_HI: u16 = 0x3C;
const REG_AENQ_HEAD_DB: u16 = 0x44;
const REG_DEV_CTL: u16 = 0x54;
const REG_DEV_STS: u16 = 0x58;
const REG_MMIO_REG_READ: u16 = 0x5C;
const REG_MMIO_RESP_LO: u16 = 0x60;
const REG_MMIO_RESP_HI: u16 = 0x64;

// DEV_CTL / DEV_STS masks.
const DEV_CTL_DEV_RESET: u32 = 1 << 0;
const DEV_STS_READY: u32 = 1 << 0;
const DEV_STS_RESET_IN_PROGRESS: u32 = 1 << 3;
const DEV_STS_FATAL_ERROR: u32 = 1 << 5;

// Admin opcodes & common descriptor flags.
const AQ_OP_CREATE_SQ: u8 = 1;
const AQ_OP_CREATE_CQ: u8 = 3;
const AQ_OP_GET_FEATURE: u8 = 8;
const AQ_OP_SET_FEATURE: u8 = 9;
// `ENA_ADMIN_AQ_COMMON_DESC_CTRL_DATA_INDIRECT_MASK` (`BIT(2)`).
const AQ_FLAGS_CTRL_DATA_INDIRECT: u8 = 1 << 2;

// Admin feature IDs (`enum ena_admin_aq_feature_id`).
const FEAT_DEVICE_ATTRIBUTES: u8 = 1;
const FEAT_MAX_QUEUES_NUM: u8 = 2;
const FEAT_LLQ: u8 = 4;
const FEAT_RSS_HASH_FUNCTION: u8 = 10;
const FEAT_RSS_IND_TABLE: u8 = 12;
const FEAT_OFFLOAD_DESC: u8 = 13;
const FEAT_MTU: u8 = 14;
const FEAT_RSS_HASH_INPUT: u8 = 18;
const FEAT_AENQ_CONFIG: u8 = 26;

// ENA AENQ notification groups (`enum ena_admin_aenq_group`).
const ENA_AENQ_LINK_CHANGE: u16 = 0;
const ENA_AENQ_FATAL_ERROR: u16 = 1;
const ENA_AENQ_WARNING: u16 = 2;
const ENA_AENQ_NOTIFICATION: u16 = 3;
const ENA_AENQ_KEEP_ALIVE: u16 = 4;
const ENA_AENQ_REFRESH_CAPABILITIES: u16 = 5;
const ENA_AENQ_CONF_NOTIFICATIONS: u16 = 6;

// RSS hash functions (`BIT(enum ena_admin_hash_functions)`).
const RSS_HASH_FUNC_TOEPLITZ: u32 = 1 << 1;
const RSS_HASH_FUNC_CRC32: u32 = 1 << 2;

// RSS flow hash input bitmask (`enum ena_admin_flow_hash_fields`).
const RSS_HASH_L3_DA: u16 = 1 << 2;
const RSS_HASH_L3_SA: u16 = 1 << 3;
const RSS_HASH_L4_DP: u16 = 1 << 4;
const RSS_HASH_L4_SP: u16 = 1 << 5;
const RSS_HASH_L3_2TUPLE: u16 = RSS_HASH_L3_DA | RSS_HASH_L3_SA;
const RSS_HASH_L3_L4_4TUPLE: u16 =
    RSS_HASH_L3_DA | RSS_HASH_L3_SA | RSS_HASH_L4_DP | RSS_HASH_L4_SP;

// Standard 40-byte Toeplitz RSS key (`10 * u32` words).
const RSS_DEFAULT_TOEPLITZ_KEY: [u32; 10] = [
    0x6d5a_56da,
    0x255b_0ec2,
    0x4167_253d,
    0x43a3_8fb0,
    0xd0ca_2bcb,
    0xae7b_30b4,
    0x77cb_2da3,
    0x8030_f20c,
    0x6a42_b73b,
    0xbeac_01fa,
];

// Admin placement & completion policies.
const PLACEMENT_HOST: u8 = 1;
const PLACEMENT_DEV_LLQ: u8 = 3;
const COMPLETION_POLICY_DESC: u8 = 0;

// Admin SQ directions.
const SQ_DIR_TX: u8 = 1;
const SQ_DIR_RX: u8 = 2;

// LLQ configuration bits.
const LLQ_INLINE_HEADER: u16 = 1;
const LLQ_ENTRY_SIZE_128B: u16 = 1;
const LLQ_DESCS_BEFORE_HDR_2: u16 = 2;
const LLQ_MULTIPLE_DESCS_PER_ENTRY: u16 = 2;
const LLQ_ENTRY_BYTES: usize = 128;
const LLQ_HEADER_OFFSET: usize = 32; // 2 * 16B TX descriptors
const LLQ_MAX_INLINE_HEADER: usize = LLQ_ENTRY_BYTES - LLQ_HEADER_OFFSET; // 96 bytes

// TX/RX descriptor bitfields (verified against `ena_eth_io_defs.h`).
const TX_DESC_PHASE_SHIFT: u32 = 24;
const TX_DESC_FIRST: u32 = 1 << 26;
const TX_DESC_LAST: u32 = 1 << 27;
const TX_DESC_COMP_REQ: u32 = 1 << 28;
const TX_DESC_REQ_ID_HI_SHIFT: u32 = 16;
const TX_DESC_REQ_ID_LO_SHIFT: u32 = 22;
const TX_DESC_HDR_LEN_SHIFT: u32 = 24;

const RX_DESC_PHASE_MASK: u8 = 1 << 0;
const RX_DESC_FIRST: u8 = 1 << 2;
const RX_DESC_LAST: u8 = 1 << 3;
const RX_DESC_COMP_REQ: u8 = 1 << 4;

const RX_CDESC_PHASE_SHIFT: u32 = 24;
const RX_CDESC_FIRST: u32 = 1 << 26;
const RX_CDESC_LAST: u32 = 1 << 27;

// ENA CQ interrupt flags (`ena_admin_aq_create_cq_cmd::cq_caps_1` and `ena_eth_io_intr_reg`).
const CQ_CAPS1_INTERRUPT_MODE_ENABLED: u8 = 1 << 5;
const ENA_INTR_REG_UNMASK: u32 = 1 << 30;

const ADMIN_QUEUE_DEPTH: u16 = 32;
const AENQ_DEPTH: u16 = 16;
const IO_QUEUE_DEPTH: u16 = 128;
const SLOT_STRIDE: usize = 2048;
const MAX_POLL_ITERS: u32 = 100_000_000;

/// Errors returned by the AWS ENA driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnaError {
    /// PCI function is not an Amazon ENA adapter.
    NotEnaDevice,
    /// Required PCI MMIO BAR (`BAR 0`) is missing or unmapped.
    InvalidBar,
    /// DMA page allocation from [`PageProvider`] failed.
    OutOfMemory,
    /// Device did not become ready or reported fatal error during reset/init.
    DeviceNotReady,
    /// Timed out waiting for MMIO read-less response, reset, or admin command.
    Timeout,
    /// Admin command failed with ENA status code (`ena_admin_aq_completion_status`).
    AdminCommandFailed(u8),
    /// TX ring or buffer pool is full.
    QueueFull,
    /// Ethernet frame is empty or exceeds [`ENA_MAX_FRAME_LEN`].
    InvalidFrame,
}

/// 8-byte ENA physical address structure (`ena_common_mem_addr`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct EnaCommonMemAddr {
    /// Lower 32 bits of DMA physical address.
    pub mem_addr_low: u32,
    /// Upper 16 bits (`47:32`) of DMA physical address.
    pub mem_addr_high: u16,
    /// Reserved (must be zero).
    pub reserved16: u16,
}

const _: () = assert!(core::mem::size_of::<EnaCommonMemAddr>() == 8);

impl EnaCommonMemAddr {
    /// Encodes a 48-bit physical address into an [`EnaCommonMemAddr`].
    #[inline]
    pub const fn from_phys(phys: PhysAddr) -> Self {
        let raw = phys.as_u64();
        Self {
            mem_addr_low: raw as u32,
            mem_addr_high: ((raw >> 32) & 0xFFFF) as u16,
            reserved16: 0,
        }
    }
}

/// 8-byte DMA response buffer written by ENA for read-less MMIO register reads.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
struct EnaMmioReadResp {
    req_id: u16,
    reg_off: u16,
    reg_val: u32,
}

const _: () = assert!(core::mem::size_of::<EnaMmioReadResp>() == 8);

/// 4-byte common Admin Submission Queue header (`ena_admin_aq_common_desc`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct EnaAdminAqCommonDesc {
    /// Command ID in bits `11:0`.
    pub command_id: u16,
    /// Admin opcode (`ena_admin_aq_opcode`).
    pub opcode: u8,
    /// Bit 0 = phase, bit 1 = ctrl_data, bit 2 = ctrl_data_indirect.
    pub flags: u8,
}

/// 64-byte Admin Submission Queue entry (`ena_admin_aq_entry`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct EnaAdminAqEntry {
    /// Common 4-byte command header.
    pub common: EnaAdminAqCommonDesc,
    /// Command-specific payload words `1..16`.
    pub data: [u32; 15],
}

const _: () = assert!(core::mem::size_of::<EnaAdminAqEntry>() == 64);

/// 8-byte common Admin Completion Queue header (`ena_admin_acq_common_desc`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct EnaAdminAcqCommonDesc {
    /// Matching command ID (`bits 11:0`).
    pub command: u16,
    /// Completion status (`0` = `ENA_ADMIN_SUCCESS`).
    pub status: u8,
    /// Bit 0 = phase.
    pub flags: u8,
    /// Extended status code.
    pub extended_status: u16,
    /// Current AQ head index consumed by hardware.
    pub sq_head_indx: u16,
}

/// 64-byte Admin Completion Queue entry (`ena_admin_acq_entry`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct EnaAdminAcqEntry {
    /// Common 8-byte completion header.
    pub common: EnaAdminAcqCommonDesc,
    /// Response-specific payload words `2..16`.
    pub data: [u32; 14],
}

const _: () = assert!(core::mem::size_of::<EnaAdminAcqEntry>() == 64);

/// 16-byte ENA Ethernet TX descriptor (`ena_eth_io_tx_desc`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct EnaEthIoTxDesc {
    /// Packet length, `req_id[15:10]`, phase, first/last/comp_req flags.
    pub len_ctrl: u32,
    /// Offload control bits and `req_id[9:0]` in bits `31:22`.
    pub meta_ctrl: u32,
    /// Lower 32 bits of TX buffer physical address.
    pub buff_addr_lo: u32,
    /// Upper 16 bits of TX buffer physical address (`15:0`) and header length (`31:24`).
    pub buff_addr_hi_hdr_sz: u32,
}

const _: () = assert!(core::mem::size_of::<EnaEthIoTxDesc>() == 16);

impl EnaEthIoTxDesc {
    /// Builds a single-fragment TX descriptor matching `ena_com_prepare_tx`.
    #[inline]
    pub const fn single_buffer(
        phys: PhysAddr,
        buf_len: u16,
        header_len: u8,
        req_id: u16,
        phase: bool,
    ) -> Self {
        let req_hi = ((req_id >> 10) as u32) & 0x3F;
        let req_lo = (req_id & 0x3FF) as u32;
        let len_ctrl = (buf_len as u32)
            | (req_hi << TX_DESC_REQ_ID_HI_SHIFT)
            | ((phase as u32) << TX_DESC_PHASE_SHIFT)
            | TX_DESC_FIRST
            | TX_DESC_LAST
            | TX_DESC_COMP_REQ;
        let meta_ctrl = req_lo << TX_DESC_REQ_ID_LO_SHIFT;
        let raw_phys = phys.as_u64();
        let buff_addr_lo = raw_phys as u32;
        let buff_addr_hi_hdr_sz =
            (((raw_phys >> 32) as u32) & 0xFFFF) | ((header_len as u32) << TX_DESC_HDR_LEN_SHIFT);
        Self {
            len_ctrl,
            meta_ctrl,
            buff_addr_lo,
            buff_addr_hi_hdr_sz,
        }
    }
}

/// 8-byte ENA Ethernet TX completion descriptor (`ena_eth_io_tx_cdesc`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct EnaEthIoTxCdesc {
    /// Completed TX request ID.
    pub req_id: u16,
    /// Completion status.
    pub status: u8,
    /// Bit 0 = phase.
    pub flags: u8,
    /// Submission queue ID.
    pub sub_qid: u16,
    /// Submission queue head index.
    pub sq_head_idx: u16,
}

const _: () = assert!(core::mem::size_of::<EnaEthIoTxCdesc>() == 8);

/// 16-byte ENA Ethernet RX submission descriptor (`ena_eth_io_rx_desc`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct EnaEthIoRxDesc {
    /// Buffer length in bytes (`0` means 64 KiB).
    pub length: u16,
    /// Reserved (MBZ).
    pub reserved2: u8,
    /// Phase (`bit 0`), `first` (`bit 2`), `last` (`bit 3`), `comp_req` (`bit 4`).
    pub ctrl: u8,
    /// Request ID returned in RX completion descriptor.
    pub req_id: u16,
    /// Reserved (MBZ).
    pub reserved6: u16,
    /// Lower 32 bits of RX buffer physical address.
    pub buff_addr_lo: u32,
    /// Upper 16 bits (`47:32`) of RX buffer physical address.
    pub buff_addr_hi: u16,
    /// Reserved (MBZ).
    pub reserved16_w3: u16,
}

const _: () = assert!(core::mem::size_of::<EnaEthIoRxDesc>() == 16);

impl EnaEthIoRxDesc {
    /// Builds a single-buffer RX descriptor matching `ena_com_add_single_rx_desc`.
    #[inline]
    pub const fn single_buffer(phys: PhysAddr, len: u16, req_id: u16, phase: bool) -> Self {
        let raw_phys = phys.as_u64();
        Self {
            length: len,
            reserved2: 0,
            ctrl: RX_DESC_FIRST
                | RX_DESC_LAST
                | RX_DESC_COMP_REQ
                | ((phase as u8) & RX_DESC_PHASE_MASK),
            req_id,
            reserved6: 0,
            buff_addr_lo: raw_phys as u32,
            buff_addr_hi: ((raw_phys >> 32) & 0xFFFF) as u16,
            reserved16_w3: 0,
        }
    }
}

/// 16-byte ENA Ethernet RX completion descriptor (`ena_eth_io_rx_cdesc_base`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct EnaEthIoRxCdescBase {
    /// Status word: phase (`bit 24`), first (`bit 26`), last (`bit 27`), proto/csum flags.
    pub status: u32,
    /// Received byte count in this fragment.
    pub length: u16,
    /// Matching RX request ID (`0..IO_QUEUE_DEPTH`).
    pub req_id: u16,
    /// RSS hash.
    pub hash: u32,
    /// Submission queue ID.
    pub sub_qid: u16,
    /// Starting byte offset of packet data within the buffer.
    pub offset: u8,
    /// Reserved.
    pub reserved: u8,
}

const _: () = assert!(core::mem::size_of::<EnaEthIoRxCdescBase>() == 16);

/// Decoded ENA device attributes from `GET_FEATURE(ENA_ADMIN_DEVICE_ATTRIBUTES)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnaDeviceAttributes {
    /// Hardware implementation ID.
    pub impl_id: u32,
    /// Device firmware version.
    pub device_version: u32,
    /// Bitmask of supported admin feature IDs.
    pub supported_features: u32,
    /// Bitmask of device capability flags.
    pub capabilities: u32,
    /// Supported DMA physical address width in bits.
    pub phys_addr_width: u32,
    /// Ethernet unicast MAC address assigned by Nitro.
    pub mac_addr: [u8; 6],
    /// Maximum supported L3 MTU in bytes.
    pub max_mtu: u32,
}

/// Decodes `GET_FEATURE(ENA_ADMIN_DEVICE_ATTRIBUTES)` response payload words.
pub fn decode_device_attributes(data: &[u32; 14]) -> EnaDeviceAttributes {
    let w6 = data[6].to_le_bytes();
    let w7 = data[7].to_le_bytes();
    EnaDeviceAttributes {
        impl_id: data[0],
        device_version: data[1],
        supported_features: data[2],
        capabilities: data[3],
        phys_addr_width: data[4],
        mac_addr: [w6[0], w6[1], w6[2], w6[3], w7[0], w7[1]],
        max_mtu: data[8],
    }
}

/// TX queue placement mode negotiated with ENA firmware.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnaTxPlacement {
    /// Regular host-memory TX submission ring (`ENA_ADMIN_PLACEMENT_POLICY_HOST`).
    HostMemory,
    /// Device-memory Low Latency Queue (`ENA_ADMIN_PLACEMENT_POLICY_DEV` via `BAR 2`).
    LowLatencyQueue {
        /// Mapped virtual base of the TX LLQ ring inside `BAR 2`.
        llq_ring_virt: usize,
    },
}

/// Disjoint TX submission/completion ring and DMA buffer pool for [`EnaDevice`].
#[derive(Debug)]
pub struct EnaTx {
    tx_placement: EnaTxPlacement,
    tx_sq_virt: NonNull<EnaEthIoTxDesc>,
    tx_cq_virt: NonNull<EnaEthIoTxCdesc>,
    tx_sq_db: usize,
    tx_sq_tail: u32,
    tx_sq_phase: bool,
    tx_cq_head: u32,
    tx_cq_phase: bool,
    tx_pool_virt: NonNull<u8>,
    tx_pool_phys: PhysAddr,
    tx_free_slots: Vec<u16>,
    drop_scratch: Box<[u8; ENA_MAX_FRAME_LEN]>,
    tx_drops: u64,
    defer_doorbell: bool,
    doorbell_dirty: bool,
    doorbell_rings: u64,
    tx_packets: u64,
}

// SAFETY: `EnaTx` exclusively owns its TX DMA rings, buffer pool, and doorbell MMIO.
unsafe impl Send for EnaTx {}

struct EnaTxSlotGuard<'a> {
    free_slots: &'a mut Vec<u16>,
    slot: Option<u16>,
}

impl Drop for EnaTxSlotGuard<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            self.free_slots.push(slot);
        }
    }
}

impl EnaTx {
    /// Reclaims completed TX DMA slots from the TX completion ring.
    pub fn reclaim_tx(&mut self) -> usize {
        let mask = u32::from(IO_QUEUE_DEPTH - 1);
        let mut reclaimed = 0usize;
        loop {
            let idx = (self.tx_cq_head & mask) as usize;
            // SAFETY: `idx < IO_QUEUE_DEPTH` fits inside our 4 KiB TX CQ page.
            let cdesc_ptr = unsafe { self.tx_cq_virt.as_ptr().add(idx) };
            // SAFETY: Volatile read of TX CQE phase flag.
            let flags = unsafe { ptr::read_volatile(ptr::addr_of!((*cdesc_ptr).flags)) };
            if (flags & 1) != u8::from(self.tx_cq_phase) {
                break;
            }
            fence(Ordering::Acquire);
            // SAFETY: Hardware finished writing this TX completion entry.
            let cdesc = unsafe { ptr::read_volatile(cdesc_ptr) };
            if cdesc.req_id < IO_QUEUE_DEPTH {
                self.tx_free_slots.push(cdesc.req_id);
            }
            self.tx_cq_head = self.tx_cq_head.wrapping_add(1);
            if (self.tx_cq_head & mask) == 0 {
                self.tx_cq_phase = !self.tx_cq_phase;
            }
            reclaimed += 1;
        }
        reclaimed
    }

    /// Returns `true` if at least one TX DMA buffer slot is free (after reclaiming).
    #[inline]
    pub fn has_free_slot(&mut self) -> bool {
        self.reclaim_tx();
        !self.tx_free_slots.is_empty()
    }

    /// Total frames dropped due to TX queue exhaustion or invalid frame length.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.tx_drops
    }

    fn submit_slot(&mut self, slot: u16, frame_len: usize) {
        let byte_off = usize::from(slot) * SLOT_STRIDE;
        let buf_phys = PhysAddr::new(self.tx_pool_phys.as_u64() + byte_off as u64);
        let mask = u32::from(IO_QUEUE_DEPTH - 1);
        let ring_idx = (self.tx_sq_tail & mask) as usize;

        match self.tx_placement {
            EnaTxPlacement::HostMemory => {
                let desc = EnaEthIoTxDesc::single_buffer(
                    buf_phys,
                    frame_len as u16,
                    0,
                    slot,
                    self.tx_sq_phase,
                );
                // SAFETY: `ring_idx < IO_QUEUE_DEPTH` fits inside our 4 KiB TX SQ page.
                unsafe {
                    ptr::write_volatile(self.tx_sq_virt.as_ptr().add(ring_idx), desc);
                }
            }
            EnaTxPlacement::LowLatencyQueue { llq_ring_virt } => {
                let hdr_len = frame_len.min(LLQ_MAX_INLINE_HEADER);
                let rem_len = frame_len - hdr_len;
                let rem_phys = if rem_len > 0 {
                    PhysAddr::new(buf_phys.as_u64() + hdr_len as u64)
                } else {
                    PhysAddr::new(0)
                };
                let desc = EnaEthIoTxDesc::single_buffer(
                    rem_phys,
                    rem_len as u16,
                    hdr_len as u8,
                    slot,
                    self.tx_sq_phase,
                );
                let mut entry = [0u8; LLQ_ENTRY_BYTES];
                // SAFETY: `EnaEthIoTxDesc` is 16 bytes, `#[repr(C)]`, fits at `entry[0..16]`.
                unsafe {
                    ptr::write_unaligned(entry.as_mut_ptr().cast::<EnaEthIoTxDesc>(), desc);
                    let hdr_src =
                        slice::from_raw_parts(self.tx_pool_virt.as_ptr().add(byte_off), hdr_len);
                    entry[LLQ_HEADER_OFFSET..LLQ_HEADER_OFFSET + hdr_len].copy_from_slice(hdr_src);
                }
                fence(Ordering::Release);
                let dst = llq_ring_virt + ring_idx * LLQ_ENTRY_BYTES;
                // Push the 128-byte LLQ entry into device memory BAR 2 in 64-bit chunks.
                for w in 0..(LLQ_ENTRY_BYTES / 8) {
                    let word = u64::from_le_bytes(entry[w * 8..(w + 1) * 8].try_into().unwrap());
                    // SAFETY: `dst` lies inside mapped LLQ BAR 2 region.
                    unsafe {
                        ptr::write_volatile(
                            ptr::with_exposed_provenance_mut::<u64>(dst + w * 8),
                            word,
                        );
                    }
                }
            }
        }

        fence(Ordering::Release);
        self.tx_sq_tail = self.tx_sq_tail.wrapping_add(1);
        if (self.tx_sq_tail & mask) == 0 {
            self.tx_sq_phase = !self.tx_sq_phase;
        }
        self.tx_packets = self.tx_packets.saturating_add(1);
        if self.defer_doorbell {
            self.doorbell_dirty = true;
        } else {
            self.ring_tx_doorbell();
        }
    }

    #[inline]
    fn ring_tx_doorbell(&mut self) {
        fence(Ordering::Release);
        // SAFETY: `tx_sq_db` is the BAR 0 doorbell address returned by `CREATE_SQ`.
        unsafe {
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u32>(self.tx_sq_db),
                self.tx_sq_tail,
            );
        }
        self.doorbell_rings = self.doorbell_rings.saturating_add(1);
    }

    #[inline]
    fn flush_doorbell(&mut self) {
        if self.doorbell_dirty {
            self.doorbell_dirty = false;
            self.ring_tx_doorbell();
        }
    }

    /// Zero-copy transmit: passes a mutable slice directly inside a free TX DMA
    /// slot to `f`, then submits the descriptor and rings the TX doorbell.
    pub fn send_in_place<R, F>(&mut self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        self.reclaim_tx();
        let maybe_slot = if len > 0 && len <= ENA_MAX_FRAME_LEN {
            self.tx_free_slots.pop()
        } else {
            None
        };

        if let Some(slot) = maybe_slot {
            let byte_off = usize::from(slot) * SLOT_STRIDE;
            let mut guard = EnaTxSlotGuard {
                free_slots: &mut self.tx_free_slots,
                slot: Some(slot),
            };
            // SAFETY: `slot` is exclusively owned in `tx_pool_virt` until submitted.
            let result = unsafe {
                let dst = slice::from_raw_parts_mut(self.tx_pool_virt.as_ptr().add(byte_off), len);
                f(dst)
            };
            guard.slot = None;
            drop(guard);
            self.submit_slot(slot, len);
            result
        } else {
            self.tx_drops = self.tx_drops.saturating_add(1);
            if len <= self.drop_scratch.len() {
                f(&mut self.drop_scratch[..len])
            } else {
                let mut oversized = vec![0u8; len];
                f(&mut oversized)
            }
        }
    }

    /// Transmits a raw Ethernet frame (`frame.len() <= ENA_MAX_FRAME_LEN`).
    pub fn send(&mut self, frame: &[u8]) -> Result<(), EnaError> {
        if frame.is_empty() || frame.len() > ENA_MAX_FRAME_LEN {
            return Err(EnaError::InvalidFrame);
        }
        self.reclaim_tx();
        let slot = self.tx_free_slots.pop().ok_or(EnaError::QueueFull)?;
        let byte_off = usize::from(slot) * SLOT_STRIDE;
        // SAFETY: Exclusive TX DMA slot buffer.
        unsafe {
            ptr::copy_nonoverlapping(
                frame.as_ptr(),
                self.tx_pool_virt.as_ptr().add(byte_off),
                frame.len(),
            );
        }
        self.submit_slot(slot, frame.len());
        Ok(())
    }
}

/// Disjoint RX submission/completion ring and DMA buffer pool for [`EnaDevice`].
#[derive(Debug)]
pub struct EnaRx {
    rx_sq_virt: NonNull<EnaEthIoRxDesc>,
    rx_cq_virt: NonNull<EnaEthIoRxCdescBase>,
    rx_sq_db: usize,
    rx_intr_unmask_reg: usize,
    rx_sq_tail: u32,
    rx_sq_phase: bool,
    rx_cq_head: u32,
    rx_cq_phase: bool,
    rx_pool_virt: NonNull<u8>,
    rx_pool_phys: PhysAddr,
    /// Pre-allocated reassembly buffer used only for rare multi-descriptor RX frames.
    reassembly_buf: Box<[u8; ENA_MAX_FRAME_LEN]>,
    defer_doorbell: bool,
    doorbell_dirty: bool,
    doorbell_rings: u64,
    rx_packets: u64,
}

// SAFETY: `EnaRx` exclusively owns its RX DMA rings, buffer pool, and MMIO doorbells.
unsafe impl Send for EnaRx {}

#[derive(Debug, Clone, Copy)]
enum EnaRxBacking {
    /// Zero-copy direct view into `rx_pool_virt[slot]` (common single-fragment path).
    Direct {
        slot: u16,
        offset: usize,
        len: usize,
    },
    /// Pre-allocated reassembly buffer (multi-descriptor RX fallback; fragment slots already reposted).
    Reassembled { len: usize },
}

/// Zero-copy guard borrowing a received Ethernet frame directly from [`EnaRx`].
///
/// Reposts the underlying DMA slot back to hardware and rings the RX doorbell
/// automatically when dropped.
#[derive(Debug)]
pub struct EnaRxBuffer<'a> {
    rx: &'a mut EnaRx,
    backing: EnaRxBacking,
}

impl EnaRxBuffer<'_> {
    /// Returns the received Ethernet frame bytes.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self.backing {
            EnaRxBacking::Direct { slot, offset, len } => {
                let base = usize::from(slot) * SLOT_STRIDE + offset;
                // SAFETY: `slot` completed by hardware (`Acquire` fence ran) and
                // will not be reposted until `Drop`.
                unsafe { slice::from_raw_parts(self.rx.rx_pool_virt.as_ptr().add(base), len) }
            }
            EnaRxBacking::Reassembled { len } => &self.rx.reassembly_buf[..len],
        }
    }
}

impl Drop for EnaRxBuffer<'_> {
    fn drop(&mut self) {
        if let EnaRxBacking::Direct { slot, .. } = self.backing {
            self.rx.post_rx_slot(slot);
            self.rx.notify_or_defer();
        }
    }
}

impl EnaRx {
    fn post_rx_slot(&mut self, slot: u16) {
        let mask = u32::from(IO_QUEUE_DEPTH - 1);
        let ring_idx = (self.rx_sq_tail & mask) as usize;
        let buf_phys =
            PhysAddr::new(self.rx_pool_phys.as_u64() + (usize::from(slot) * SLOT_STRIDE) as u64);
        let desc = EnaEthIoRxDesc::single_buffer(
            buf_phys,
            ENA_MAX_FRAME_LEN as u16,
            slot,
            self.rx_sq_phase,
        );
        // SAFETY: `ring_idx < IO_QUEUE_DEPTH` fits inside our 4 KiB RX SQ page.
        unsafe {
            ptr::write_volatile(self.rx_sq_virt.as_ptr().add(ring_idx), desc);
        }
        self.rx_sq_tail = self.rx_sq_tail.wrapping_add(1);
        if (self.rx_sq_tail & mask) == 0 {
            self.rx_sq_phase = !self.rx_sq_phase;
        }
    }

    #[inline]
    fn ring_rx_doorbell(&mut self) {
        fence(Ordering::Release);
        // SAFETY: `rx_sq_db` is the BAR 0 doorbell address returned by `CREATE_SQ`.
        unsafe {
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u32>(self.rx_sq_db),
                self.rx_sq_tail,
            );
        }
        self.doorbell_rings = self.doorbell_rings.saturating_add(1);
    }

    #[inline]
    fn notify_or_defer(&mut self) {
        if self.defer_doorbell {
            self.doorbell_dirty = true;
        } else {
            self.ring_rx_doorbell();
        }
    }

    #[inline]
    fn flush_doorbell(&mut self) {
        if self.doorbell_dirty {
            self.doorbell_dirty = false;
            self.ring_rx_doorbell();
        }
    }

    /// Returns `true` if the RX completion ring has at least one unconsumed CQE.
    #[inline]
    pub fn has_pending(&self) -> bool {
        let mask = u32::from(IO_QUEUE_DEPTH - 1);
        let idx = (self.rx_cq_head & mask) as usize;
        // SAFETY: `idx < IO_QUEUE_DEPTH` fits inside our 4 KiB RX CQ page.
        let ptr = unsafe { self.rx_cq_virt.as_ptr().add(idx) };
        // SAFETY: Volatile read of CQE status word to check phase bit.
        let status = unsafe { ptr::read_volatile(ptr::addr_of!((*ptr).status)) };
        ((status >> RX_CDESC_PHASE_SHIFT) & 1) == u32::from(self.rx_cq_phase)
    }

    /// Unmasks RX CQ MSI-X interrupts in Nitro (`INTR_UNMASK`, zero delay)
    /// followed by a `SeqCst` fence before checking [`Self::has_pending`].
    #[inline]
    pub fn arm_irq(&self) {
        if self.rx_intr_unmask_reg != 0 {
            // SAFETY: `rx_intr_unmask_reg` is the mapped BAR 0 register from `CREATE_CQ`.
            unsafe {
                ptr::write_volatile(
                    ptr::with_exposed_provenance_mut::<u32>(self.rx_intr_unmask_reg),
                    ENA_INTR_REG_UNMASK,
                );
            }
            fence(Ordering::SeqCst);
        }
    }

    /// Masks RX CQ MSI-X interrupts during NAPI packet drain bursts.
    #[inline]
    pub fn disarm_irq(&self) {
        if self.rx_intr_unmask_reg != 0 {
            // SAFETY: `rx_intr_unmask_reg` is the mapped BAR 0 register from `CREATE_CQ`.
            unsafe {
                ptr::write_volatile(
                    ptr::with_exposed_provenance_mut::<u32>(self.rx_intr_unmask_reg),
                    0u32,
                );
            }
            fence(Ordering::Release);
        }
    }

    /// Pops one received Ethernet frame directly out of the RX DMA ring
    /// (zero-copy on the single-descriptor fast path, zero-allocation on
    /// multi-descriptor reassembly).
    pub fn try_recv_zero_copy(&mut self) -> Option<EnaRxBuffer<'_>> {
        let mask = u32::from(IO_QUEUE_DEPTH - 1);
        loop {
            let first_idx = (self.rx_cq_head & mask) as usize;
            // SAFETY: `first_idx < IO_QUEUE_DEPTH` fits inside our 4 KiB RX CQ page.
            let first_ptr = unsafe { self.rx_cq_virt.as_ptr().add(first_idx) };
            // SAFETY: Volatile read of status word to check phase bit.
            let status = unsafe { ptr::read_volatile(ptr::addr_of!((*first_ptr).status)) };
            if ((status >> RX_CDESC_PHASE_SHIFT) & 1) != u32::from(self.rx_cq_phase) {
                return None;
            }

            // Fast path: single-descriptor frame (`FIRST` and `LAST` both set).
            if (status & RX_CDESC_FIRST) != 0 && (status & RX_CDESC_LAST) != 0 {
                fence(Ordering::Acquire);
                // SAFETY: Hardware completed writing this RX CQE.
                let cdesc = unsafe { ptr::read_volatile(first_ptr) };
                self.rx_cq_head = self.rx_cq_head.wrapping_add(1);
                if (self.rx_cq_head & mask) == 0 {
                    self.rx_cq_phase = !self.rx_cq_phase;
                }
                let slot = cdesc.req_id;
                let pkt_off = usize::from(cdesc.offset);
                let frag_len = usize::from(cdesc.length);
                if slot < IO_QUEUE_DEPTH
                    && frag_len > 0
                    && pkt_off.saturating_add(frag_len) <= SLOT_STRIDE
                {
                    self.rx_packets = self.rx_packets.saturating_add(1);
                    return Some(EnaRxBuffer {
                        rx: self,
                        backing: EnaRxBacking::Direct {
                            slot,
                            offset: pkt_off,
                            len: frag_len,
                        },
                    });
                }
                if slot < IO_QUEUE_DEPTH {
                    self.post_rx_slot(slot);
                    self.notify_or_defer();
                }
                continue;
            }

            // Slow path: gather multi-descriptor packet into pre-allocated reassembly buffer.
            let mut total = 0usize;
            let mut reposted = false;
            let mut frags_consumed = 0u16;
            let mut spins = 0u32;
            while frags_consumed < IO_QUEUE_DEPTH {
                let idx = (self.rx_cq_head & mask) as usize;
                // SAFETY: `idx < IO_QUEUE_DEPTH`.
                let cdesc_ptr = unsafe { self.rx_cq_virt.as_ptr().add(idx) };
                // SAFETY: Volatile read of status word for phase verification.
                let st = unsafe { ptr::read_volatile(ptr::addr_of!((*cdesc_ptr).status)) };
                if ((st >> RX_CDESC_PHASE_SHIFT) & 1) != u32::from(self.rx_cq_phase) {
                    spins += 1;
                    if spins >= MAX_POLL_ITERS {
                        break;
                    }
                    core::hint::spin_loop();
                    continue;
                }
                spins = 0;
                frags_consumed += 1;
                fence(Ordering::Acquire);
                // SAFETY: Hardware completed writing this RX CQE.
                let cdesc = unsafe { ptr::read_volatile(cdesc_ptr) };

                self.rx_cq_head = self.rx_cq_head.wrapping_add(1);
                if (self.rx_cq_head & mask) == 0 {
                    self.rx_cq_phase = !self.rx_cq_phase;
                }

                let slot = cdesc.req_id;
                if slot < IO_QUEUE_DEPTH {
                    let pkt_off = if (st & RX_CDESC_FIRST) != 0 {
                        usize::from(cdesc.offset)
                    } else {
                        0
                    };
                    let frag_len = usize::from(cdesc.length);
                    let slot_base = usize::from(slot) * SLOT_STRIDE;
                    if pkt_off.saturating_add(frag_len) <= SLOT_STRIDE {
                        let copy_len =
                            frag_len.min(self.reassembly_buf.len().saturating_sub(total));
                        if copy_len > 0 {
                            // SAFETY: RX buffer completed by device, `Acquire` fence ran.
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    self.rx_pool_virt.as_ptr().add(slot_base + pkt_off),
                                    self.reassembly_buf.as_mut_ptr().add(total),
                                    copy_len,
                                );
                            }
                            total += copy_len;
                        }
                    }
                    self.post_rx_slot(slot);
                    reposted = true;
                }

                if (st & RX_CDESC_LAST) != 0 {
                    break;
                }
            }

            if reposted {
                self.notify_or_defer();
            }
            if total > 0 {
                self.rx_packets = self.rx_packets.saturating_add(1);
                return Some(EnaRxBuffer {
                    rx: self,
                    backing: EnaRxBacking::Reassembled { len: total },
                });
            }
        }
    }
}

/// Independent secondary per-core AWS ENA TX/RX queue pair created by
/// [`EnaDevice::init_multi_queue`] with its own zero-copy DMA rings and
/// dedicated PCIe MSI-X RX interrupt vector.
#[derive(Debug)]
pub struct EnaQueuePair {
    mac: [u8; 6],
    queue_index: u16,
    msix_enabled: bool,
    tx: EnaTx,
    rx: EnaRx,
}

// SAFETY: `EnaQueuePair` exclusively owns its TX/RX DMA rings, buffer pools,
// and per-queue MMIO doorbell/interrupt registers.
unsafe impl Send for EnaQueuePair {}

impl EnaQueuePair {
    /// Returns the NIC's 6-byte Ethernet MAC address.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        self.mac
    }

    /// Returns the 0-based queue pair index (`>= 1`) owned by this handle.
    #[inline]
    pub const fn queue_index(&self) -> u16 {
        self.queue_index
    }

    /// Returns `true` if PCIe MSI-X interrupts are active for this queue's RX CQ.
    #[inline]
    pub const fn msix_enabled(&self) -> bool {
        self.msix_enabled
    }

    /// Returns `true` if this queue's RX completion queue has an unconsumed packet.
    #[inline]
    pub fn has_rx_pending(&self) -> bool {
        self.rx.has_pending()
    }

    /// Unmasks RX CQ MSI-X interrupts right before checking [`Self::has_rx_pending`] and parking.
    #[inline]
    pub fn arm_rx_irq(&self) {
        if self.msix_enabled {
            self.rx.arm_irq();
        }
    }

    /// Masks RX CQ MSI-X interrupts during NAPI drain bursts.
    #[inline]
    pub fn disarm_rx_irq(&self) {
        if self.msix_enabled {
            self.rx.disarm_irq();
        }
    }

    /// Total frames dropped due to TX queue exhaustion on this queue pair.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.tx.tx_drops()
    }

    /// Total Ethernet frames received on this queue pair.
    #[inline]
    pub const fn rx_packets(&self) -> u64 {
        self.rx.rx_packets
    }

    /// Total Ethernet frames transmitted on this queue pair.
    #[inline]
    pub const fn tx_packets(&self) -> u64 {
        self.tx.tx_packets
    }

    /// Total RX + TX MMIO doorbell writes issued on this queue pair.
    #[inline]
    pub const fn doorbell_rings(&self) -> u64 {
        self.rx
            .doorbell_rings
            .saturating_add(self.tx.doorbell_rings)
    }

    /// Enables SPDK-style RX/TX doorbell coalescing for a poll burst.
    #[inline]
    pub fn begin_batch(&mut self) {
        self.rx.defer_doorbell = true;
        self.tx.defer_doorbell = true;
    }

    /// Ends doorbell coalescing and rings any dirty RX/TX doorbells once.
    #[inline]
    pub fn commit_batch(&mut self) {
        self.rx.defer_doorbell = false;
        self.tx.defer_doorbell = false;
        self.rx.flush_doorbell();
        self.tx.flush_doorbell();
    }

    /// Pops one received frame zero-copy along with a disjoint mutable handle to TX.
    #[inline]
    pub fn receive_zero_copy(&mut self) -> Option<(EnaRxBuffer<'_>, &mut EnaTx)> {
        let rx_buf = self.rx.try_recv_zero_copy()?;
        Some((rx_buf, &mut self.tx))
    }

    /// Returns a mutable TX handle if at least one TX DMA slot is free.
    #[inline]
    pub fn transmit_handle(&mut self) -> Option<&mut EnaTx> {
        self.tx.has_free_slot().then_some(&mut self.tx)
    }

    /// Transmits a raw Ethernet frame on this queue pair.
    #[inline]
    pub fn send(&mut self, frame: &[u8]) -> Result<(), EnaError> {
        self.tx.send(frame)
    }

    /// Polls for one received Ethernet frame into `out`.
    pub fn try_recv(&mut self, out: &mut [u8]) -> Option<usize> {
        let buf = self.rx.try_recv_zero_copy()?;
        let data = buf.as_slice();
        let copy_len = data.len().min(out.len());
        out[..copy_len].copy_from_slice(&data[..copy_len]);
        (copy_len > 0).then_some(copy_len)
    }
}

/// 64-byte ENA Async Event Notification Queue descriptor (`ena_admin_aenq_entry`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(64))]
pub struct EnaAdminAenqEntry {
    /// Event group (`ena_admin_aenq_group`).
    pub group: u16,
    /// Group-specific syndrome code.
    pub syndrome: u16,
    /// Bit 0 = phase flag.
    pub flags: u8,
    /// Reserved bytes.
    pub reserved: [u8; 3],
    /// Low 32 bits of device timestamp.
    pub timestamp_low: u32,
    /// High 32 bits of device timestamp.
    pub timestamp_high: u32,
    /// 48 bytes of group-specific event payload (`12 * u32`).
    pub data: [u32; 12],
}

const _: () = assert!(core::mem::size_of::<EnaAdminAenqEntry>() == 64);

/// Decoded ENA hardware checksum offload capabilities (`FEAT_OFFLOAD_DESC`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EnaOffloadCaps {
    /// Hardware supports IPv4 header checksum TX offload.
    pub tx_ipv4_csum: bool,
    /// Hardware supports TCP/UDP L4 checksum TX offload (IPv4/IPv6).
    pub tx_l4_csum: bool,
    /// Hardware supports IPv4 header checksum RX verification.
    pub rx_ipv4_csum: bool,
    /// Hardware supports TCP/UDP L4 checksum RX verification.
    pub rx_l4_csum: bool,
    /// Raw TX offload bitmask advertised by `FEAT_OFFLOAD_DESC`.
    pub raw_tx: u32,
    /// Raw RX offload bitmask advertised by `FEAT_OFFLOAD_DESC`.
    pub raw_rx: u32,
}

impl EnaOffloadCaps {
    /// Decodes `ena_admin_feature_offload_desc` from `ACQ` completion `data[0..3]`.
    #[must_use]
    pub const fn decode(data: &[u32]) -> Self {
        if data.len() < 3 {
            return Self {
                tx_ipv4_csum: false,
                tx_l4_csum: false,
                rx_ipv4_csum: false,
                rx_l4_csum: false,
                raw_tx: 0,
                raw_rx: 0,
            };
        }
        let raw_tx = data[0];
        let raw_rx = data[2];
        Self {
            tx_ipv4_csum: (raw_tx & (1 << 0)) != 0,
            tx_l4_csum: (raw_tx & ((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4))) != 0,
            rx_ipv4_csum: (raw_rx & (1 << 0)) != 0,
            rx_l4_csum: (raw_rx & ((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4))) != 0,
            raw_tx,
            raw_rx,
        }
    }
}

/// Decoded asynchronous notification event drained from the ENA AENQ ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnaAenqEvent {
    /// Physical/virtual link state transition (`link_up = true` when carrier present).
    LinkChange {
        /// `true` if link is up.
        link_up: bool,
    },
    /// Periodic Nitro firmware watchdog heartbeat (`rx_drops`, `tx_drops`).
    KeepAlive {
        /// Cumulative firmware-reported RX drops.
        rx_drops: u64,
        /// Cumulative firmware-reported TX drops.
        tx_drops: u64,
    },
    /// Fatal hardware/firmware error requiring controller reset (`reset_controller`).
    FatalError {
        /// ENA fatal error syndrome code.
        syndrome: u16,
    },
    /// Non-fatal warning, refresh, or notification event.
    Other {
        /// Raw AENQ group ID.
        group: u16,
        /// Raw syndrome code.
        syndrome: u16,
    },
}

/// Decodes a raw 64-byte [`EnaAdminAenqEntry`] into an [`EnaAenqEvent`].
#[must_use]
pub const fn decode_aenq_entry(entry: &EnaAdminAenqEntry) -> EnaAenqEvent {
    match entry.group {
        ENA_AENQ_LINK_CHANGE => EnaAenqEvent::LinkChange {
            link_up: (entry.data[0] & 1) != 0,
        },
        ENA_AENQ_FATAL_ERROR => EnaAenqEvent::FatalError {
            syndrome: entry.syndrome,
        },
        ENA_AENQ_KEEP_ALIVE => EnaAenqEvent::KeepAlive {
            rx_drops: (entry.data[0] as u64) | ((entry.data[1] as u64) << 32),
            tx_drops: (entry.data[2] as u64) | ((entry.data[3] as u64) << 32),
        },
        group => EnaAenqEvent::Other {
            group,
            syndrome: entry.syndrome,
        },
    }
}

/// Pure-Rust AWS ENA network driver (`BAR 0` + optional `BAR 2` LLQ) with
/// zero-copy DMA RX/TX pools, multi-queue RSS support, AENQ keepalive/reset
/// monitoring, hardware checksum offload discovery, jumbo MTU support, and
/// optional PCIe MSI-X RX interrupts.
#[derive(Debug)]
pub struct EnaDevice {
    reg_bar_virt: usize,
    mmio_resp_virt: NonNull<EnaMmioReadResp>,
    mmio_resp_phys: PhysAddr,
    mmio_seq: u16,
    readless_mmio: bool,
    attrs: EnaDeviceAttributes,
    offloads: EnaOffloadCaps,
    configured_mtu: u32,
    msix_enabled: bool,
    rss_configured: bool,

    // Admin queue & AENQ state.
    aq_virt: NonNull<EnaAdminAqEntry>,
    acq_virt: NonNull<EnaAdminAcqEntry>,
    aenq_virt: NonNull<EnaAdminAenqEntry>,
    aq_tail: u16,
    aq_phase: bool,
    acq_head: u16,
    acq_phase: bool,
    aenq_head: u16,
    aenq_phase: bool,
    aenq_keepalive_count: u64,
    link_up: bool,
    needs_reset: bool,
    next_cmd_id: u16,

    // Disjoint TX (QID 0) and RX (QID 1) queue pairs.
    tx: EnaTx,
    rx: EnaRx,
}

// SAFETY: `EnaDevice` exclusively owns its DMA rings, buffer pools, and MMIO mapping.
unsafe impl Send for EnaDevice {}

impl EnaDevice {
    /// Returns `true` if `dev` is an Amazon ENA PCIe network function.
    #[inline]
    pub const fn matches(dev: &PciDeviceInfo) -> bool {
        dev.vendor_id == AMAZON_PCI_VENDOR_ID
            && matches!(
                dev.device_id,
                ENA_PCI_DEVICE_ID_PF
                    | ENA_PCI_DEVICE_ID_LLQ_PF
                    | ENA_PCI_DEVICE_ID_VF
                    | ENA_PCI_DEVICE_ID_LLQ_VF
            )
    }

    /// Initializes a poll-mode AWS ENA device at `dev`, resets the controller,
    /// negotiates attributes/MTU/LLQ, creates one TX and one RX queue pair, and
    /// pre-posts all RX DMA buffers.
    ///
    /// # Safety
    ///
    /// `dev`'s memory BARs (`BAR 0`, and `BAR 2` when present) must be mapped
    /// readable/writable as MMIO via `direct_map`.
    pub unsafe fn init<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        dev: &PciDeviceInfo,
        direct_map: DirectMapOffset,
        pages: &mut P,
    ) -> Result<Self, EnaError> {
        // SAFETY: Caller guarantees mapped MMIO BARs.
        unsafe { Self::init_with_msix(access, dev, direct_map, pages, None) }
    }

    /// Initializes an AWS ENA device at `dev` and, when `rx_msix` is
    /// `Some(route)`, enables PCIe MSI-X and binds the RX completion queue to
    /// `route` (falling back cleanly to poll mode if MSI-X is unavailable).
    ///
    /// # Safety
    ///
    /// `dev`'s memory BARs (`BAR 0`, `BAR 2` when present, and MSI-X table BAR)
    /// must be mapped readable/writable as MMIO via `direct_map`, and an IDT
    /// handler must already be installed at `route.cpu_vector`.
    pub unsafe fn init_with_msix<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        dev: &PciDeviceInfo,
        direct_map: DirectMapOffset,
        pages: &mut P,
        rx_msix: Option<MsixRoute>,
    ) -> Result<Self, EnaError> {
        let routes_buf;
        let routes: &[MsixRoute] = match rx_msix {
            Some(r) => {
                routes_buf = [r];
                &routes_buf
            }
            None => &[],
        };
        // SAFETY: Caller upholds MMIO BAR and IDT contracts.
        let (primary, _extra) =
            unsafe { Self::init_multi_queue(access, dev, direct_map, pages, 1, routes) }?;
        Ok(primary)
    }

    /// Initializes an AWS ENA device with up to `desired_queues` independent
    /// TX/RX queue pairs (`primary` queue 0 + `extra` queues `1..active`),
    /// per-queue PCIe MSI-X routing (`rx_msix_routes`), and hardware RSS
    /// indirection table distribution across all active RX queues.
    ///
    /// # Safety
    ///
    /// `dev`'s memory BARs (`BAR 0`, `BAR 2` when present, and MSI-X table BAR)
    /// must be mapped readable/writable as MMIO via `direct_map`, and valid IDT
    /// handlers must be installed for every vector in `rx_msix_routes`.
    pub unsafe fn init_multi_queue<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        dev: &PciDeviceInfo,
        direct_map: DirectMapOffset,
        pages: &mut P,
        desired_queues: u16,
        rx_msix_routes: &[MsixRoute],
    ) -> Result<(Self, Vec<EnaQueuePair>), EnaError> {
        if !Self::matches(dev) {
            return Err(EnaError::NotEnaDevice);
        }
        let reg_bar_phys = match dev.bars[0] {
            Some(PciBar::Memory { base, size, .. }) if size >= 0x1000 => base,
            _ => return Err(EnaError::InvalidBar),
        };
        let reg_bar_virt = direct_map
            .phys_to_virt(reg_bar_phys)
            .ok_or(EnaError::InvalidBar)?
            .as_u64() as usize;

        let mem_bar_virt = match dev.bars[2] {
            Some(PciBar::Memory { base, size, .. }) if size >= 0x1000 => {
                direct_map.phys_to_virt(base).map(|v| v.as_u64() as usize)
            }
            _ => None,
        };

        enable_memory_and_bus_master(access, dev.addr);

        // Allocate DMA pages for MMIO read-less response, AQ, ACQ, and AENQ.
        let (mmio_raw, mmio_resp_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
        let (aq_raw, aq_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
        let (acq_raw, acq_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
        let (aenq_raw, aenq_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;

        // Allocate TX/RX SQ/CQ rings (1 page each holds up to 256 16-byte descriptors).
        let (tx_sq_raw, tx_sq_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
        let (tx_cq_raw, tx_cq_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
        let (rx_sq_raw, rx_sq_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
        let (rx_cq_raw, rx_cq_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;

        let pool_pages =
            (usize::from(IO_QUEUE_DEPTH) * SLOT_STRIDE).div_ceil(PAGE_SIZE_4K as usize);
        let (tx_pool_virt, tx_pool_phys) =
            pages.alloc_pages(pool_pages).ok_or(EnaError::OutOfMemory)?;
        let (rx_pool_virt, rx_pool_phys) =
            pages.alloc_pages(pool_pages).ok_or(EnaError::OutOfMemory)?;

        // SAFETY: All pages are freshly allocated and exclusively owned.
        unsafe {
            for p in [
                mmio_raw, aq_raw, acq_raw, aenq_raw, tx_sq_raw, tx_cq_raw, rx_sq_raw, rx_cq_raw,
            ] {
                ptr::write_bytes(p.as_ptr(), 0, PAGE_SIZE_4K as usize);
            }
            ptr::write_bytes(
                tx_pool_virt.as_ptr(),
                0,
                pool_pages * (PAGE_SIZE_4K as usize),
            );
            ptr::write_bytes(
                rx_pool_virt.as_ptr(),
                0,
                pool_pages * (PAGE_SIZE_4K as usize),
            );
        }

        let mut tx_free_slots = Vec::with_capacity(usize::from(IO_QUEUE_DEPTH));
        for slot in (0..IO_QUEUE_DEPTH).rev() {
            tx_free_slots.push(slot);
        }

        let mut ena = Self {
            reg_bar_virt,
            mmio_resp_virt: mmio_raw.cast::<EnaMmioReadResp>(),
            mmio_resp_phys,
            mmio_seq: 0,
            readless_mmio: true,
            attrs: EnaDeviceAttributes {
                impl_id: 0,
                device_version: 0,
                supported_features: 0,
                capabilities: 0,
                phys_addr_width: 48,
                mac_addr: [0; 6],
                max_mtu: 1500,
            },
            offloads: EnaOffloadCaps::default(),
            configured_mtu: 1500,
            msix_enabled: false,
            rss_configured: false,
            aq_virt: aq_raw.cast::<EnaAdminAqEntry>(),
            acq_virt: acq_raw.cast::<EnaAdminAcqEntry>(),
            aenq_virt: aenq_raw.cast::<EnaAdminAenqEntry>(),
            aq_tail: 0,
            aq_phase: true,
            acq_head: 0,
            acq_phase: true,
            aenq_head: 0,
            aenq_phase: true,
            aenq_keepalive_count: 0,
            link_up: true,
            needs_reset: false,
            next_cmd_id: 0,
            tx: EnaTx {
                tx_placement: EnaTxPlacement::HostMemory,
                tx_sq_virt: tx_sq_raw.cast::<EnaEthIoTxDesc>(),
                tx_cq_virt: tx_cq_raw.cast::<EnaEthIoTxCdesc>(),
                tx_sq_db: 0,
                tx_sq_tail: 0,
                tx_sq_phase: true,
                tx_cq_head: 0,
                tx_cq_phase: true,
                tx_pool_virt,
                tx_pool_phys,
                tx_free_slots,
                drop_scratch: Box::new([0u8; ENA_MAX_FRAME_LEN]),
                tx_drops: 0,
                defer_doorbell: false,
                doorbell_dirty: false,
                doorbell_rings: 0,
                tx_packets: 0,
            },
            rx: EnaRx {
                rx_sq_virt: rx_sq_raw.cast::<EnaEthIoRxDesc>(),
                rx_cq_virt: rx_cq_raw.cast::<EnaEthIoRxCdescBase>(),
                rx_sq_db: 0,
                rx_intr_unmask_reg: 0,
                rx_sq_tail: 0,
                rx_sq_phase: true,
                rx_cq_head: 0,
                rx_cq_phase: true,
                rx_pool_virt,
                rx_pool_phys,
                reassembly_buf: Box::new([0u8; ENA_MAX_FRAME_LEN]),
                defer_doorbell: false,
                doorbell_dirty: false,
                doorbell_rings: 0,
                rx_packets: 0,
            },
        };

        // 1. Register read-less MMIO response address and verify device ready.
        ena.write_mmio_resp_addr();
        let _ver = ena.read_reg(REG_VERSION)?;
        let _caps = ena.read_reg(REG_CAPS)?;
        let sts = ena.read_reg(REG_DEV_STS)?;
        if (sts & DEV_STS_READY) == 0 || (sts & DEV_STS_FATAL_ERROR) != 0 {
            return Err(EnaError::DeviceNotReady);
        }

        // 2. Clean device reset sequence matching `ena_com_dev_reset`.
        ena.reset_device()?;

        // 3. Configure Admin SQ, Admin CQ, and AENQ registers.
        ena.write_reg(REG_AQ_BASE_LO, aq_phys.as_u64() as u32);
        ena.write_reg(REG_AQ_BASE_HI, (aq_phys.as_u64() >> 32) as u32);
        ena.write_reg(REG_ACQ_BASE_LO, acq_phys.as_u64() as u32);
        ena.write_reg(REG_ACQ_BASE_HI, (acq_phys.as_u64() >> 32) as u32);
        let aq_caps =
            u32::from(ADMIN_QUEUE_DEPTH) | ((core::mem::size_of::<EnaAdminAqEntry>() as u32) << 16);
        let acq_caps = u32::from(ADMIN_QUEUE_DEPTH)
            | ((core::mem::size_of::<EnaAdminAcqEntry>() as u32) << 16);
        ena.write_reg(REG_AQ_CAPS, aq_caps);
        ena.write_reg(REG_ACQ_CAPS, acq_caps);

        ena.write_reg(REG_AENQ_BASE_LO, aenq_phys.as_u64() as u32);
        ena.write_reg(REG_AENQ_BASE_HI, (aenq_phys.as_u64() >> 32) as u32);
        let aenq_caps = u32::from(AENQ_DEPTH) | (64u32 << 16);
        ena.write_reg(REG_AENQ_CAPS, aenq_caps);

        // 4. Query device attributes (MAC address, MTU, supported features).
        let attr_resp = ena.get_feature(FEAT_DEVICE_ATTRIBUTES, 0)?;
        ena.attrs = decode_device_attributes(&attr_resp.data);

        // Query hardware TX/RX checksum offload capabilities when supported.
        if (ena.attrs.supported_features & (1 << FEAT_OFFLOAD_DESC)) != 0
            && let Ok(off_resp) = ena.get_feature(FEAT_OFFLOAD_DESC, 0)
        {
            ena.offloads = EnaOffloadCaps::decode(&off_resp.data);
        }

        // Enable AENQ LinkChange, FatalError, Warning, Notification, and KeepAlive groups.
        if (ena.attrs.supported_features & (1 << FEAT_AENQ_CONFIG)) != 0 {
            let _ = ena.configure_aenq_groups();
        }

        // Set standard 1500-byte MTU by default (call `enable_jumbo_mtu` for 9001B).
        if (ena.attrs.supported_features & (1 << FEAT_MTU)) != 0 {
            let mtu = ena.attrs.max_mtu.min(1500);
            if ena.set_mtu(mtu).is_ok() {
                ena.configured_mtu = mtu;
            }
        }

        // 5. Negotiate LLQ if BAR 2 is present and device advertises LLQ feature.
        let use_llq = if let Some(mem_virt) = mem_bar_virt {
            if (ena.attrs.supported_features & (1 << FEAT_LLQ)) != 0 {
                ena.try_configure_llq().then_some(mem_virt)
            } else {
                None
            }
        } else {
            None
        };

        // 5b. Discover hardware queue limit (`FEAT_MAX_QUEUES_NUM`) and clamp `active_queues`.
        let hw_max_queues = if (ena.attrs.supported_features & (1 << FEAT_MAX_QUEUES_NUM)) != 0
            && let Ok(q_resp) = ena.get_feature(FEAT_MAX_QUEUES_NUM, 0)
        {
            let max_sq = q_resp.data[0];
            let max_cq = q_resp.data[2];
            ((max_sq.min(max_cq)) / 2).clamp(1, 64) as u16
        } else {
            1
        };
        let active_queues = desired_queues.max(1).min(hw_max_queues);

        // 5c. Optionally configure PCIe MSI-X for all active RX CQs.
        // On AWS Nitro ENA, entry 0 is reserved for management/AENQ when >= 2 vectors exist.
        let mut rx_msix_entries: Vec<Option<u32>> = vec![None; usize::from(active_queues)];
        if !rx_msix_routes.is_empty()
            && let Some(cap) = find_msix_cap(access, dev.addr)
        {
            let base_entry = if cap.table_size >= 2 { 1u16 } else { 0u16 };
            let max_entries = usize::from(cap.table_size.saturating_sub(base_entry));
            let count = rx_msix_routes
                .len()
                .min(usize::from(active_queues))
                .min(max_entries);
            if count > 0 {
                let mut pairs: Vec<(u16, MsixRoute)> = Vec::with_capacity(count);
                for (i, &route) in rx_msix_routes.iter().take(count).enumerate() {
                    pairs.push((base_entry + i as u16, route));
                }
                // SAFETY: Caller guarantees mapped MSI-X BAR and installed IDT stubs.
                if unsafe { configure_msix(access, dev, direct_map, &pairs) }.is_ok() {
                    for (i, slot) in rx_msix_entries.iter_mut().take(count).enumerate() {
                        *slot = Some(u32::from(base_entry + i as u16));
                    }
                    ena.msix_enabled = true;
                }
            }
        }

        // 6. Create Queue 0 TX CQ + TX SQ and RX CQ + RX SQ.
        let (tx_cq_idx, _) = ena.create_io_cq(tx_cq_phys, 2, IO_QUEUE_DEPTH, None)?;
        let (tx_policy, tx_sq_ba) = if use_llq.is_some() {
            (PLACEMENT_DEV_LLQ, PhysAddr::new(0))
        } else {
            (PLACEMENT_HOST, tx_sq_phys)
        };
        let (_tx0_sq_idx, tx_db_off, tx_llq_off) =
            ena.create_io_sq(SQ_DIR_TX, tx_policy, tx_cq_idx, IO_QUEUE_DEPTH, tx_sq_ba)?;
        ena.tx.tx_sq_db = ena.reg_bar_virt + tx_db_off as usize;
        ena.tx.tx_placement = match use_llq {
            Some(mem_virt) => EnaTxPlacement::LowLatencyQueue {
                llq_ring_virt: mem_virt + tx_llq_off as usize,
            },
            None => EnaTxPlacement::HostMemory,
        };

        let q0_msix = rx_msix_entries[0];
        let (rx0_cq_idx, rx0_intr_unmask_off) =
            ena.create_io_cq(rx_cq_phys, 4, IO_QUEUE_DEPTH, q0_msix)?;
        if q0_msix.is_some() && rx0_intr_unmask_off != 0 {
            ena.rx.rx_intr_unmask_reg = ena.reg_bar_virt + rx0_intr_unmask_off as usize;
        } else {
            ena.msix_enabled = false;
        }
        let (rx0_sq_idx, rx0_db_off, _) = ena.create_io_sq(
            SQ_DIR_RX,
            PLACEMENT_HOST,
            rx0_cq_idx,
            IO_QUEUE_DEPTH,
            rx_sq_phys,
        )?;
        ena.rx.rx_sq_db = ena.reg_bar_virt + rx0_db_off as usize;

        for slot in 0..IO_QUEUE_DEPTH {
            ena.rx.post_rx_slot(slot);
        }
        ena.rx.ring_rx_doorbell();

        // 7. Create secondary per-core queue pairs `1..active_queues` and configure hardware RSS.
        let mut rx_sq_ids = Vec::with_capacity(usize::from(active_queues));
        rx_sq_ids.push(rx0_sq_idx);
        let mut extra_queues = Vec::with_capacity(usize::from(active_queues.saturating_sub(1)));

        for q_idx in 1..active_queues {
            let Ok(qp) = ena.alloc_secondary_queue_pair(
                q_idx,
                use_llq,
                rx_msix_entries[usize::from(q_idx)],
                pages,
                &mut rx_sq_ids,
            ) else {
                break;
            };
            extra_queues.push(qp);
        }

        if rx_sq_ids.len() > 1 {
            // Follow Linux `ena_rss_configure` sequence: indirection table,
            // then hash function, then hash input tuple selection.
            if (ena.attrs.supported_features & (1 << FEAT_RSS_IND_TABLE)) != 0 {
                ena.rss_configured = ena.try_configure_rss_ind_table(&rx_sq_ids, pages).is_ok();
            }
            if (ena.attrs.supported_features & (1 << FEAT_RSS_HASH_FUNCTION)) != 0 {
                let _ = ena.try_configure_rss_hash_function(pages);
            }
            if (ena.attrs.supported_features & (1 << FEAT_RSS_HASH_INPUT)) != 0 {
                let _ = ena.try_configure_rss_hash_input(pages);
            }
        }

        Ok((ena, extra_queues))
    }

    fn alloc_secondary_queue_pair<P: PageProvider>(
        &mut self,
        queue_index: u16,
        use_llq: Option<usize>,
        rx_msix_entry: Option<u32>,
        pages: &mut P,
        rx_sq_ids: &mut Vec<u16>,
    ) -> Result<EnaQueuePair, EnaError> {
        let (tx_sq_raw, tx_sq_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
        let (tx_cq_raw, tx_cq_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
        let (rx_sq_raw, rx_sq_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
        let (rx_cq_raw, rx_cq_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
        let pool_pages =
            (usize::from(IO_QUEUE_DEPTH) * SLOT_STRIDE).div_ceil(PAGE_SIZE_4K as usize);
        let (tx_pool_virt, tx_pool_phys) =
            pages.alloc_pages(pool_pages).ok_or(EnaError::OutOfMemory)?;
        let (rx_pool_virt, rx_pool_phys) =
            pages.alloc_pages(pool_pages).ok_or(EnaError::OutOfMemory)?;

        // SAFETY: Freshly allocated exclusive DMA pages.
        unsafe {
            for p in [tx_sq_raw, tx_cq_raw, rx_sq_raw, rx_cq_raw] {
                ptr::write_bytes(p.as_ptr(), 0, PAGE_SIZE_4K as usize);
            }
            ptr::write_bytes(
                tx_pool_virt.as_ptr(),
                0,
                pool_pages * (PAGE_SIZE_4K as usize),
            );
            ptr::write_bytes(
                rx_pool_virt.as_ptr(),
                0,
                pool_pages * (PAGE_SIZE_4K as usize),
            );
        }

        let (tx_cq_idx, _) = self.create_io_cq(tx_cq_phys, 2, IO_QUEUE_DEPTH, None)?;
        let (tx_policy, tx_sq_ba) = if use_llq.is_some() {
            (PLACEMENT_DEV_LLQ, PhysAddr::new(0))
        } else {
            (PLACEMENT_HOST, tx_sq_phys)
        };
        let (_tx_sq_idx, tx_db_off, tx_llq_off) =
            self.create_io_sq(SQ_DIR_TX, tx_policy, tx_cq_idx, IO_QUEUE_DEPTH, tx_sq_ba)?;
        let tx_placement = match use_llq {
            Some(mem_virt) => EnaTxPlacement::LowLatencyQueue {
                llq_ring_virt: mem_virt + tx_llq_off as usize,
            },
            None => EnaTxPlacement::HostMemory,
        };

        let (rx_cq_idx, rx_intr_unmask_off) =
            self.create_io_cq(rx_cq_phys, 4, IO_QUEUE_DEPTH, rx_msix_entry)?;
        let (rx_sq_idx, rx_db_off, _) = self.create_io_sq(
            SQ_DIR_RX,
            PLACEMENT_HOST,
            rx_cq_idx,
            IO_QUEUE_DEPTH,
            rx_sq_phys,
        )?;

        let mut tx_free_slots = Vec::with_capacity(usize::from(IO_QUEUE_DEPTH));
        for slot in (0..IO_QUEUE_DEPTH).rev() {
            tx_free_slots.push(slot);
        }

        let msix_enabled = rx_msix_entry.is_some() && rx_intr_unmask_off != 0;
        let mut rx = EnaRx {
            rx_sq_virt: rx_sq_raw.cast::<EnaEthIoRxDesc>(),
            rx_cq_virt: rx_cq_raw.cast::<EnaEthIoRxCdescBase>(),
            rx_sq_db: self.reg_bar_virt + rx_db_off as usize,
            rx_intr_unmask_reg: if msix_enabled {
                self.reg_bar_virt + rx_intr_unmask_off as usize
            } else {
                0
            },
            rx_sq_tail: 0,
            rx_sq_phase: true,
            rx_cq_head: 0,
            rx_cq_phase: true,
            rx_pool_virt,
            rx_pool_phys,
            reassembly_buf: Box::new([0u8; ENA_MAX_FRAME_LEN]),
            defer_doorbell: false,
            doorbell_dirty: false,
            doorbell_rings: 0,
            rx_packets: 0,
        };
        for slot in 0..IO_QUEUE_DEPTH {
            rx.post_rx_slot(slot);
        }
        rx.ring_rx_doorbell();

        rx_sq_ids.push(rx_sq_idx);
        Ok(EnaQueuePair {
            mac: self.attrs.mac_addr,
            queue_index,
            msix_enabled,
            tx: EnaTx {
                tx_placement,
                tx_sq_virt: tx_sq_raw.cast::<EnaEthIoTxDesc>(),
                tx_cq_virt: tx_cq_raw.cast::<EnaEthIoTxCdesc>(),
                tx_sq_db: self.reg_bar_virt + tx_db_off as usize,
                tx_sq_tail: 0,
                tx_sq_phase: true,
                tx_cq_head: 0,
                tx_cq_phase: true,
                tx_pool_virt,
                tx_pool_phys,
                tx_free_slots,
                drop_scratch: Box::new([0u8; ENA_MAX_FRAME_LEN]),
                tx_drops: 0,
                defer_doorbell: false,
                doorbell_dirty: false,
                doorbell_rings: 0,
                tx_packets: 0,
            },
            rx,
        })
    }

    /// Populates `struct ena_admin_ctrl_buff_info` inside `cmd.data[0..3]`
    /// (`u32 length` at `data[0]`, `struct ena_common_mem_addr address` at
    /// `data[1..3]`) and sets `AQ_FLAGS_CTRL_DATA_INDIRECT`.
    #[inline]
    fn set_ctrl_buffer(cmd: &mut EnaAdminAqEntry, phys: PhysAddr, len: u32) {
        cmd.common.flags |= AQ_FLAGS_CTRL_DATA_INDIRECT;
        let ba = EnaCommonMemAddr::from_phys(phys);
        cmd.data[0] = len;
        cmd.data[1] = ba.mem_addr_low;
        cmd.data[2] = u32::from(ba.mem_addr_high);
    }

    /// Encodes the `SET_FEATURE(ENA_ADMIN_RSS_HASH_FUNCTION)` Admin Queue
    /// command pointing at a 48-byte `ena_admin_feature_rss_flow_hash_control`
    /// DMA buffer (used for Toeplitz keys) or zero control buffer (for CRC32).
    pub(crate) fn build_rss_hash_func_set_cmd(
        selected_func_mask: u32,
        ctrl_phys: Option<PhysAddr>,
        ctrl_len: u32,
    ) -> EnaAdminAqEntry {
        let mut cmd = EnaAdminAqEntry::default();
        cmd.common.opcode = AQ_OP_SET_FEATURE;
        if let Some(phys) = ctrl_phys {
            Self::set_ctrl_buffer(&mut cmd, phys, ctrl_len);
        }
        cmd.data[3] = u32::from(FEAT_RSS_HASH_FUNCTION) << 8;
        // `ena_admin_feature_rss_flow_hash_function`:
        // data[4] = supported_func (0 on set), data[5] = selected_func, data[6] = init_val.
        cmd.data[4] = 0;
        cmd.data[5] = selected_func_mask;
        cmd.data[6] = 0;
        cmd
    }

    /// Encodes the `SET_FEATURE(ENA_ADMIN_RSS_INDIRECTION_TABLE_CONFIG)` Admin
    /// Queue command matching `ena_com_indirect_table_set` (`CTRL_DATA_INDIRECT`
    /// set, `size` in `data[5]`, `inline_index = 0xFFFF_FFFF` in `data[6]`).
    pub(crate) fn build_rss_ind_table_set_cmd(
        tbl_phys: PhysAddr,
        table_bytes: u32,
        log2_size: u8,
    ) -> EnaAdminAqEntry {
        let mut cmd = EnaAdminAqEntry::default();
        cmd.common.opcode = AQ_OP_SET_FEATURE;
        Self::set_ctrl_buffer(&mut cmd, tbl_phys, table_bytes);
        cmd.data[3] = u32::from(FEAT_RSS_IND_TABLE) << 8;
        // `ena_admin_feature_rss_ind_table`:
        // data[4] = min_size(lo) | max_size(hi) (ignored on set),
        // data[5] = size(lo) | reserved(hi),
        // data[6] = inline_index (0xFFFF_FFFF = full control_buffer load).
        cmd.data[4] = 0;
        cmd.data[5] = u32::from(log2_size);
        cmd.data[6] = 0xFFFF_FFFF;
        cmd
    }

    fn try_configure_rss_hash_function<P: PageProvider>(
        &mut self,
        pages: &mut P,
    ) -> Result<(), EnaError> {
        let resp = self.get_feature(FEAT_RSS_HASH_FUNCTION, 0)?;
        let supported = resp.data[0];
        if (supported & RSS_HASH_FUNC_TOEPLITZ) != 0 {
            // `ena_admin_feature_rss_flow_hash_control`:
            // word 0 = key_parts (10), word 1 = reserved (0), words 2..12 = 40B Toeplitz key.
            let (buf_virt, buf_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
            // SAFETY: Freshly allocated 4 KiB DMA page holds 48-byte Toeplitz key struct.
            unsafe {
                ptr::write_bytes(buf_virt.as_ptr(), 0, PAGE_SIZE_4K as usize);
                let words = buf_virt.as_ptr().cast::<u32>();
                ptr::write_volatile(words, RSS_DEFAULT_TOEPLITZ_KEY.len() as u32);
                ptr::write_volatile(words.add(1), 0u32);
                for (i, &w) in RSS_DEFAULT_TOEPLITZ_KEY.iter().enumerate() {
                    ptr::write_volatile(words.add(2 + i), w);
                }
            }
            fence(Ordering::Release);
            let cmd = Self::build_rss_hash_func_set_cmd(RSS_HASH_FUNC_TOEPLITZ, Some(buf_phys), 48);
            self.exec_admin_cmd(cmd)?;
            return Ok(());
        }
        if (supported & RSS_HASH_FUNC_CRC32) != 0 {
            let cmd = Self::build_rss_hash_func_set_cmd(RSS_HASH_FUNC_CRC32, None, 0);
            self.exec_admin_cmd(cmd)?;
            return Ok(());
        }
        Ok(())
    }

    fn try_configure_rss_hash_input<P: PageProvider>(
        &mut self,
        pages: &mut P,
    ) -> Result<(), EnaError> {
        // `struct ena_admin_feature_rss_hash_control`:
        // 4 arrays of 16 `ena_admin_proto_input` (4 bytes each) = 256 bytes.
        const CTRL_BYTES: u32 = 256;
        let (buf_virt, buf_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
        // SAFETY: Freshly allocated 4 KiB DMA page.
        unsafe {
            ptr::write_bytes(buf_virt.as_ptr(), 0, PAGE_SIZE_4K as usize);
        }
        fence(Ordering::Release);

        let mut get_cmd = EnaAdminAqEntry::default();
        get_cmd.common.opcode = AQ_OP_GET_FEATURE;
        Self::set_ctrl_buffer(&mut get_cmd, buf_phys, CTRL_BYTES);
        get_cmd.data[3] = u32::from(FEAT_RSS_HASH_INPUT) << 8;
        let get_resp = self.exec_admin_cmd(get_cmd)?;
        fence(Ordering::Acquire);
        let supported_sort = (get_resp.data[0] & 0xFFFF) as u16;

        // Configure 4-tuple hashing for TCP4 (0), UDP4 (1), TCP6 (2), UDP6 (3)
        // and 2-tuple L3 hashing for IP4 (4) and IP6 (5), masked by hardware support.
        const DESIRED: [(usize, u16); 6] = [
            (0, RSS_HASH_L3_L4_4TUPLE),
            (1, RSS_HASH_L3_L4_4TUPLE),
            (2, RSS_HASH_L3_L4_4TUPLE),
            (3, RSS_HASH_L3_L4_4TUPLE),
            (4, RSS_HASH_L3_2TUPLE),
            (5, RSS_HASH_L3_2TUPLE),
        ];
        // SAFETY: `buf_virt` holds 64 `u32` words (`supported_fields[0..16]`,
        // `selected_fields[16..32]`).
        unsafe {
            let words = buf_virt.as_ptr().cast::<u32>();
            for &(proto, want) in &DESIRED {
                let sup = (ptr::read_volatile(words.add(proto)) & 0xFFFF) as u16;
                let chosen = want & sup;
                if chosen != 0 {
                    ptr::write_volatile(words.add(16 + proto), u32::from(chosen));
                }
            }
        }
        fence(Ordering::Release);

        let mut set_cmd = EnaAdminAqEntry::default();
        set_cmd.common.opcode = AQ_OP_SET_FEATURE;
        Self::set_ctrl_buffer(&mut set_cmd, buf_phys, CTRL_BYTES);
        set_cmd.data[3] = u32::from(FEAT_RSS_HASH_INPUT) << 8;
        // Enable symmetric L3 + L4 input sorting (`0x3`) when supported by hardware.
        set_cmd.data[4] = u32::from(supported_sort & 0x3) << 16;
        self.exec_admin_cmd(set_cmd)?;
        Ok(())
    }

    fn try_configure_rss_ind_table<P: PageProvider>(
        &mut self,
        rx_sq_ids: &[u16],
        pages: &mut P,
    ) -> Result<(), EnaError> {
        let info = self.get_feature(FEAT_RSS_IND_TABLE, 0)?;
        // `ena_admin_feature_rss_ind_table`: word 0 = `min_size: u16` (lo) | `max_size: u16` (hi).
        let min_log2 = (info.data[0] & 0xFFFF).clamp(1, 10) as u8;
        let max_log2 = ((info.data[0] >> 16) & 0xFFFF).clamp(u32::from(min_log2), 10) as u8;
        let entries = 1usize << max_log2; // <= 1024 entries = <= 4096 bytes
        let (tbl_virt, tbl_phys) = pages.alloc_pages(1).ok_or(EnaError::OutOfMemory)?;
        // SAFETY: Freshly allocated 4 KiB DMA page holds `entries <= 1024` 4-byte entries.
        unsafe {
            ptr::write_bytes(tbl_virt.as_ptr(), 0, PAGE_SIZE_4K as usize);
            let slots = tbl_virt.as_ptr().cast::<u32>();
            for i in 0..entries {
                // Per `ena_com_ind_tbl_convert_to_device`: `cq_idx` holds the RX SQ hardware index.
                let sq_id = rx_sq_ids[i % rx_sq_ids.len()];
                ptr::write_volatile(slots.add(i), u32::from(sq_id));
            }
        }
        fence(Ordering::Release);

        let cmd = Self::build_rss_ind_table_set_cmd(tbl_phys, (entries * 4) as u32, max_log2);
        self.exec_admin_cmd(cmd)?;
        Ok(())
    }

    #[inline]
    fn write_reg(&self, offset: u16, val: u32) {
        // SAFETY: BAR 0 MMIO region validated by caller.
        unsafe {
            ptr::write_volatile(
                ptr::with_exposed_provenance_mut::<u32>(self.reg_bar_virt + usize::from(offset)),
                val,
            );
        }
    }

    fn write_mmio_resp_addr(&self) {
        self.write_reg(REG_MMIO_RESP_LO, self.mmio_resp_phys.as_u64() as u32);
        self.write_reg(
            REG_MMIO_RESP_HI,
            (self.mmio_resp_phys.as_u64() >> 32) as u32,
        );
    }

    fn read_reg(&mut self, offset: u16) -> Result<u32, EnaError> {
        if !self.readless_mmio {
            // SAFETY: BAR 0 MMIO region validated by caller.
            return Ok(unsafe {
                ptr::read_volatile(ptr::with_exposed_provenance::<u32>(
                    self.reg_bar_virt + usize::from(offset),
                ))
            });
        }

        self.mmio_seq = self.mmio_seq.wrapping_add(1);
        let sentinel = self.mmio_seq.wrapping_add(0xDEAD);
        // SAFETY: `mmio_resp_virt` is our exclusively owned DMA response buffer.
        unsafe {
            ptr::write_volatile(
                ptr::addr_of_mut!((*self.mmio_resp_virt.as_ptr()).req_id),
                sentinel,
            );
        }
        fence(Ordering::Release);

        let cmd = (u32::from(offset) << 16) | u32::from(self.mmio_seq);
        self.write_reg(REG_MMIO_REG_READ, cmd);

        for _ in 0..MAX_POLL_ITERS {
            // SAFETY: Volatile read of DMA completion field.
            let got = unsafe {
                ptr::read_volatile(ptr::addr_of!((*self.mmio_resp_virt.as_ptr()).req_id))
            };
            if got == self.mmio_seq {
                fence(Ordering::Acquire);
                // SAFETY: Device completed DMA write of `EnaMmioReadResp`.
                let resp = unsafe { ptr::read_volatile(self.mmio_resp_virt.as_ptr()) };
                if resp.reg_off != offset {
                    return Err(EnaError::Timeout);
                }
                return Ok(resp.reg_val);
            }
            core::hint::spin_loop();
        }
        Err(EnaError::Timeout)
    }

    fn reset_device(&mut self) -> Result<(), EnaError> {
        self.write_reg(REG_DEV_CTL, DEV_CTL_DEV_RESET);
        // Re-program MMIO response DMA address because hardware reset clears it.
        self.write_mmio_resp_addr();

        // Wait until RESET_IN_PROGRESS asserts.
        let mut entered_reset = false;
        for _ in 0..MAX_POLL_ITERS {
            let sts = self.read_reg(REG_DEV_STS)?;
            if (sts & DEV_STS_RESET_IN_PROGRESS) != 0 {
                entered_reset = true;
                break;
            }
            core::hint::spin_loop();
        }
        if !entered_reset {
            return Err(EnaError::Timeout);
        }

        // Release reset and re-program MMIO response DMA address in case firmware cleared it.
        self.write_reg(REG_DEV_CTL, 0);
        self.write_mmio_resp_addr();
        for _ in 0..MAX_POLL_ITERS {
            let sts = self.read_reg(REG_DEV_STS)?;
            if (sts & DEV_STS_RESET_IN_PROGRESS) == 0 && (sts & DEV_STS_READY) != 0 {
                return Ok(());
            }
            core::hint::spin_loop();
        }
        Err(EnaError::Timeout)
    }

    fn exec_admin_cmd(&mut self, mut cmd: EnaAdminAqEntry) -> Result<EnaAdminAcqEntry, EnaError> {
        let mask = ADMIN_QUEUE_DEPTH - 1;
        let cmd_id = self.next_cmd_id & mask;
        self.next_cmd_id = self.next_cmd_id.wrapping_add(1);

        cmd.common.command_id = cmd_id & 0x0FFF;
        cmd.common.flags = (cmd.common.flags & !1) | u8::from(self.aq_phase);

        let slot = usize::from(self.aq_tail & mask);
        // SAFETY: `slot < ADMIN_QUEUE_DEPTH` fits inside our 4 KiB AQ page.
        unsafe {
            ptr::write_volatile(self.aq_virt.as_ptr().add(slot), cmd);
        }
        fence(Ordering::Release);

        self.aq_tail = self.aq_tail.wrapping_add(1);
        if (self.aq_tail & mask) == 0 {
            self.aq_phase = !self.aq_phase;
        }
        self.write_reg(REG_AQ_DB, u32::from(self.aq_tail));

        let cqe_slot = usize::from(self.acq_head & mask);
        for _ in 0..MAX_POLL_ITERS {
            // SAFETY: `cqe_slot < ADMIN_QUEUE_DEPTH` fits inside our 4 KiB ACQ page.
            let cqe_ptr = unsafe { self.acq_virt.as_ptr().add(cqe_slot) };
            // SAFETY: Volatile read of ACQ completion phase flag.
            let flags = unsafe { ptr::read_volatile(ptr::addr_of!((*cqe_ptr).common.flags)) };
            if (flags & 1) == u8::from(self.acq_phase) {
                fence(Ordering::Acquire);
                // SAFETY: Device completed writing the 64-byte ACQ entry.
                let cqe = unsafe { ptr::read_volatile(cqe_ptr) };

                self.acq_head = self.acq_head.wrapping_add(1);
                if (self.acq_head & mask) == 0 {
                    self.acq_phase = !self.acq_phase;
                }

                if cqe.common.status != 0 {
                    return Err(EnaError::AdminCommandFailed(cqe.common.status));
                }
                debug_assert_eq!(cqe.common.command & 0x0FFF, cmd_id);
                return Ok(cqe);
            }
            core::hint::spin_loop();
        }
        Err(EnaError::Timeout)
    }

    fn get_feature(
        &mut self,
        feature_id: u8,
        feature_version: u8,
    ) -> Result<EnaAdminAcqEntry, EnaError> {
        let mut cmd = EnaAdminAqEntry::default();
        cmd.common.opcode = AQ_OP_GET_FEATURE;
        // `control_buffer` occupies data[0..3] (zeros); `feat_common` is at data[3].
        cmd.data[3] = (u32::from(feature_id) << 8) | (u32::from(feature_version) << 16);
        self.exec_admin_cmd(cmd)
    }

    fn set_mtu(&mut self, mtu: u32) -> Result<(), EnaError> {
        let mut cmd = EnaAdminAqEntry::default();
        cmd.common.opcode = AQ_OP_SET_FEATURE;
        cmd.data[3] = u32::from(FEAT_MTU) << 8;
        cmd.data[4] = mtu;
        self.exec_admin_cmd(cmd)?;
        self.configured_mtu = mtu;
        Ok(())
    }

    fn configure_aenq_groups(&mut self) -> Result<(), EnaError> {
        let desired = (1u32 << ENA_AENQ_LINK_CHANGE)
            | (1u32 << ENA_AENQ_FATAL_ERROR)
            | (1u32 << ENA_AENQ_WARNING)
            | (1u32 << ENA_AENQ_NOTIFICATION)
            | (1u32 << ENA_AENQ_KEEP_ALIVE)
            | (1u32 << ENA_AENQ_REFRESH_CAPABILITIES)
            | (1u32 << ENA_AENQ_CONF_NOTIFICATIONS);
        let supported = self
            .get_feature(FEAT_AENQ_CONFIG, 0)
            .map(|r| r.data[0])
            .unwrap_or(desired);
        let enable = desired & supported;
        let mut cmd = EnaAdminAqEntry::default();
        cmd.common.opcode = AQ_OP_SET_FEATURE;
        cmd.data[3] = u32::from(FEAT_AENQ_CONFIG) << 8;
        cmd.data[4] = enable;
        self.exec_admin_cmd(cmd)?;
        Ok(())
    }

    /// Returns hardware TX/RX checksum offload capabilities discovered from `FEAT_OFFLOAD_DESC`.
    #[inline]
    #[must_use]
    pub const fn offload_caps(&self) -> EnaOffloadCaps {
        self.offloads
    }

    /// Returns the currently configured L3 MTU in bytes.
    #[inline]
    #[must_use]
    pub const fn configured_mtu(&self) -> u32 {
        self.configured_mtu
    }

    /// Configures a custom L3 MTU clamped to `[68, self.attrs.max_mtu]`.
    pub fn configure_mtu(&mut self, mtu: u32) -> Result<u32, EnaError> {
        let clamped = mtu.clamp(68, self.attrs.max_mtu.max(1500));
        self.set_mtu(clamped)?;
        Ok(clamped)
    }

    /// Negotiates AWS VPC 9001-byte jumbo frames (clamped to hardware `max_mtu`).
    pub fn enable_jumbo_mtu(&mut self) -> Result<u32, EnaError> {
        self.configure_mtu(ENA_JUMBO_MTU)
    }

    /// Returns `true` if the last AENQ link notification indicated carrier up.
    #[inline]
    #[must_use]
    pub const fn link_up(&self) -> bool {
        self.link_up
    }

    /// Returns `true` if the ENA controller reported a fatal error requiring [`Self::reset_controller`].
    #[inline]
    #[must_use]
    pub const fn needs_reset(&self) -> bool {
        self.needs_reset
    }

    /// Total firmware keepalive heartbeats observed on the AENQ ring.
    #[inline]
    #[must_use]
    pub const fn aenq_keepalive_count(&self) -> u64 {
        self.aenq_keepalive_count
    }

    /// Drains all pending asynchronous notifications from the ENA AENQ ring,
    /// updating `link_up`, `aenq_keepalive_count`, and `needs_reset`, and rings
    /// `REG_AENQ_HEAD_DB` so Nitro firmware can reuse descriptors.
    pub fn poll_aenq(&mut self) -> Vec<EnaAenqEvent> {
        let mask = AENQ_DEPTH - 1;
        let mut events = Vec::new();
        let mut processed = 0u16;
        while processed < AENQ_DEPTH {
            let slot = usize::from(self.aenq_head & mask);
            // SAFETY: `slot < AENQ_DEPTH` within the exclusively owned 4 KiB AENQ page.
            let entry_ptr = unsafe { self.aenq_virt.as_ptr().add(slot) };
            // SAFETY: Volatile read of descriptor phase flag.
            let flags = unsafe { ptr::read_volatile(ptr::addr_of!((*entry_ptr).flags)) };
            if (flags & 1) != u8::from(self.aenq_phase) {
                break;
            }
            fence(Ordering::Acquire);
            // SAFETY: Firmware completed writing the 64-byte AENQ entry.
            let entry = unsafe { ptr::read_volatile(entry_ptr) };
            let ev = decode_aenq_entry(&entry);
            match ev {
                EnaAenqEvent::LinkChange { link_up } => self.link_up = link_up,
                EnaAenqEvent::KeepAlive { .. } => {
                    self.aenq_keepalive_count = self.aenq_keepalive_count.saturating_add(1);
                }
                EnaAenqEvent::FatalError { .. } => self.needs_reset = true,
                EnaAenqEvent::Other { .. } => {}
            }
            events.push(ev);
            self.aenq_head = self.aenq_head.wrapping_add(1);
            if (self.aenq_head & mask) == 0 {
                self.aenq_phase = !self.aenq_phase;
            }
            processed += 1;
        }
        if processed > 0 {
            self.write_reg(REG_AENQ_HEAD_DB, u32::from(self.aenq_head));
        }
        events
    }

    /// Triggers a hardware controller reset (typically after [`Self::needs_reset`]
    /// becomes `true` from an AENQ fatal error or missed keepalive watchdog).
    pub fn reset_controller(&mut self) -> Result<(), EnaError> {
        self.reset_device()?;
        self.needs_reset = false;
        Ok(())
    }

    fn try_configure_llq(&mut self) -> bool {
        let Ok(resp) = self.get_feature(FEAT_LLQ, 0) else {
            return false;
        };
        let max_llq_num = resp.data[0];
        let hdr_loc_sup = (resp.data[2] & 0xFFFF) as u16;
        let entry_sz_sup = (resp.data[3] & 0xFFFF) as u16;
        let descs_before_sup = (resp.data[4] & 0xFFFF) as u16;
        let stride_sup = (resp.data[5] & 0xFFFF) as u16;
        if max_llq_num == 0
            || (hdr_loc_sup & LLQ_INLINE_HEADER) == 0
            || (entry_sz_sup & LLQ_ENTRY_SIZE_128B) == 0
            || (descs_before_sup & LLQ_DESCS_BEFORE_HDR_2) == 0
            || (stride_sup & LLQ_MULTIPLE_DESCS_PER_ENTRY) == 0
        {
            return false;
        }
        let mut set_cmd = EnaAdminAqEntry::default();
        set_cmd.common.opcode = AQ_OP_SET_FEATURE;
        set_cmd.data[3] = u32::from(FEAT_LLQ) << 8;
        // `ena_admin_feature_llq_desc` starts at `data[4]`:
        // +0: max_llq_num, +1: max_llq_depth,
        // +2: hdr_loc_sup(lo) | hdr_loc_en(hi),
        // +3: entry_sz_sup(lo) | entry_sz_en(hi),
        // +4: descs_before_sup(lo) | descs_before_en(hi),
        // +5: stride_sup(lo) | stride_en(hi).
        set_cmd.data[6] = u32::from(LLQ_INLINE_HEADER) << 16;
        set_cmd.data[7] = u32::from(LLQ_ENTRY_SIZE_128B) << 16;
        set_cmd.data[8] = u32::from(LLQ_DESCS_BEFORE_HDR_2) << 16;
        set_cmd.data[9] = u32::from(LLQ_MULTIPLE_DESCS_PER_ENTRY) << 16;
        self.exec_admin_cmd(set_cmd).is_ok()
    }

    fn create_io_cq(
        &mut self,
        cq_phys: PhysAddr,
        entry_size_words: u8,
        depth: u16,
        msix_vector: Option<u32>,
    ) -> Result<(u16, u32), EnaError> {
        let mut cmd = EnaAdminAqEntry::default();
        cmd.common.opcode = AQ_OP_CREATE_CQ;
        let cq_caps_1 = if msix_vector.is_some() {
            CQ_CAPS1_INTERRUPT_MODE_ENABLED
        } else {
            0
        };
        // word 1 (`data[0]`): cq_caps_1, cq_caps_2 (entry_size_words), cq_depth.
        cmd.data[0] = u32::from(cq_caps_1)
            | (u32::from(entry_size_words & 0x1F) << 8)
            | (u32::from(depth) << 16);
        // word 2 (`data[1]`): msix_vector (0xFFFF_FFFF = polling).
        cmd.data[1] = msix_vector.unwrap_or(0xFFFF_FFFF);
        // words 3..4 (`data[2..4]`): `cq_ba: EnaCommonMemAddr`.
        let ba = EnaCommonMemAddr::from_phys(cq_phys);
        cmd.data[2] = ba.mem_addr_low;
        cmd.data[3] = u32::from(ba.mem_addr_high);
        let resp = self.exec_admin_cmd(cmd)?;
        let cq_idx = (resp.data[0] & 0xFFFF) as u16;
        let intr_unmask_off = resp.data[3];
        Ok((cq_idx, intr_unmask_off))
    }

    fn create_io_sq(
        &mut self,
        direction: u8,
        placement_policy: u8,
        cq_idx: u16,
        depth: u16,
        sq_phys: PhysAddr,
    ) -> Result<(u16, u32, u32), EnaError> {
        let mut cmd = EnaAdminAqEntry::default();
        cmd.common.opcode = AQ_OP_CREATE_SQ;
        let sq_identity = (direction & 0x7) << 5;
        let sq_caps_2 = (placement_policy & 0xF) | ((COMPLETION_POLICY_DESC & 0x7) << 4);
        let sq_caps_3 = 1u8; // physically contiguous
        cmd.data[0] =
            u32::from(sq_identity) | (u32::from(sq_caps_2) << 16) | (u32::from(sq_caps_3) << 24);
        cmd.data[1] = u32::from(cq_idx) | (u32::from(depth) << 16);
        if placement_policy == PLACEMENT_HOST {
            let ba = EnaCommonMemAddr::from_phys(sq_phys);
            cmd.data[2] = ba.mem_addr_low;
            cmd.data[3] = u32::from(ba.mem_addr_high);
        }
        let resp = self.exec_admin_cmd(cmd)?;
        let sq_idx = (resp.data[0] & 0xFFFF) as u16;
        let doorbell_offset = resp.data[1];
        let llq_desc_offset = resp.data[2];
        Ok((sq_idx, doorbell_offset, llq_desc_offset))
    }

    /// Returns the NIC's 6-byte Ethernet MAC address assigned by Nitro.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        self.attrs.mac_addr
    }

    /// Returns the full [`EnaDeviceAttributes`] reported by ENA firmware.
    #[inline]
    pub const fn attributes(&self) -> EnaDeviceAttributes {
        self.attrs
    }

    /// Returns the negotiated TX queue placement mode (Host vs LLQ).
    #[inline]
    pub const fn tx_placement(&self) -> EnaTxPlacement {
        self.tx.tx_placement
    }

    /// Returns `true` if PCIe MSI-X interrupts are active for the RX CQ.
    #[inline]
    pub const fn msix_enabled(&self) -> bool {
        self.msix_enabled
    }

    /// Returns `true` if multi-queue hardware RSS indirection was accepted by ENA firmware.
    #[inline]
    pub const fn rss_configured(&self) -> bool {
        self.rss_configured
    }

    /// Returns `true` if the RX completion queue has an unconsumed packet.
    #[inline]
    pub fn has_rx_pending(&self) -> bool {
        self.rx.has_pending()
    }

    /// Unmasks RX CQ MSI-X interrupts right before checking [`Self::has_rx_pending`] and parking.
    #[inline]
    pub fn arm_rx_irq(&self) {
        if self.msix_enabled {
            self.rx.arm_irq();
        }
    }

    /// Masks RX CQ MSI-X interrupts during NAPI drain bursts.
    #[inline]
    pub fn disarm_rx_irq(&self) {
        if self.msix_enabled {
            self.rx.disarm_irq();
        }
    }

    /// Total frames dropped due to TX queue exhaustion.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.tx.tx_drops()
    }

    /// Total Ethernet frames received on Queue 0.
    #[inline]
    pub const fn rx_packets(&self) -> u64 {
        self.rx.rx_packets
    }

    /// Total Ethernet frames transmitted on Queue 0.
    #[inline]
    pub const fn tx_packets(&self) -> u64 {
        self.tx.tx_packets
    }

    /// Total RX + TX MMIO doorbell writes issued on Queue 0.
    #[inline]
    pub const fn doorbell_rings(&self) -> u64 {
        self.rx
            .doorbell_rings
            .saturating_add(self.tx.doorbell_rings)
    }

    /// Enables SPDK-style RX/TX doorbell coalescing for a poll burst.
    #[inline]
    pub fn begin_batch(&mut self) {
        self.rx.defer_doorbell = true;
        self.tx.defer_doorbell = true;
    }

    /// Ends doorbell coalescing and rings any dirty RX/TX doorbells once.
    #[inline]
    pub fn commit_batch(&mut self) {
        self.rx.defer_doorbell = false;
        self.tx.defer_doorbell = false;
        self.rx.flush_doorbell();
        self.tx.flush_doorbell();
    }

    /// Reclaims completed TX DMA slots from the TX completion ring.
    #[inline]
    pub fn reclaim_tx(&mut self) -> usize {
        self.tx.reclaim_tx()
    }

    /// Pops one received frame zero-copy along with a disjoint mutable handle
    /// to the TX ring (matching `smoltcp::phy::Device::receive`).
    #[inline]
    pub fn receive_zero_copy(&mut self) -> Option<(EnaRxBuffer<'_>, &mut EnaTx)> {
        let rx_buf = self.rx.try_recv_zero_copy()?;
        Some((rx_buf, &mut self.tx))
    }

    /// Returns a mutable TX handle if at least one TX DMA slot is free.
    #[inline]
    pub fn transmit_handle(&mut self) -> Option<&mut EnaTx> {
        self.tx.has_free_slot().then_some(&mut self.tx)
    }

    /// Transmits a raw Ethernet frame (`frame.len() <= ENA_MAX_FRAME_LEN`).
    #[inline]
    pub fn send(&mut self, frame: &[u8]) -> Result<(), EnaError> {
        self.tx.send(frame)
    }

    /// Polls for one received Ethernet frame, copies it into `out`, and
    /// immediately reposts the consumed RX DMA buffer(s).
    pub fn try_recv(&mut self, out: &mut [u8]) -> Option<usize> {
        let buf = self.rx.try_recv_zero_copy()?;
        let data = buf.as_slice();
        let copy_len = data.len().min(out.len());
        out[..copy_len].copy_from_slice(&data[..copy_len]);
        (copy_len > 0).then_some(copy_len)
    }
}
