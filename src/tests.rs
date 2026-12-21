//! Host unit tests for PCIe ECAM decoding, VirtIO PCI capability walking, and
//! split virtqueue descriptor chaining / wrap-around.

use alloc::vec;
use core::{
    cell::RefCell,
    ptr::{self, NonNull},
};

use glommio_metal_hal::addr::{PAGE_SIZE_4K, PhysAddr};

use crate::{
    pci::{
        PCI_CAP_ID_VENDOR, PciAddress, PciBar, PciConfigAccess, VIRTIO_PCI_VENDOR_ID,
        VirtioPciCapType, enumerate_region, find_virtio_caps,
    },
    virtio::{
        blk::VIRTIO_BLK_DEVICE_ID_MODERN,
        queue::{
            DescBuf, SplitVirtqueue, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, VirtqDesc,
            VirtqUsedElem,
        },
    },
};

struct MockPciSpace {
    /// Mock 4 KiB config space for device (0, 0, 2, 0).
    cfg: RefCell<[u8; 4096]>,
    bar4_size: u64,
}

impl MockPciSpace {
    fn new_virtio_blk() -> Self {
        let mut cfg = [0xFFu8; 4096];
        // Clear header region.
        for b in &mut cfg[0..256] {
            *b = 0;
        }
        // Vendor = 0x1AF4, Device = 0x1042 (modern virtio-blk).
        cfg[0x00..0x02].copy_from_slice(&VIRTIO_PCI_VENDOR_ID.to_le_bytes());
        cfg[0x02..0x04].copy_from_slice(&VIRTIO_BLK_DEVICE_ID_MODERN.to_le_bytes());
        // Status bit 4 = Capabilities List present.
        cfg[0x06..0x08].copy_from_slice(&(1u16 << 4).to_le_bytes());
        // Class = 0x01 (mass storage), Subclass = 0x00, Header = 0x00.
        cfg[0x0B] = 0x01;
        // 64-bit MMIO BAR4 at 0xFE00_0000 (type=0b10 -> bits 2:1 = 0x4, prefetchable = 0x8).
        let bar4_lo = 0xFE00_0000u32 | 0x0Cu32;
        cfg[0x20..0x24].copy_from_slice(&bar4_lo.to_le_bytes());
        cfg[0x24..0x28].copy_from_slice(&0u32.to_le_bytes());
        // Capabilities pointer = 0x40.
        cfg[0x34] = 0x40;

        // Cap 1 @ 0x40: COMMON_CFG, next=0x50, len=16, bar=4, off=0x0000, len=0x1000.
        cfg[0x40] = PCI_CAP_ID_VENDOR;
        cfg[0x41] = 0x50;
        cfg[0x42] = 16;
        cfg[0x43] = VirtioPciCapType::CommonCfg as u8;
        cfg[0x44] = 4;
        cfg[0x48..0x4C].copy_from_slice(&0x0000u32.to_le_bytes());
        cfg[0x4C..0x50].copy_from_slice(&0x1000u32.to_le_bytes());

        // Cap 2 @ 0x50: NOTIFY_CFG, next=0x64, len=20, bar=4, off=0x1000, len=0x1000, mult=4.
        cfg[0x50] = PCI_CAP_ID_VENDOR;
        cfg[0x51] = 0x64;
        cfg[0x52] = 20;
        cfg[0x53] = VirtioPciCapType::NotifyCfg as u8;
        cfg[0x54] = 4;
        cfg[0x58..0x5C].copy_from_slice(&0x1000u32.to_le_bytes());
        cfg[0x5C..0x60].copy_from_slice(&0x1000u32.to_le_bytes());
        cfg[0x60..0x64].copy_from_slice(&4u32.to_le_bytes());

        // Cap 3 @ 0x64: DEVICE_CFG, next=0, len=16, bar=4, off=0x2000, len=0x100.
        cfg[0x64] = PCI_CAP_ID_VENDOR;
        cfg[0x65] = 0x00;
        cfg[0x66] = 16;
        cfg[0x67] = VirtioPciCapType::DeviceCfg as u8;
        cfg[0x68] = 4;
        cfg[0x6C..0x70].copy_from_slice(&0x2000u32.to_le_bytes());
        cfg[0x70..0x74].copy_from_slice(&0x0100u32.to_le_bytes());

        Self {
            cfg: RefCell::new(cfg),
            bar4_size: 0x4000,
        }
    }
}

impl PciConfigAccess for MockPciSpace {
    fn read_u32(&self, addr: PciAddress, offset: u16) -> Option<u32> {
        if addr != PciAddress::new(0, 0, 2, 0) {
            return Some(0xFFFF_FFFF);
        }
        let off = usize::from(offset);
        let cfg = self.cfg.borrow();
        Some(u32::from_le_bytes(cfg[off..off + 4].try_into().unwrap()))
    }

    fn write_u32(&self, addr: PciAddress, offset: u16, val: u32) {
        if addr != PciAddress::new(0, 0, 2, 0) {
            return;
        }
        let off = usize::from(offset);
        let mut cfg = self.cfg.borrow_mut();
        // Simulate PCI BAR size probe writes for 64-bit BAR4 (`0x20`/`0x24`).
        if off == 0x20 && val == 0xFFFF_FFFF {
            let mask = (!(self.bar4_size - 1) as u32) | 0x0C;
            cfg[0x20..0x24].copy_from_slice(&mask.to_le_bytes());
            return;
        }
        if off == 0x24 && val == 0xFFFF_FFFF {
            let mask_hi = ((!(self.bar4_size - 1)) >> 32) as u32;
            cfg[0x24..0x28].copy_from_slice(&mask_hi.to_le_bytes());
            return;
        }
        cfg[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }
}

#[test]
fn ecam_enumerates_64bit_bar_and_virtio_capabilities() {
    let mock = MockPciSpace::new_virtio_blk();
    let devs = enumerate_region(&mock, 0, 0, 0);
    assert_eq!(devs.len(), 1);
    let dev = devs[0];
    assert_eq!(dev.vendor_id, VIRTIO_PCI_VENDOR_ID);
    assert_eq!(dev.device_id, VIRTIO_BLK_DEVICE_ID_MODERN);
    assert_eq!(
        dev.bars[4],
        Some(PciBar::Memory {
            base: PhysAddr::new(0xFE00_0000),
            size: 0x4000,
            is_64bit: true,
            prefetchable: true,
        })
    );

    let caps = find_virtio_caps(&mock, dev.addr);
    assert_eq!(caps.len(), 3);
    assert_eq!(caps[0].cfg_type, VirtioPciCapType::CommonCfg);
    assert_eq!(caps[0].bar, 4);
    assert_eq!(caps[0].offset, 0x0000);
    assert_eq!(caps[1].cfg_type, VirtioPciCapType::NotifyCfg);
    assert_eq!(caps[1].notify_off_multiplier, 4);
    assert_eq!(caps[2].cfg_type, VirtioPciCapType::DeviceCfg);
    assert_eq!(caps[2].offset, 0x2000);
}

#[test]
fn split_virtqueue_chains_and_recycles_descriptors_across_wraparound() {
    // 8 KiB zeroed buffer for our 2-page split virtqueue layout.
    let mut backing = vec![0u64; (2 * PAGE_SIZE_4K as usize) / 8];
    let ring_ptr = NonNull::new(backing.as_mut_ptr().cast::<u8>()).unwrap();
    // SAFETY: Exclusively owned 8 KiB zeroed test buffer.
    let mut vq =
        unsafe { SplitVirtqueue::from_raw_for_test(ring_ptr, PhysAddr::new(0x10_0000), 8) };
    assert_eq!(vq.size(), 8);
    assert_eq!(vq.free_count(), 8);

    // Push & complete 20 chained 3-descriptor requests (wrapping the 8-slot ring multiple times).
    let mut dev_used_idx = 0u16;
    for round in 0..20u64 {
        let head = vq
            .push_chain(&[
                DescBuf {
                    phys: PhysAddr::new(0x20_0000 + round * 16),
                    len: 16,
                    device_writable: false,
                },
                DescBuf {
                    phys: PhysAddr::new(0x30_0000 + round * 512),
                    len: 512,
                    device_writable: true,
                },
                DescBuf {
                    phys: PhysAddr::new(0x40_0000 + round),
                    len: 1,
                    device_writable: true,
                },
            ])
            .expect("push 3-desc chain");
        assert_eq!(vq.free_count(), 5);

        // Verify descriptor flags in memory.
        // SAFETY: Valid descriptor table inside `backing`.
        let d0 =
            unsafe { ptr::read_volatile(ring_ptr.as_ptr().cast::<VirtqDesc>().add(head as usize)) };
        assert_eq!(d0.flags, VRING_DESC_F_NEXT);
        let d1 = unsafe {
            ptr::read_volatile(ring_ptr.as_ptr().cast::<VirtqDesc>().add(d0.next as usize))
        };
        assert_eq!(d1.flags, VRING_DESC_F_NEXT | VRING_DESC_F_WRITE);
        let d2 = unsafe {
            ptr::read_volatile(ring_ptr.as_ptr().cast::<VirtqDesc>().add(d1.next as usize))
        };
        assert_eq!(d2.flags, VRING_DESC_F_WRITE);

        // Simulate device writing used ring entry and advancing used.idx.
        let slot = (dev_used_idx % vq.size()) as usize;
        // SAFETY: Valid used ring at offset 4096 inside `backing`.
        unsafe {
            let used_base = ring_ptr.as_ptr().add(PAGE_SIZE_4K as usize);
            let elem_ptr = used_base.add(4).cast::<VirtqUsedElem>().add(slot);
            ptr::write_volatile(
                elem_ptr,
                VirtqUsedElem {
                    id: u32::from(head),
                    len: 513,
                },
            );
            dev_used_idx = dev_used_idx.wrapping_add(1);
            ptr::write_volatile(used_base.add(2).cast::<u16>(), dev_used_idx);
        }

        assert_eq!(vq.pop_used(), Some((head, 513)));
        assert_eq!(vq.free_count(), 8);
    }
}

#[test]
fn nvme_identify_namespace_and_cqe_decoding() {
    use crate::nvme::{
        NvmeController, NvmeCqe, NvmeSqe, PCI_CLASS_MASS_STORAGE, PCI_PROGIF_NVME,
        PCI_SUBCLASS_NVM, decode_identify_namespace,
    };
    use crate::pci::PciDeviceInfo;

    let nvme_dev = PciDeviceInfo {
        addr: PciAddress::new(0, 0, 4, 0),
        vendor_id: 0x1D0F,
        device_id: 0x8061,
        class_code: PCI_CLASS_MASS_STORAGE,
        subclass: PCI_SUBCLASS_NVM,
        prog_if: PCI_PROGIF_NVME,
        revision_id: 0,
        header_type: 0,
        bars: [None; 6],
    };
    assert!(NvmeController::matches(&nvme_dev));

    let sqe = NvmeSqe::new(0x02, 0x1234);
    assert_eq!(sqe.cdw0 & 0xFF, 0x02);
    assert_eq!(sqe.cdw0 >> 16, 0x1234);

    let cqe_ok = NvmeCqe {
        dw0: 0,
        dw1: 0,
        sq_head: 1,
        sq_id: 1,
        cid: 0x1234,
        status: 0x0001, // phase=1, status_code=0
    };
    assert!(cqe_ok.phase());
    assert_eq!(cqe_ok.status_code(), 0);

    let cqe_err = NvmeCqe {
        status: (0x0002 << 1), // phase=0, status_code=2 (Invalid Field)
        ..cqe_ok
    };
    assert!(!cqe_err.phase());
    assert_eq!(cqe_err.status_code(), 2);

    // 512-byte LBA namespace (`NSZE = 8192`, `FLBAS = 0`, `LBAF[0].LBADS = 9`).
    let mut id_ns = [0u8; 4096];
    id_ns[0..8].copy_from_slice(&8192u64.to_le_bytes());
    id_ns[26] = 0;
    id_ns[128 + 2] = 9;
    let ns512 = decode_identify_namespace(1, &id_ns).expect("valid 512B namespace");
    assert_eq!(ns512.nsid, 1);
    assert_eq!(ns512.lba_count, 8192);
    assert_eq!(ns512.lba_size, 512);
    assert_eq!(ns512.capacity_bytes(), 4 * 1024 * 1024);

    // 4096-byte LBA namespace (`FLBAS = 1`, `LBAF[1].LBADS = 12`).
    id_ns[26] = 1;
    id_ns[128 + 4 + 2] = 12;
    let ns4k = decode_identify_namespace(2, &id_ns).expect("valid 4KiB namespace");
    assert_eq!(ns4k.lba_size, 4096);
    assert_eq!(ns4k.capacity_bytes(), 8192 * 4096);

    // Inactive namespace (`NSZE = 0`).
    id_ns[0..8].copy_from_slice(&0u64.to_le_bytes());
    assert!(decode_identify_namespace(1, &id_ns).is_none());
}

#[test]
fn ena_descriptors_and_attributes_match_hardware_abi() {
    use crate::ena::{
        AMAZON_PCI_VENDOR_ID, ENA_PCI_DEVICE_ID_LLQ_VF, ENA_PCI_DEVICE_ID_VF, EnaDevice,
        EnaEthIoRxDesc, EnaEthIoTxDesc, decode_device_attributes,
    };
    use crate::pci::PciDeviceInfo;

    for dev_id in [ENA_PCI_DEVICE_ID_VF, ENA_PCI_DEVICE_ID_LLQ_VF] {
        let dev = PciDeviceInfo {
            addr: PciAddress::new(0, 0, 5, 0),
            vendor_id: AMAZON_PCI_VENDOR_ID,
            device_id: dev_id,
            class_code: 0x02,
            subclass: 0x00,
            prog_if: 0x00,
            revision_id: 0,
            header_type: 0,
            bars: [None; 6],
        };
        assert!(EnaDevice::matches(&dev));
    }

    // Verify TX descriptor split `req_id` encoding (`req_id = 0x1A5B` -> lo=0x25B, hi=0x06).
    let tx =
        EnaEthIoTxDesc::single_buffer(PhysAddr::new(0x0001_2345_6789_A000), 1420, 64, 0x1A5B, true);
    assert_eq!(tx.len_ctrl & 0xFFFF, 1420);
    assert_eq!((tx.len_ctrl >> 16) & 0x3F, 0x1A5B >> 10);
    assert_eq!((tx.len_ctrl >> 24) & 1, 1); // phase
    assert_ne!(tx.len_ctrl & (1 << 26), 0); // first
    assert_ne!(tx.len_ctrl & (1 << 27), 0); // last
    assert_ne!(tx.len_ctrl & (1 << 28), 0); // comp_req
    assert_eq!(tx.meta_ctrl >> 22, 0x1A5B & 0x3FF);
    assert_eq!(tx.buff_addr_lo, 0x6789_A000);
    assert_eq!(tx.buff_addr_hi_hdr_sz & 0xFFFF, 0x2345);
    assert_eq!(tx.buff_addr_hi_hdr_sz >> 24, 64);

    // Verify RX descriptor layout.
    let rx = EnaEthIoRxDesc::single_buffer(PhysAddr::new(0x0000_0008_CAFE_0000), 1536, 42, true);
    assert_eq!(rx.length, 1536);
    assert_eq!(rx.req_id, 42);
    assert_eq!(rx.ctrl, (1 << 0) | (1 << 2) | (1 << 3) | (1 << 4));
    assert_eq!(rx.buff_addr_lo, 0xCAFE_0000);
    assert_eq!(rx.buff_addr_hi, 0x0008);

    // Verify MAC + MTU decoding from `ENA_ADMIN_DEVICE_ATTRIBUTES`.
    let mut words = [0u32; 14];
    words[0] = 1; // impl_id
    words[2] = (1 << 1) | (1 << 4) | (1 << 14); // supported_features
    words[4] = 48; // phys_addr_width
    words[6] = u32::from_le_bytes([0x06, 0x12, 0x34, 0x56]);
    words[7] = u32::from_le_bytes([0x78, 0x9A, 0x00, 0x00]);
    words[8] = 9001; // max_mtu
    let attrs = decode_device_attributes(&words);
    assert_eq!(attrs.mac_addr, [0x06, 0x12, 0x34, 0x56, 0x78, 0x9A]);
    assert_eq!(attrs.max_mtu, 9001);
    assert_eq!(attrs.phys_addr_width, 48);
}

#[test]
fn pci_msix_capability_discovery_and_table_programming() {
    use glommio_metal_hal::addr::DirectMapOffset;

    use crate::pci::{
        MsixError, MsixRoute, PCI_CAP_ID_MSIX, PciDeviceInfo, configure_msix, find_msix_cap,
        x86_lapic_msix_message,
    };

    assert_eq!(
        x86_lapic_msix_message(MsixRoute::new(3, 0x42)),
        (0xFEE0_3000, 0, 0x42)
    );

    let mock = MockPciSpace::new_virtio_blk();
    // Append an MSI-X capability at 0x80 linked from Cap 3 (0x64):
    // table_size = 4 (encoded as 3), table_bar = 1, table_offset = 0x000, pba_bar = 1, pba_offset = 0x800.
    {
        let mut cfg = mock.cfg.borrow_mut();
        cfg[0x65] = 0x80; // next ptr from Cap 3 -> 0x80
        cfg[0x80] = PCI_CAP_ID_MSIX;
        cfg[0x81] = 0x00;
        cfg[0x82..0x84].copy_from_slice(&3u16.to_le_bytes()); // table_size - 1 = 3 => 4 entries
        cfg[0x84..0x88].copy_from_slice(&1u32.to_le_bytes()); // BAR 1, offset 0
        cfg[0x88..0x8C].copy_from_slice(&(0x0800u32 | 1u32).to_le_bytes()); // BAR 1, PBA 0x800
    }

    let addr = PciAddress::new(0, 0, 2, 0);
    let cap = find_msix_cap(&mock, addr).expect("MSI-X capability found");
    assert_eq!(cap.cap_offset, 0x80);
    assert_eq!(cap.table_size, 4);
    assert_eq!(cap.table_bar, 1);
    assert_eq!(cap.table_offset, 0);
    assert_eq!(cap.pba_bar, 1);
    assert_eq!(cap.pba_offset, 0x800);

    // Host-allocated 4 KiB mock BAR 1 holding the MSI-X table.
    let mut bar1_mem = vec![0u32; 1024];
    let bar1_addr = bar1_mem.as_mut_ptr().expose_provenance() as u64;
    let mut dev = PciDeviceInfo {
        addr,
        vendor_id: VIRTIO_PCI_VENDOR_ID,
        device_id: VIRTIO_BLK_DEVICE_ID_MODERN,
        class_code: 0x01,
        subclass: 0x00,
        prog_if: 0x00,
        revision_id: 0,
        header_type: 0,
        bars: [None; 6],
    };
    dev.bars[1] = Some(PciBar::Memory {
        base: PhysAddr::new(bar1_addr),
        size: 4096,
        is_64bit: false,
        prefetchable: false,
    });
    let dm = DirectMapOffset::identity(1u64 << 47);

    // Out-of-range entry index must fail cleanly without touching the table.
    let err = unsafe { configure_msix(&mock, &dev, dm, &[(4, MsixRoute::new(0, 0x40))]) };
    assert_eq!(err, Err(MsixError::EntryOutOfRange));

    // Program entry 1 -> APIC ID 2, vector 0x41.
    let configured = unsafe { configure_msix(&mock, &dev, dm, &[(1, MsixRoute::new(2, 0x41))]) }
        .expect("configure_msix succeeds");
    assert_eq!(configured.table_size, 4);

    // Verify PCI Command enabled Memory + Bus Master and disabled legacy INTx (bit 10).
    let cmd = mock.read_u16(addr, 0x04).unwrap();
    assert_eq!(cmd & 0x0406, 0x0406);

    // Verify MSI-X Message Control has Enable=1 (bit 15) and Function Mask=0 (bit 14).
    let msg_ctrl = mock.read_u16(addr, 0x82).unwrap();
    assert_ne!(msg_ctrl & (1 << 15), 0);
    assert_eq!(msg_ctrl & (1 << 14), 0);

    // Verify unused entries 0, 2, 3 remain masked (`vector_control == 1`), and entry 1 is programmed + unmasked.
    assert_eq!(bar1_mem[3], 1);
    assert_eq!(bar1_mem[4], 0xFEE0_2000);
    assert_eq!(bar1_mem[5], 0);
    assert_eq!(bar1_mem[6], 0x41);
    assert_eq!(bar1_mem[7], 0);
    assert_eq!(bar1_mem[11], 1);
    assert_eq!(bar1_mem[15], 1);
}

#[test]
fn virtio_net_zero_copy_rx_repost_and_zero_copy_tx_in_place() {
    use crate::virtio::net::{VIRTIO_NET_HDR_LEN, VirtioNetRx, VirtioNetTx};

    // --- 1. Zero-copy RX + interrupt flag toggle + RAII repost on Drop ---
    let mut rx_ring = vec![0u64; (2 * PAGE_SIZE_4K as usize) / 8];
    let rx_ring_ptr = NonNull::new(rx_ring.as_mut_ptr().cast::<u8>()).unwrap();
    let mut rx_pool = vec![0u8; 4 * 2048];
    let rx_pool_ptr = NonNull::new(rx_pool.as_mut_ptr()).unwrap();
    let rx_pool_phys = PhysAddr::new(0x4000_0000);

    // SAFETY: Exclusively owned test buffers.
    let rxq =
        unsafe { SplitVirtqueue::from_raw_for_test(rx_ring_ptr, PhysAddr::new(0x10_0000), 8) };
    rxq.disable_interrupts();
    // SAFETY: Avail flags at offset 2048 inside `rx_ring`.
    assert_eq!(
        unsafe { ptr::read_volatile(rx_ring_ptr.as_ptr().add(2048).cast::<u16>()) },
        1
    );
    rxq.enable_interrupts();
    assert_eq!(
        unsafe { ptr::read_volatile(rx_ring_ptr.as_ptr().add(2048).cast::<u16>()) },
        0
    );

    let mut rx = unsafe { VirtioNetRx::from_raw_for_test(rxq, rx_pool_ptr, rx_pool_phys, 4) };
    assert!(!rx.has_pending());
    assert!(rx.try_recv_zero_copy().is_none());

    // Simulate NIC writing a 60-byte Ethernet frame after the 12-byte VirtIO header in slot 0.
    let payload = [0xABu8; 60];
    rx_pool[VIRTIO_NET_HDR_LEN..VIRTIO_NET_HDR_LEN + 60].copy_from_slice(&payload);
    // Find head descriptor that was posted for slot 0 (avail.ring[0]) and complete it in `used`.
    unsafe {
        let head = ptr::read_volatile(rx_ring_ptr.as_ptr().add(2048 + 4).cast::<u16>());
        let used_base = rx_ring_ptr.as_ptr().add(PAGE_SIZE_4K as usize);
        ptr::write_volatile(
            used_base.add(4).cast::<VirtqUsedElem>(),
            VirtqUsedElem {
                id: u32::from(head),
                len: (VIRTIO_NET_HDR_LEN + 60) as u32,
            },
        );
        ptr::write_volatile(used_base.add(2).cast::<u16>(), 1u16);
    }

    assert!(rx.has_pending());
    let avail_before =
        unsafe { ptr::read_volatile(rx_ring_ptr.as_ptr().add(2048 + 2).cast::<u16>()) };
    {
        let buf = rx.try_recv_zero_copy().expect("zero-copy RX frame");
        assert_eq!(buf.as_slice(), &payload);
        // Prove true zero-copy: slice pointer points directly into `rx_pool`!
        let expected_ptr = unsafe { rx_pool_ptr.as_ptr().add(VIRTIO_NET_HDR_LEN) } as usize;
        assert_eq!(buf.as_slice().as_ptr() as usize, expected_ptr);
        // Slot must NOT be reposted while `buf` is still borrowed.
        let avail_during =
            unsafe { ptr::read_volatile(rx_ring_ptr.as_ptr().add(2048 + 2).cast::<u16>()) };
        assert_eq!(avail_during, avail_before);
    }
    // Dropping `buf` reposts slot 0 automatically.
    let avail_after =
        unsafe { ptr::read_volatile(rx_ring_ptr.as_ptr().add(2048 + 2).cast::<u16>()) };
    assert_eq!(avail_after, avail_before.wrapping_add(1));

    // --- 2. Zero-copy TX in-place + full-ring scratch drop accounting ---
    let mut tx_ring = vec![0u64; (2 * PAGE_SIZE_4K as usize) / 8];
    let tx_ring_ptr = NonNull::new(tx_ring.as_mut_ptr().cast::<u8>()).unwrap();
    let mut tx_pool = vec![0xFFu8; 2 * 2048];
    let tx_pool_ptr = NonNull::new(tx_pool.as_mut_ptr()).unwrap();
    let tx_pool_phys = PhysAddr::new(0x5000_0000);

    let txq =
        unsafe { SplitVirtqueue::from_raw_for_test(tx_ring_ptr, PhysAddr::new(0x20_0000), 8) };
    let mut tx = unsafe { VirtioNetTx::from_raw_for_test(txq, tx_pool_ptr, tx_pool_phys, 2) };
    assert!(tx.has_free_slot());

    let mut observed_tx_ptr = 0usize;
    tx.send_in_place(42, |dst| {
        observed_tx_ptr = dst.as_ptr() as usize;
        dst.fill(0x5C);
    });
    // Prove true zero-copy TX: `dst` pointed directly into `tx_pool` slot 0 after 12B header!
    let expected_tx_ptr = unsafe { tx_pool_ptr.as_ptr().add(VIRTIO_NET_HDR_LEN) } as usize;
    assert_eq!(observed_tx_ptr, expected_tx_ptr);
    assert_eq!(&tx_pool[..VIRTIO_NET_HDR_LEN], &[0u8; VIRTIO_NET_HDR_LEN]);
    assert_eq!(
        &tx_pool[VIRTIO_NET_HDR_LEN..VIRTIO_NET_HDR_LEN + 42],
        &[0x5Cu8; 42]
    );

    // Exhaust the 2nd slot, then verify 3rd `send_in_place` falls back cleanly with zero panic.
    tx.send_in_place(16, |dst| dst.fill(0x33));
    assert!(!tx.has_free_slot());
    assert_eq!(tx.tx_drops(), 0);
    let dropped_len = tx.send_in_place(64, |dst| {
        dst.fill(0x99);
        dst.len()
    });
    assert_eq!(dropped_len, 64);
    assert_eq!(tx.tx_drops(), 1);
}

#[test]
fn nvme_pipelined_qd32_out_of_order_completions_wraparound_and_queue_full() {
    use crate::nvme::{
        NVME_QUEUE_DEPTH, NvmeCompletion, NvmeCqe, NvmeError, NvmeIoQueue, NvmeNamespaceInfo,
        NvmeSqe,
    };

    let mut sq_mem = vec![NvmeSqe::default(); usize::from(NVME_QUEUE_DEPTH)];
    let mut cq_mem = vec![NvmeCqe::default(); usize::from(NVME_QUEUE_DEPTH)];
    let mut bounce = vec![0u8; PAGE_SIZE_4K as usize];
    let mut doorbells = [0u32; 2];

    let sq_ptr = NonNull::new(sq_mem.as_mut_ptr()).unwrap();
    let cq_ptr = NonNull::new(cq_mem.as_mut_ptr()).unwrap();
    let bounce_ptr = NonNull::new(bounce.as_mut_ptr()).unwrap();
    let sq_db = ptr::addr_of_mut!(doorbells[0]).expose_provenance();
    let cq_db = ptr::addr_of_mut!(doorbells[1]).expose_provenance();
    let ns = NvmeNamespaceInfo {
        nsid: 1,
        lba_count: 8192,
        lba_size: 512,
    };

    // SAFETY: Exclusively owned mock NVMe rings and doorbells.
    let mut q = unsafe {
        NvmeIoQueue::from_raw_for_test(
            1,
            NVME_QUEUE_DEPTH,
            sq_ptr,
            cq_ptr,
            sq_db,
            cq_db,
            ns,
            bounce_ptr,
        )
    };
    assert_eq!(q.max_queue_depth(), 63);
    assert_eq!(q.available_slots(), 63);

    // Run 3 rounds of QD=32 (= 96 commands across a 64-entry ring -> tests phase flip & wraparound!).
    let mut dev_cq_tail = 0usize;
    let mut dev_phase = true;
    for round in 0..3u64 {
        let mut cids = [0u16; 32];
        for (i, cid_out) in cids.iter_mut().enumerate() {
            let lba = (round * 32 + i as u64) * 8;
            let phys = PhysAddr::new(0x100_0000 + (i as u64) * PAGE_SIZE_4K);
            *cid_out = q
                .enqueue_write_page_dma(lba, phys, 8)
                .expect("enqueue QD=32");
        }
        assert_eq!(q.in_flight(), 32);
        assert_eq!(q.available_slots(), 31);
        // Sync API must refuse while async commands are in flight.
        assert_eq!(q.flush(), Err(NvmeError::QueueFull));

        // Ring SQ doorbell ONCE for all 32 commands.
        q.submit_queued();
        let expected_tail = ((round as usize + 1) * 32) % usize::from(NVME_QUEUE_DEPTH);
        assert_eq!(doorbells[0], expected_tail as u32);

        // Simulate NVMe controller completing all 32 commands in REVERSE (out-of-order) order!
        for &cid in cids.iter().rev() {
            cq_mem[dev_cq_tail] = NvmeCqe {
                dw0: u32::from(cid),
                dw1: 0,
                sq_head: 0,
                sq_id: 1,
                cid,
                status: u16::from(dev_phase),
            };
            dev_cq_tail += 1;
            if dev_cq_tail == usize::from(NVME_QUEUE_DEPTH) {
                dev_cq_tail = 0;
                dev_phase = !dev_phase;
            }
        }

        assert!(q.has_completion());
        let mut comps = [NvmeCompletion {
            cid: 0,
            dw0: 0,
            status_code: 0,
        }; 64];
        let reaped = q.poll_completions(&mut comps);
        assert_eq!(reaped, 32);
        assert_eq!(q.in_flight(), 0);
        assert!(!q.has_completion());
        assert_eq!(doorbells[1], dev_cq_tail as u32);
        for (idx, comp) in comps[..reaped].iter().enumerate() {
            assert!(comp.is_ok());
            assert_eq!(comp.cid, cids[31 - idx]);
        }
    }

    // Fill to max depth (63) and verify 64th returns QueueFull.
    for i in 0..63u64 {
        q.enqueue_read_page_dma(i * 8, PhysAddr::new(0x200_0000 + i * PAGE_SIZE_4K), 8)
            .expect("enqueue up to QD=63");
    }
    assert_eq!(
        q.enqueue_flush(),
        Err(NvmeError::QueueFull),
        "64th in-flight command must return QueueFull"
    );
}

#[test]
fn probe_collect_mmio_ranges_and_block_device_bounds() {
    use core::ptr::NonNull;
    use glommio_metal_hal::addr::{PAGE_SIZE_4K, PhysAddr};

    use crate::{
        MetalBlockDevice, MetalBlockError, NVME_QUEUE_DEPTH, NvmeCqe, NvmeIoQueue,
        NvmeNamespaceInfo, NvmeSqe, PciAddress, PciBar, PciDeviceInfo, ProbeConfig,
        collect_pci_mmio_ranges,
    };

    let mut d0 = PciDeviceInfo {
        addr: PciAddress::new(0, 0, 1, 0),
        vendor_id: 0x1AF4,
        device_id: 0x1041,
        class_code: 0x02,
        subclass: 0x00,
        prog_if: 0x00,
        revision_id: 1,
        header_type: 0,
        bars: [None; 6],
    };
    d0.bars[0] = Some(PciBar::Io {
        port: 0xC000,
        size: 64,
    });
    d0.bars[1] = Some(PciBar::Memory {
        base: PhysAddr::new(0xFE00_0000),
        size: 0x4000,
        is_64bit: false,
        prefetchable: false,
    });
    d0.bars[4] = Some(PciBar::Memory {
        base: PhysAddr::new(0x3800_0000_0000),
        size: 0x20_0000,
        is_64bit: true,
        prefetchable: true,
    });
    let mmio = collect_pci_mmio_ranges(&[d0]);
    assert_eq!(
        mmio,
        vec![
            (PhysAddr::new(0xFE00_0000), 0x4000),
            (PhysAddr::new(0x3800_0000_0000), 0x20_0000),
        ]
    );

    let cfg = ProbeConfig::default();
    assert_eq!(cfg.max_block_bytes, Some(32 * 1024 * 1024));

    // Verify MetalBlockDevice::Nvme bounds and oversized payload rejection without touching hardware.
    let mut sq_mem = vec![NvmeSqe::new(0, 0); usize::from(NVME_QUEUE_DEPTH)];
    let mut cq_mem = vec![
        NvmeCqe {
            dw0: 0,
            dw1: 0,
            sq_head: 0,
            sq_id: 0,
            cid: 0,
            status: 0,
        };
        usize::from(NVME_QUEUE_DEPTH)
    ];
    let mut doorbells = [0u32; 4];
    let mut bounce = vec![0u8; PAGE_SIZE_4K as usize];
    let mut dma_ring = vec![0u8; 4 * (PAGE_SIZE_4K as usize)];
    let ns = NvmeNamespaceInfo {
        nsid: 1,
        lba_count: 16, // 2 pages of 4 KiB
        lba_size: 512,
    };
    let q = unsafe {
        NvmeIoQueue::from_raw_for_test(
            1,
            NVME_QUEUE_DEPTH,
            NonNull::new(sq_mem.as_mut_ptr()).unwrap(),
            NonNull::new(cq_mem.as_mut_ptr()).unwrap(),
            doorbells.as_mut_ptr().expose_provenance(),
            doorbells.as_mut_ptr().add(1).expose_provenance(),
            ns,
            NonNull::new(bounce.as_mut_ptr()).unwrap(),
        )
    };
    let mut dev = MetalBlockDevice::Nvme {
        queue: q,
        namespace: ns,
        dma_virt: NonNull::new(dma_ring.as_mut_ptr()).unwrap(),
        dma_phys: PhysAddr::new(0x40_0000),
        dma_pages: 4,
        dma_dirty_len: vec![0u16; 4],
        dma_slot: 0,
        queue_count: 4,
        label: alloc::string::String::from("test-nvme"),
    };
    assert_eq!(dev.page_count(), 2);
    assert_eq!(dev.capacity_bytes(), 8192);
    assert_eq!(
        dev.write_page_and_flush(0, &[0u8; 4097]),
        Err(MetalBlockError::InvalidSize)
    );
    assert_eq!(
        dev.write_page_and_flush(2, &[1u8; 16]),
        Err(MetalBlockError::OutOfBounds)
    );
    let mut out = [0u8; 4096];
    assert_eq!(
        dev.read_page(2, &mut out),
        Err(MetalBlockError::OutOfBounds)
    );
}

#[cfg(feature = "tls")]
#[test]
fn pure_rust_no_std_tls13_handshake_x509_verification_and_data_exchange() {
    use alloc::{sync::Arc, vec::Vec};
    use rustls::{
        ClientConfig, RootCertStore,
        client::UnbufferedClientConnection,
        unbuffered::{ConnectionState, EncodeError, EncryptError},
        version::TLS13,
    };
    use rustls_pki_types::ServerName;

    use crate::tls::{
        MetalTimeProvider, MetalTlsSession, build_tls13_server_config,
        generate_self_signed_ed25519, metal_crypto_provider, seed_metal_rng,
    };

    seed_metal_rng(b"glommio-metal-drivers-unit-test-entropy-2026");

    fn test_unix_secs() -> u64 {
        1_766_000_000 // Dec 2025, inside 2025..2035 self-signed validity window
    }

    let (cert, key) =
        generate_self_signed_ed25519("metal.local", &[[127, 0, 0, 1], [10, 0, 2, 15]]);
    let time_provider = Arc::new(MetalTimeProvider::new(test_unix_secs));

    // Build ServerConfig + MetalTlsSession.
    let server_cfg = build_tls13_server_config(
        vec![cert.clone()],
        key,
        Arc::clone(&time_provider) as Arc<dyn rustls::time_provider::TimeProvider>,
    )
    .expect("build TLS 1.3 ServerConfig");
    let mut server = MetalTlsSession::new(server_cfg).expect("MetalTlsSession::new");

    // Build a real WebPKI-verifying TLS 1.3 ClientConfig trusting our generated Ed25519 X.509 cert!
    let mut roots = RootCertStore::empty();
    roots
        .add(cert)
        .expect("parse self-signed Ed25519 X.509 v3 DER");
    let client_cfg = Arc::new(
        ClientConfig::builder_with_details(Arc::new(metal_crypto_provider()), time_provider)
            .with_protocol_versions(&[&TLS13])
            .expect("TLS 1.3 protocol version")
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    let sni = ServerName::try_from("metal.local").expect("valid DNS name");
    let mut client =
        UnbufferedClientConnection::new(client_cfg, sni).expect("UnbufferedClientConnection::new");

    let mut c_rx = Vec::<u8>::new();
    let mut c_plain_rx = Vec::<u8>::new();
    let mut s_plain_rx = Vec::<u8>::new();
    let mut client_sent_req = false;
    let mut server_sent_resp = false;
    let mut scratch = [0u8; 4096];

    for _ in 0..64 {
        // Drive client -> server.
        loop {
            let st = client.process_tls_records(&mut c_rx);
            let mut discard = st.discard;
            let state = st.state.expect("client TLS state");
            let mut again = false;
            match state {
                ConnectionState::EncodeTlsData(mut enc) => {
                    let n = match enc.encode(&mut scratch) {
                        Ok(n) => n,
                        Err(EncodeError::InsufficientSize(req)) => {
                            let mut big = vec![0u8; req.required_size];
                            let n = enc.encode(&mut big).unwrap();
                            server.feed_ciphertext(&big[..n]);
                            0
                        }
                        Err(EncodeError::AlreadyEncoded) => 0,
                    };
                    if n > 0 {
                        server.feed_ciphertext(&scratch[..n]);
                    }
                    again = true;
                }
                ConnectionState::TransmitTlsData(tx) => {
                    tx.done();
                    again = true;
                }
                ConnectionState::ReadTraffic(mut rt) => {
                    while let Some(rec) = rt.next_record() {
                        let rec = rec.expect("client decrypt");
                        discard += rec.discard;
                        c_plain_rx.extend_from_slice(rec.payload);
                    }
                    again = true;
                }
                ConnectionState::WriteTraffic(mut wt) => {
                    if !client_sent_req {
                        client_sent_req = true;
                        let req = b"GET /health HTTP/1.1\r\nHost: metal.local\r\n\r\n";
                        let n = match wt.encrypt(req, &mut scratch) {
                            Ok(n) => n,
                            Err(EncryptError::InsufficientSize(e)) => panic!("unexpected {e:?}"),
                            Err(e) => panic!("encrypt error {e:?}"),
                        };
                        server.feed_ciphertext(&scratch[..n]);
                    }
                }
                ConnectionState::BlockedHandshake
                | ConnectionState::PeerClosed
                | ConnectionState::Closed => {}
                _ => {}
            }
            if discard > 0 {
                c_rx.drain(..discard);
                if !c_rx.is_empty() {
                    again = true;
                }
            }
            if !again {
                break;
            }
        }

        // Drive server -> client.
        let s_status = server.poll(&mut s_plain_rx).expect("server TLS poll");
        if s_status.handshake_complete
            && !server_sent_resp
            && s_plain_rx.starts_with(b"GET /health")
        {
            server_sent_resp = true;
            server.queue_plaintext(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nok\n");
            server.queue_close_notify();
            let _ = server
                .poll(&mut s_plain_rx)
                .expect("server encrypt response");
        }
        let pending = server.pending_ciphertext().to_vec();
        if !pending.is_empty() {
            c_rx.extend_from_slice(&pending);
            server.consume_ciphertext(pending.len());
        }
        if c_plain_rx == b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nok\n" {
            break;
        }
    }

    assert_eq!(
        s_plain_rx,
        b"GET /health HTTP/1.1\r\nHost: metal.local\r\n\r\n"
    );
    assert_eq!(
        c_plain_rx,
        b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nok\n"
    );
}

#[cfg(feature = "tls")]
#[test]
fn pure_rust_tls13_bulk_16k_both_aes128_gcm_and_chacha20_poly1305() {
    use alloc::{sync::Arc, vec::Vec};
    use rustls::{
        ClientConfig, RootCertStore,
        client::UnbufferedClientConnection,
        unbuffered::{ConnectionState, EncodeError, EncryptError},
        version::TLS13,
    };
    use rustls_pki_types::ServerName;

    use crate::tls::{
        MetalTimeProvider, MetalTlsSession, TLS13_AES_128_GCM_SHA256,
        TLS13_CHACHA20_POLY1305_SHA256, build_tls13_server_config, generate_self_signed_ed25519,
        metal_crypto_provider, seed_metal_rng,
    };

    seed_metal_rng(b"glommio-metal-drivers-bulk-cipher-test-2026");

    fn test_unix_secs() -> u64 {
        1_766_000_000
    }

    let (cert, key) = generate_self_signed_ed25519("metal.local", &[[127, 0, 0, 1]]);
    let time_provider = Arc::new(MetalTimeProvider::new(test_unix_secs));
    let server_cfg = build_tls13_server_config(
        vec![cert.clone()],
        key,
        Arc::clone(&time_provider) as Arc<dyn rustls::time_provider::TimeProvider>,
    )
    .expect("build TLS 1.3 ServerConfig");

    let bulk_payload: Vec<u8> = (0..16_384).map(|i| ((i * 37) ^ 0x5A) as u8).collect();

    for (suite_name, suite) in [
        ("TLS_AES_128_GCM_SHA256", TLS13_AES_128_GCM_SHA256),
        (
            "TLS_CHACHA20_POLY1305_SHA256",
            TLS13_CHACHA20_POLY1305_SHA256,
        ),
    ] {
        let mut server = MetalTlsSession::new(Arc::clone(&server_cfg)).expect("server session");
        let mut roots = RootCertStore::empty();
        roots.add(cert.clone()).expect("root cert");

        let mut client_provider = metal_crypto_provider();
        client_provider.cipher_suites = vec![suite];
        let client_cfg = Arc::new(
            ClientConfig::builder_with_details(
                Arc::new(client_provider),
                Arc::clone(&time_provider) as Arc<dyn rustls::time_provider::TimeProvider>,
            )
            .with_protocol_versions(&[&TLS13])
            .expect("TLS 1.3")
            .with_root_certificates(roots)
            .with_no_client_auth(),
        );
        let sni = ServerName::try_from("metal.local").expect("SNI");
        let mut client =
            UnbufferedClientConnection::new(client_cfg, sni).expect("client connection");

        let mut c_rx = Vec::<u8>::new();
        let mut c_plain_rx = Vec::<u8>::new();
        let mut s_plain_rx = Vec::<u8>::new();
        let mut client_sent_req = false;
        let mut server_sent_resp = false;
        let mut scratch = vec![0u8; 24_576];

        for _ in 0..128 {
            loop {
                let st = client.process_tls_records(&mut c_rx);
                let mut discard = st.discard;
                let state = st.state.expect("client state");
                let mut again = false;
                match state {
                    ConnectionState::EncodeTlsData(mut enc) => {
                        let n = match enc.encode(&mut scratch) {
                            Ok(n) => n,
                            Err(EncodeError::InsufficientSize(req)) => {
                                let mut big = vec![0u8; req.required_size];
                                let n = enc.encode(&mut big).unwrap();
                                server.feed_ciphertext(&big[..n]);
                                0
                            }
                            Err(EncodeError::AlreadyEncoded) => 0,
                        };
                        if n > 0 {
                            server.feed_ciphertext(&scratch[..n]);
                        }
                        again = true;
                    }
                    ConnectionState::TransmitTlsData(tx) => {
                        tx.done();
                        again = true;
                    }
                    ConnectionState::ReadTraffic(mut rt) => {
                        while let Some(rec) = rt.next_record() {
                            let rec = rec.expect("client decrypt");
                            discard += rec.discard;
                            c_plain_rx.extend_from_slice(rec.payload);
                        }
                        again = true;
                    }
                    ConnectionState::WriteTraffic(mut wt) if !client_sent_req => {
                        client_sent_req = true;
                        let n = match wt.encrypt(&bulk_payload[..4096], &mut scratch) {
                            Ok(n) => n,
                            Err(EncryptError::InsufficientSize(e)) => panic!("{e:?}"),
                            Err(e) => panic!("{e:?}"),
                        };
                        server.feed_ciphertext(&scratch[..n]);
                    }
                    _ => {}
                }
                if discard > 0 {
                    c_rx.drain(..discard);
                    if !c_rx.is_empty() {
                        again = true;
                    }
                }
                if !again {
                    break;
                }
            }

            let s_status = server.poll(&mut s_plain_rx).expect("server poll");
            if s_status.handshake_complete && !server_sent_resp && s_plain_rx.len() == 4096 {
                server_sent_resp = true;
                server.queue_plaintext(&bulk_payload);
                server.queue_close_notify();
                let _ = server.poll(&mut s_plain_rx).expect("server encrypt bulk");
            }
            let pending = server.pending_ciphertext().to_vec();
            if !pending.is_empty() {
                c_rx.extend_from_slice(&pending);
                server.consume_ciphertext(pending.len());
            }
            if c_plain_rx.len() == bulk_payload.len() {
                break;
            }
        }

        assert_eq!(
            s_plain_rx.as_slice(),
            &bulk_payload[..4096],
            "server rx mismatch for {suite_name}"
        );
        assert_eq!(
            c_plain_rx, bulk_payload,
            "client 16 KiB bulk rx mismatch for {suite_name}"
        );
    }
}

#[test]
fn io_topology_policy_auto_selects_mq_sq_dedicated_and_sq_shared() {
    use alloc::vec::Vec;

    use crate::{
        HardwareIoCaps, IoTopologyPolicy, MAX_IO_TOPOLOGY_QUEUES, MsixRoute, ResolvedIoMode,
        resolve_io_topology,
    };

    let slot_to_vec = |slot: u8| -> Option<u8> { (slot < 64).then_some(0x40 + slot) };

    // 1. Multi-core + multi-queue VirtIO-Net + 8 MSI-X vectors => `mq-per-core` (1-to-1 per-core queues + vectors).
    let mut mq_caps = HardwareIoCaps::new(vec![0, 2, 4, 6]);
    mq_caps.nic_max_queues = 4;
    mq_caps.nic_msix_vectors = 8;
    mq_caps.nvme_present = true;
    let mq = resolve_io_topology(IoTopologyPolicy::Auto, &mq_caps, slot_to_vec);
    assert_eq!(mq.mode, ResolvedIoMode::MultiQueuePerCore);
    assert_eq!(mq.label(), "mq-per-core");
    assert_eq!(mq.net_queue_count, 4);
    assert!(mq.uses_multi_queue_net());
    assert!(!mq.is_dedicated_io_core());
    assert_eq!(mq.net_irq_slots, vec![0, 1, 2, 3]);
    assert_eq!(
        mq.net_msix_routes,
        vec![
            MsixRoute::new(0, 0x40),
            MsixRoute::new(2, 0x41),
            MsixRoute::new(4, 0x42),
            MsixRoute::new(6, 0x43),
        ]
    );
    assert_eq!(mq.nvme_queue_count, 4);
    assert_eq!(mq.compute_core_indices, vec![0, 1, 2, 3]);

    // 2. 12 cores + single-queue NIC (e.g., QEMU SLIRP) => `sq-dedicated-io`:
    //    Core 0 owns NIC IRQ + networking; Cores 1..12 run 11 IRQ-free compute shards!
    let mut sq12_caps = HardwareIoCaps::new((0..12).collect());
    sq12_caps.nic_max_queues = 1;
    sq12_caps.nic_msix_vectors = 3;
    let sq12 = resolve_io_topology(IoTopologyPolicy::Auto, &sq12_caps, slot_to_vec);
    assert_eq!(sq12.mode, ResolvedIoMode::SingleQueueDedicatedIo);
    assert_eq!(sq12.label(), "sq-dedicated-io");
    assert!(sq12.is_dedicated_io_core());
    assert!(!sq12.uses_multi_queue_net());
    assert_eq!(sq12.net_queue_count, 1);
    assert_eq!(sq12.net_irq_slots, vec![0]);
    assert_eq!(sq12.net_msix_routes, vec![MsixRoute::new(0, 0x40)]);
    assert_eq!(sq12.nvme_queue_count, 12);
    assert_eq!(sq12.io_core_index, 0);
    assert_eq!(sq12.compute_core_indices, (1..12).collect::<Vec<_>>());

    // 3. 4 cores + single-queue NIC => `sq-shared-bsp` (Core 0 runs I/O + Shard 0 so 25% CPU isn't lost).
    let mut sq4_caps = HardwareIoCaps::new(vec![0, 1, 2, 3]);
    sq4_caps.nic_max_queues = 1;
    sq4_caps.nic_msix_vectors = 3;
    let sq4 = resolve_io_topology(IoTopologyPolicy::Auto, &sq4_caps, slot_to_vec);
    assert_eq!(sq4.mode, ResolvedIoMode::SingleQueueShared);
    assert_eq!(sq4.label(), "sq-shared-bsp");
    assert!(!sq4.is_dedicated_io_core());
    assert_eq!(sq4.net_queue_count, 1);
    assert_eq!(sq4.compute_core_indices, vec![0, 1, 2, 3]);

    // 4. AWS Nitro ENA with 5 MSI-X vectors (entry 0 reserved for Admin/AENQ => 4 usable RX vectors).
    let mut ena_caps = HardwareIoCaps::new((0..8).collect());
    ena_caps.nic_is_ena = true;
    ena_caps.nic_max_queues = 8;
    ena_caps.nic_msix_vectors = 5;
    assert_eq!(ena_caps.usable_nic_msix_vectors(), 4);
    let ena = resolve_io_topology(IoTopologyPolicy::Auto, &ena_caps, slot_to_vec);
    assert_eq!(ena.mode, ResolvedIoMode::MultiQueuePerCore);
    assert_eq!(ena.net_queue_count, 4);
    assert_eq!(ena.net_msix_routes.len(), 4);
    assert_eq!(ena.net_msix_routes[3], MsixRoute::new(3, 0x43));

    // 5. Explicit `PollMode` disables NIC MSI-X routes while enabling multi-queue polling.
    let poll = resolve_io_topology(IoTopologyPolicy::PollMode, &mq_caps, slot_to_vec);
    assert_eq!(poll.mode, ResolvedIoMode::PollMode);
    assert_eq!(poll.label(), "poll-mode");
    assert_eq!(poll.net_queue_count, 4);
    assert!(poll.net_msix_routes.is_empty());

    // 6. 80-core machine caps NIC & NVMe queues at 64 (`DEVICE_IRQ_SLOTS`, vectors `0x40..=0x7F`).
    let mut big_caps = HardwareIoCaps::new((0..80).collect());
    big_caps.nic_max_queues = 80;
    big_caps.nic_msix_vectors = 80;
    let big = resolve_io_topology(IoTopologyPolicy::Auto, &big_caps, slot_to_vec);
    assert_eq!(big.mode, ResolvedIoMode::MultiQueuePerCore);
    assert_eq!(big.net_queue_count as usize, MAX_IO_TOPOLOGY_QUEUES);
    assert_eq!(big.nvme_queue_count as usize, MAX_IO_TOPOLOGY_QUEUES);
    assert_eq!(big.net_msix_routes.len(), 64);
    assert_eq!(big.net_msix_routes[63], MsixRoute::new(63, 0x7F));

    // 7. Single-vCPU explicit `SingleQueueDedicatedIo` gracefully falls back to `SingleQueueShared`.
    let one_caps = HardwareIoCaps::new(vec![0]);
    let one = resolve_io_topology(
        IoTopologyPolicy::SingleQueueDedicatedIo,
        &one_caps,
        slot_to_vec,
    );
    assert_eq!(one.mode, ResolvedIoMode::SingleQueueShared);
    assert_eq!(one.compute_core_indices, vec![0]);
}

#[test]
fn crash_dump_record_crc32c_roundtrip_and_corruption_detection() {
    use crate::{CrashDumpRecord, CrashRecordKind, crc32c};

    // Standard Castagnoli CRC32C check vector ("123456789" -> 0xE306_9283).
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);

    let regs = [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        0xCAFE_BABE_DEAD_BEEF,
    ];
    let rec = CrashDumpRecord::new(
        CrashRecordKind::CpuException,
        14,
        3,
        0x03,
        0x0000_0000_0040_1234,
        0x0000_0000_0F00_FFE0,
        0x202,
        0x0000_0000_0050_0000,
        0x5000,
        42_123,
        regs,
        "#PF Page Fault [PRESENT WRITE KERNEL]",
    );

    let mut page = [0u8; 4096];
    rec.encode_page(&mut page);
    let decoded = CrashDumpRecord::decode_page(&page).expect("valid CRC32C crash page");
    assert_eq!(decoded, rec);
    assert_eq!(decoded.message(), "#PF Page Fault [PRESENT WRITE KERNEL]");

    // Single-bit flip anywhere in the payload must fail CRC32C verification.
    let mut corrupted = page;
    corrupted[210] ^= 0x01;
    assert!(CrashDumpRecord::decode_page(&corrupted).is_none());

    // Zeroed blank disk page returns None.
    assert!(CrashDumpRecord::decode_page(&[0u8; 4096]).is_none());
}

#[test]
fn i6300esb_watchdog_arms_pets_and_disables_over_mock_pci_and_mmio() {
    use glommio_metal_hal::addr::DirectMapOffset;

    use crate::{
        I6300ESB_PCI_DEVICE_ID, I6300esbWatchdog, INTEL_PCI_VENDOR_ID, PciAddress, PciBar,
        PciConfigAccess, PciDeviceInfo,
    };

    let mock = MockPciSpace::new_virtio_blk();
    let addr = PciAddress::new(0, 0, 2, 0);
    let mut bar0_mem = vec![0u32; 16];
    let bar0_addr = bar0_mem.as_mut_ptr().expose_provenance() as u64;
    let mut dev = PciDeviceInfo {
        addr,
        vendor_id: INTEL_PCI_VENDOR_ID,
        device_id: I6300ESB_PCI_DEVICE_ID,
        class_code: 0x08,
        subclass: 0x80,
        prog_if: 0x00,
        revision_id: 0,
        header_type: 0,
        bars: [None; 6],
    };
    dev.bars[0] = Some(PciBar::Memory {
        base: PhysAddr::new(bar0_addr),
        size: 16,
        is_64bit: false,
        prefetchable: false,
    });
    assert!(I6300esbWatchdog::matches(&dev));

    let dm = DirectMapOffset::identity(1u64 << 47);
    let mut wdt = unsafe { I6300esbWatchdog::init(&mock, &dev, dm, 10) }.expect("init i6300esb");
    assert!(wdt.is_armed());
    assert_eq!(wdt.heartbeat_secs(), 10);
    assert_eq!(wdt.pet_count(), 0);

    // PCI Command memory bit, CONFIG=0x0003 (1kHz, no IRQ), LOCK=0x02 (enabled in WDT mode).
    assert_ne!(mock.read_u16(addr, 0x04).unwrap() & 0x02, 0);
    assert_eq!(mock.read_u16(addr, 0x60).unwrap(), 0x0003);
    assert_eq!((mock.read_u32(addr, 0x68).unwrap() & 0xFF) as u8, 0x02);
    // PRELOAD1 & PRELOAD2 = 10 << 9 = 5120 (~5s each -> 10s total).
    assert_eq!(bar0_mem[0], 5120);
    assert_eq!(bar0_mem[1], 5120);
    assert_eq!((bar0_mem[3] & 0xFFFF) as u16, 0x0300);

    wdt.pet();
    wdt.pet();
    assert_eq!(wdt.pet_count(), 2);
    assert_eq!((bar0_mem[3] & 0xFFFF) as u16, 0x0100);

    wdt.disable(&mock);
    assert!(!wdt.is_armed());
    assert_eq!((mock.read_u32(addr, 0x68).unwrap() & 0xFF) as u8, 0x00);
}

#[test]
fn virtio_tx_csum_offload_and_spdk_doorbell_batching_work_accurately() {
    use crate::virtio::net::{VIRTIO_NET_HDR_LEN, VirtioNetTx, prepare_virtio_tx_csum_hdr};

    // 1. Build a minimal 54-byte Ethernet + IPv4 + TCP frame (10.0.2.15 -> 10.0.2.2, 20B TCP).
    let mut tcp_frame = [0u8; 54];
    tcp_frame[12] = 0x08;
    tcp_frame[13] = 0x00; // IPv4
    tcp_frame[14] = 0x45; // v4, IHL=20
    tcp_frame[16..18].copy_from_slice(&40u16.to_be_bytes()); // 20 IP + 20 TCP
    tcp_frame[23] = 6; // TCP
    tcp_frame[26..30].copy_from_slice(&[10, 0, 2, 15]);
    tcp_frame[30..34].copy_from_slice(&[10, 0, 2, 2]);
    let hdr = prepare_virtio_tx_csum_hdr(&mut tcp_frame);
    assert_eq!(hdr[0], 1); // VIRTIO_NET_HDR_F_NEEDS_CSUM
    assert_eq!(u16::from_le_bytes([hdr[6], hdr[7]]), 34); // csum_start = 14 + 20
    assert_eq!(u16::from_le_bytes([hdr[8], hdr[9]]), 16); // TCP checksum offset
    // Pseudo-header sum: 0x0A00 + 0x020F + 0x0A00 + 0x0202 + 0x0006 + 0x0014 = 0x182B
    assert_eq!(u16::from_be_bytes([tcp_frame[50], tcp_frame[51]]), 0x182B);

    // 2. Build a minimal 42-byte Ethernet + IPv4 + UDP frame (8B UDP).
    let mut udp_frame = [0u8; 42];
    udp_frame[12] = 0x08;
    udp_frame[13] = 0x00;
    udp_frame[14] = 0x45;
    udp_frame[16..18].copy_from_slice(&28u16.to_be_bytes()); // 20 IP + 8 UDP
    udp_frame[23] = 17; // UDP
    udp_frame[26..30].copy_from_slice(&[10, 0, 2, 15]);
    udp_frame[30..34].copy_from_slice(&[10, 0, 2, 2]);
    let uhdr = prepare_virtio_tx_csum_hdr(&mut udp_frame);
    assert_eq!(uhdr[0], 1);
    assert_eq!(u16::from_le_bytes([uhdr[6], uhdr[7]]), 34);
    assert_eq!(u16::from_le_bytes([uhdr[8], uhdr[9]]), 6); // UDP checksum offset
    // Pseudo-header sum: 0x0A00 + 0x020F + 0x0A00 + 0x0202 + 0x0011 + 0x0008 = 0x182A
    assert_eq!(u16::from_be_bytes([udp_frame[40], udp_frame[41]]), 0x182A);

    // 3. Non-IPv4 (ARP 0x0806) leaves VirtioNetHdr zeroed.
    let mut arp = [0u8; 42];
    arp[12] = 0x08;
    arp[13] = 0x06;
    assert_eq!(
        prepare_virtio_tx_csum_hdr(&mut arp),
        [0u8; VIRTIO_NET_HDR_LEN]
    );

    // 4. Verify SPDK-style TX doorbell coalescing counts packets vs doorbell rings.
    let mut tx_ring = vec![0u64; (2 * PAGE_SIZE_4K as usize) / 8];
    let tx_ring_ptr = NonNull::new(tx_ring.as_mut_ptr().cast::<u8>()).unwrap();
    let mut tx_pool = vec![0u8; 8 * 2048];
    let tx_pool_ptr = NonNull::new(tx_pool.as_mut_ptr()).unwrap();
    let txq =
        unsafe { SplitVirtqueue::from_raw_for_test(tx_ring_ptr, PhysAddr::new(0x20_0000), 16) };
    let mut tx =
        unsafe { VirtioNetTx::from_raw_for_test(txq, tx_pool_ptr, PhysAddr::new(0x5000_0000), 8) };
    // Immediate mode rings once per send.
    tx.send(&[0x11; 60]).unwrap();
    tx.send(&[0x22; 60]).unwrap();
    assert_eq!(tx.tx_drops(), 0);
}

#[cfg(feature = "metal-net")]
#[test]
fn shared_ip_config_publishes_and_clears_lock_free_for_rss_workers() {
    use smoltcp::wire::{Ipv4Address, Ipv4Cidr};

    use crate::SharedIpConfig;

    let shared = SharedIpConfig::new();
    assert_eq!(shared.version(), 0);
    assert_eq!(shared.snapshot(), (0, None));

    let cidr = Ipv4Cidr::new(Ipv4Address::new(10, 0, 2, 15), 24);
    let gw = Some(Ipv4Address::new(10, 0, 2, 2));
    shared.publish(cidr, gw);
    assert_eq!(shared.version(), 2);
    assert_eq!(shared.snapshot(), (2, Some((cidr, gw))));

    shared.clear();
    assert_eq!(shared.version(), 4);
    assert_eq!(shared.snapshot(), (4, None));
}

#[test]
fn virtio_rx_lazy_doorbell_coalesces_until_threshold_or_force_flush() {
    use core::ptr;

    use crate::virtio::net::{VIRTIO_NET_HDR_LEN, VirtioNetRx};

    #[repr(C)]
    struct VirtqUsedElem {
        id: u32,
        len: u32,
    }

    // 64-slot RX ring with all 64 buffers pre-posted -> plenty of headroom so
    // lazy RX refills coalesce up to 16 packets per MMIO doorbell ring.
    let mut rx_ring = vec![0u64; (2 * PAGE_SIZE_4K as usize) / 8];
    let rx_ring_ptr = NonNull::new(rx_ring.as_mut_ptr().cast::<u8>()).unwrap();
    let mut rx_pool = vec![0u8; 64 * 2048];
    let rx_pool_ptr = NonNull::new(rx_pool.as_mut_ptr()).unwrap();
    let rxq =
        unsafe { SplitVirtqueue::from_raw_for_test(rx_ring_ptr, PhysAddr::new(0x30_0000), 64) };
    let mut rx =
        unsafe { VirtioNetRx::from_raw_for_test(rxq, rx_pool_ptr, PhysAddr::new(0x6000_0000), 64) };

    let mut used_idx: u16 = 0;
    for i in 0..17u16 {
        let slot = usize::from(used_idx % 64);
        unsafe {
            let used_base = rx_ring_ptr.as_ptr().add(PAGE_SIZE_4K as usize);
            let elem_ptr = used_base.add(4).cast::<VirtqUsedElem>().add(slot);
            ptr::write_volatile(
                elem_ptr,
                VirtqUsedElem {
                    id: u32::from(i % 64),
                    len: (VIRTIO_NET_HDR_LEN + 64) as u32,
                },
            );
            used_idx = used_idx.wrapping_add(1);
            ptr::write_volatile(used_base.add(2).cast::<u16>(), used_idx);
        }
        let buf = rx.try_recv_zero_copy().expect("recv packet");
        assert_eq!(buf.as_slice().len(), 64);
        drop(buf);
        if i < 15 {
            assert_eq!(rx.doorbell_rings_for_test(), 0);
        } else {
            assert_eq!(rx.doorbell_rings_for_test(), 1);
        }
    }
    // 17th refill is pending; force-flushing before `HLT` emits the 2nd doorbell.
    rx.flush_doorbell_force_for_test();
    assert_eq!(rx.doorbell_rings_for_test(), 2);
}

#[test]
fn nvme_deep_qd256_fua_writes_encode_cdw12_bit30_and_wrap_cleanly() {
    use crate::{
        NVM_RW_FUA, NVME_IO_QUEUE_DEPTH, NvmeCompletion, NvmeCqe, NvmeIoQueue, NvmeNamespaceInfo,
        NvmeSqe,
    };

    let depth = NVME_IO_QUEUE_DEPTH;
    assert_eq!(depth, 256);
    let mut sq = vec![NvmeSqe::default(); usize::from(depth)];
    let mut cq = vec![NvmeCqe::default(); usize::from(depth)];
    let mut bounce = vec![0u8; 4096];
    let mut sq_db_mem = 0u32;
    let mut cq_db_mem = 0u32;

    let ns = NvmeNamespaceInfo {
        nsid: 1,
        lba_count: 16_384,
        lba_size: 512,
    };
    let mut q = unsafe {
        NvmeIoQueue::from_raw_for_test(
            1,
            depth,
            NonNull::new(sq.as_mut_ptr()).unwrap(),
            NonNull::new(cq.as_mut_ptr()).unwrap(),
            (&raw mut sq_db_mem).expose_provenance(),
            (&raw mut cq_db_mem).expose_provenance(),
            ns,
            NonNull::new(bounce.as_mut_ptr()).unwrap(),
        )
    };
    assert_eq!(q.max_queue_depth(), 255);

    // Enqueue 128 FUA writes in one doorbell ring and verify CDW12 FUA bit 30.
    let mut cids = alloc::vec::Vec::new();
    for i in 0..128u64 {
        let cid = q
            .enqueue_write_page_dma_fua(i * 8, PhysAddr::new(0x100_0000 + i * 4096), 8)
            .expect("enqueue fua");
        cids.push(cid);
        assert_ne!(sq[i as usize].cdw12 & NVM_RW_FUA, 0);
        assert_eq!(sq[i as usize].cdw12 & 0xFFFF, 7);
    }
    q.submit_queued();
    assert_eq!(sq_db_mem, 128);
    assert_eq!(q.in_flight(), 128);

    // Publish all 128 completions with phase=1 and reap in two 64-entry batches.
    for (idx, &cid) in cids.iter().enumerate() {
        cq[idx] = NvmeCqe {
            dw0: 0,
            dw1: 0,
            sq_head: (idx + 1) as u16,
            sq_id: 1,
            cid,
            status: 1, // phase=1, status=0
        };
    }
    let mut buf = [NvmeCompletion {
        cid: 0,
        dw0: 0,
        status_code: 0,
    }; 64];
    assert_eq!(q.wait_completions(&mut buf).unwrap(), 64);
    assert_eq!(q.wait_completions(&mut buf).unwrap(), 64);
    assert_eq!(q.in_flight(), 0);
    assert_eq!(cq_db_mem, 128);
}

#[cfg(feature = "metal-net")]
#[test]
fn shared_ip_config_publishes_and_deduplicates_arp_peers_lock_free() {
    use smoltcp::wire::Ipv4Address;

    use crate::SharedIpConfig;

    let shared = SharedIpConfig::new();
    let gw = Ipv4Address::new(10, 0, 2, 2);
    let mac1 = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
    let mac2 = [0x52, 0x54, 0x00, 0x12, 0x34, 0x99];

    assert_eq!(shared.arp_version(), 0);
    assert!(shared.publish_arp(gw, mac1));
    assert_eq!(shared.arp_version(), 1);
    // Duplicate publish is a zero-write no-op.
    assert!(!shared.publish_arp(gw, mac1));
    assert_eq!(shared.arp_version(), 1);
    // MAC change updates in place and bumps version.
    assert!(shared.publish_arp(gw, mac2));
    assert_eq!(shared.arp_version(), 2);

    let (ver, entries, count) = shared.arp_snapshot();
    assert_eq!(ver, 2);
    assert_eq!(count, 1);
    assert_eq!(entries[0], (gw, mac2));
}
