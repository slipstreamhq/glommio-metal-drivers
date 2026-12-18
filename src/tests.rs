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
