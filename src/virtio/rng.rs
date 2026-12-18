//! VirtIO 1.x Entropy Source driver (`virtio-rng`).

use core::ptr::{self, NonNull};

use glommio_metal_hal::{
    addr::{DirectMapOffset, PAGE_SIZE_4K, PhysAddr},
    slab::PageProvider,
};

use crate::{
    pci::{PciConfigAccess, PciDeviceInfo, VIRTIO_PCI_VENDOR_ID},
    virtio::{
        VirtioError, VirtioPciTransport,
        queue::{DescBuf, SplitVirtqueue},
    },
};

/// PCI device ID for modern VirtIO 1.0+ entropy device.
pub const VIRTIO_RNG_DEVICE_ID_MODERN: u16 = 0x1044;
/// PCI device ID for transitional VirtIO entropy device.
pub const VIRTIO_RNG_DEVICE_ID_TRANSITIONAL: u16 = 0x1005;

/// Pure-Rust VirtIO 1.x hardware entropy source (`virtio-rng`).
#[derive(Debug)]
pub struct VirtioRng {
    queue: SplitVirtqueue,
    buf_virt: NonNull<u8>,
    buf_phys: PhysAddr,
}

impl VirtioRng {
    /// Returns `true` if `dev` is a VirtIO RNG PCI device (modern or transitional).
    #[inline]
    pub const fn matches(dev: &PciDeviceInfo) -> bool {
        dev.vendor_id == VIRTIO_PCI_VENDOR_ID
            && (dev.device_id == VIRTIO_RNG_DEVICE_ID_MODERN
                || dev.device_id == VIRTIO_RNG_DEVICE_ID_TRANSITIONAL)
    }

    /// Initializes a [`VirtioRng`] device on `dev` using DMA pages from `pages`.
    ///
    /// # Safety
    ///
    /// `dev`'s memory BARs must be mapped writable as uncacheable MMIO via
    /// `direct_map`.
    pub unsafe fn init<A: PciConfigAccess, P: PageProvider>(
        access: &A,
        dev: &PciDeviceInfo,
        direct_map: DirectMapOffset,
        pages: &mut P,
    ) -> Result<Self, VirtioError> {
        if !Self::matches(dev) {
            return Err(VirtioError::NotModernVirtio);
        }
        // SAFETY: Caller guarantees mapped MMIO BARs.
        let transport = unsafe { VirtioPciTransport::from_pci(access, dev, direct_map)? };
        let _ = transport.begin_init(0)?;
        let queue = SplitVirtqueue::new(&transport, 0, pages)?;
        let (buf_virt, buf_phys) = pages.alloc_pages(1).ok_or(VirtioError::OutOfMemory)?;
        // SAFETY: Freshly allocated exclusive 4 KiB page.
        unsafe {
            ptr::write_bytes(buf_virt.as_ptr(), 0, PAGE_SIZE_4K as usize);
        }
        transport.finish_init();
        Ok(Self {
            queue,
            buf_virt,
            buf_phys,
        })
    }

    /// Fills `dest` with cryptographically strong random bytes from the host
    /// hypervisor/hardware entropy source.
    pub fn fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), VirtioError> {
        let mut offset = 0usize;
        while offset < dest.len() {
            let want = (dest.len() - offset).min(PAGE_SIZE_4K as usize);
            let _head = self.queue.push_chain(&[DescBuf {
                phys: self.buf_phys,
                len: want as u32,
                device_writable: true,
            }])?;
            self.queue.notify();

            let written = loop {
                if let Some((_, len)) = self.queue.pop_used() {
                    break (len as usize).min(want);
                }
                core::hint::spin_loop();
            };

            if written == 0 {
                return Err(VirtioError::IoError(0));
            }
            // SAFETY: Device filled `written` bytes in `buf_virt` before Acquire fence.
            unsafe {
                ptr::copy_nonoverlapping(
                    self.buf_virt.as_ptr(),
                    dest.as_mut_ptr().add(offset),
                    written,
                );
            }
            offset += written;
        }
        Ok(())
    }
}
