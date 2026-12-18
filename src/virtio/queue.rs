//! VirtIO 1.2 split virtqueue implementation over DMA-allocated physical pages.

use alloc::vec::Vec;
use core::{
    ptr::{self, NonNull},
    sync::atomic::{Ordering, fence},
};

use glommio_metal_hal::{
    addr::{PAGE_SIZE_4K, PhysAddr},
    slab::PageProvider,
};

use crate::virtio::{VirtioError, VirtioPciTransport};

/// Maximum queue depth supported by our 2-page split virtqueue layout (`128`
/// descriptors: `desc` = 2048 B + `avail` = 262 B in page 0; `used` = 1030 B in
/// page 1).
pub const MAX_QUEUE_SIZE: u16 = 128;

/// Descriptor flag: buffer continues via `next` field.
pub const VRING_DESC_F_NEXT: u16 = 1;
/// Descriptor flag: device writes to buffer (otherwise device reads).
pub const VRING_DESC_F_WRITE: u16 = 2;

/// Single 16-byte split virtqueue descriptor (VirtIO 1.2 Section 2.7.5).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct VirtqDesc {
    /// Physical address of the DMA buffer.
    pub addr: u64,
    /// Length in bytes.
    pub len: u32,
    /// Descriptor flags (`VRING_DESC_F_NEXT`, `VRING_DESC_F_WRITE`).
    pub flags: u16,
    /// Next descriptor index if `VRING_DESC_F_NEXT` is set.
    pub next: u16,
}

/// Used ring element written by the device (VirtIO 1.2 Section 2.7.8).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct VirtqUsedElem {
    /// Index of the head descriptor of the completed chain.
    pub id: u32,
    /// Total bytes written by the device into writable descriptors.
    pub len: u32,
}

/// Input descriptor specification passed to [`SplitVirtqueue::push_chain`].
#[derive(Debug, Clone, Copy)]
pub struct DescBuf {
    /// Physical DMA address.
    pub phys: PhysAddr,
    /// Byte length.
    pub len: u32,
    /// `true` if the device writes to this buffer; `false` if device reads it.
    pub device_writable: bool,
}

/// Byte offset of `VirtqAvail` inside page 0 (`128 * 16 = 2048`).
const AVAIL_OFFSET_IN_RING: usize = (MAX_QUEUE_SIZE as usize) * core::mem::size_of::<VirtqDesc>();
/// Byte offset of `VirtqUsed` (`4096`, start of page 1).
const USED_OFFSET_IN_RING: usize = PAGE_SIZE_4K as usize;

/// DMA-backed VirtIO 1.2 split virtqueue.
#[derive(Debug)]
pub struct SplitVirtqueue {
    queue_idx: u16,
    size: u16,
    ring_virt: NonNull<u8>,
    ring_phys: PhysAddr,
    doorbell_virt: usize,
    free_stack: Vec<u16>,
    avail_idx: u16,
    last_used_idx: u16,
}

impl SplitVirtqueue {
    /// Allocates 2 contiguous 4 KiB DMA pages from `pages`, configures
    /// `queue_idx` on `transport`, and enables the virtqueue (poll mode).
    pub fn new<P: PageProvider>(
        transport: &VirtioPciTransport,
        queue_idx: u16,
        pages: &mut P,
    ) -> Result<Self, VirtioError> {
        Self::new_with_msix(transport, queue_idx, pages, None)
    }

    /// Allocates 2 contiguous 4 KiB DMA pages from `pages`, optionally binds
    /// `queue_idx` to MSI-X table entry `msix_entry`, and enables the virtqueue.
    ///
    /// Interrupts start suppressed (`VRING_AVAIL_F_NO_INTERRUPT = 1`) so NAPI
    /// callers can enable them on demand via [`Self::enable_interrupts`] right
    /// before parking.
    pub fn new_with_msix<P: PageProvider>(
        transport: &VirtioPciTransport,
        queue_idx: u16,
        pages: &mut P,
        msix_entry: Option<u16>,
    ) -> Result<Self, VirtioError> {
        let dev_max = transport.max_queue_size(queue_idx);
        if dev_max == 0 {
            return Err(VirtioError::QueueUnavailable);
        }
        let chosen = dev_max.min(MAX_QUEUE_SIZE);
        let (ring_virt, ring_phys) = pages.alloc_pages(2).ok_or(VirtioError::OutOfMemory)?;
        // SAFETY: `alloc_pages(2)` returned 8192 exclusively owned writable bytes.
        unsafe {
            ptr::write_bytes(ring_virt.as_ptr(), 0, 2 * (PAGE_SIZE_4K as usize));
        }

        let desc_phys = ring_phys;
        let avail_phys = PhysAddr::new(ring_phys.as_u64() + AVAIL_OFFSET_IN_RING as u64);
        let used_phys = PhysAddr::new(ring_phys.as_u64() + USED_OFFSET_IN_RING as u64);

        let (actual_size, doorbell_virt) = transport.setup_queue_with_msix(
            queue_idx, chosen, desc_phys, avail_phys, used_phys, msix_entry,
        )?;
        debug_assert_eq!(actual_size, chosen);

        // Start with interrupts suppressed (`VRING_AVAIL_F_NO_INTERRUPT = 1`)
        // until the driver explicitly arms interrupts before parking.
        let avail_flags_ptr =
            // SAFETY: `AVAIL_OFFSET_IN_RING` is within the 8 KiB ring allocation.
            unsafe { ring_virt.as_ptr().add(AVAIL_OFFSET_IN_RING).cast::<u16>() };
        // SAFETY: Exclusive owner of avail ring before any descriptors are published.
        unsafe {
            ptr::write_volatile(avail_flags_ptr, 1u16);
        }

        let mut free_stack = Vec::with_capacity(usize::from(chosen));
        for i in (0..chosen).rev() {
            free_stack.push(i);
        }

        Ok(Self {
            queue_idx,
            size: chosen,
            ring_virt,
            ring_phys,
            doorbell_virt,
            free_stack,
            avail_idx: 0,
            last_used_idx: 0,
        })
    }

    /// Creates a [`SplitVirtqueue`] over a caller-provided 8 KiB buffer for
    /// host unit testing (no MMIO doorbell writes when `doorbell_virt == 0`).
    #[cfg(test)]
    pub(crate) unsafe fn from_raw_for_test(
        ring_virt: NonNull<u8>,
        ring_phys: PhysAddr,
        size: u16,
    ) -> Self {
        let mut free_stack = Vec::with_capacity(usize::from(size));
        for i in (0..size).rev() {
            free_stack.push(i);
        }
        Self {
            queue_idx: 0,
            size,
            ring_virt,
            ring_phys,
            doorbell_virt: 0,
            free_stack,
            avail_idx: 0,
            last_used_idx: 0,
        }
    }

    /// Number of descriptor slots in this virtqueue.
    #[inline]
    pub const fn size(&self) -> u16 {
        self.size
    }

    /// Number of currently free descriptor slots.
    #[inline]
    pub fn free_count(&self) -> usize {
        self.free_stack.len()
    }

    /// Physical base address of the 2-page ring allocation.
    #[inline]
    pub const fn ring_phys(&self) -> PhysAddr {
        self.ring_phys
    }

    /// Returns `true` if the device has published at least one unconsumed
    /// completion in the used ring.
    #[inline]
    pub fn has_used(&self) -> bool {
        // SAFETY: `used.idx` is written by the device and read volatile here.
        let device_used_idx = unsafe { ptr::read_volatile(self.used_idx_ptr()) };
        device_used_idx != self.last_used_idx
    }

    /// Enables device interrupt notifications for this queue by clearing
    /// `VRING_AVAIL_F_NO_INTERRUPT` and issuing a `SeqCst` memory fence so a
    /// subsequent [`Self::has_used`] check cannot be reordered before the store.
    #[inline]
    pub fn enable_interrupts(&self) {
        // SAFETY: `AVAIL_OFFSET_IN_RING` holds `avail.flags` inside the 8 KiB ring.
        let flags_ptr = unsafe {
            self.ring_virt
                .as_ptr()
                .add(AVAIL_OFFSET_IN_RING)
                .cast::<u16>()
        };
        // SAFETY: Driver owns `avail.flags`.
        unsafe {
            ptr::write_volatile(flags_ptr, 0u16);
        }
        fence(Ordering::SeqCst);
    }

    /// Suppresses device interrupt notifications (`VRING_AVAIL_F_NO_INTERRUPT = 1`)
    /// during NAPI poll bursts.
    #[inline]
    pub fn disable_interrupts(&self) {
        // SAFETY: `AVAIL_OFFSET_IN_RING` holds `avail.flags` inside the 8 KiB ring.
        let flags_ptr = unsafe {
            self.ring_virt
                .as_ptr()
                .add(AVAIL_OFFSET_IN_RING)
                .cast::<u16>()
        };
        // SAFETY: Driver owns `avail.flags`.
        unsafe {
            ptr::write_volatile(flags_ptr, 1u16);
        }
        fence(Ordering::Release);
    }

    #[inline]
    fn desc_ptr(&self, idx: u16) -> *mut VirtqDesc {
        // SAFETY: `idx < self.size <= MAX_QUEUE_SIZE`, within page 0.
        unsafe {
            self.ring_virt
                .as_ptr()
                .cast::<VirtqDesc>()
                .add(usize::from(idx))
        }
    }

    #[inline]
    fn avail_idx_ptr(&self) -> *mut u16 {
        // SAFETY: `avail.idx` sits at `AVAIL_OFFSET_IN_RING + 2`.
        unsafe {
            self.ring_virt
                .as_ptr()
                .add(AVAIL_OFFSET_IN_RING + 2)
                .cast::<u16>()
        }
    }

    #[inline]
    fn avail_ring_entry(&self, slot: u16) -> *mut u16 {
        // SAFETY: `avail.ring[slot]` sits at `AVAIL_OFFSET_IN_RING + 4 + 2 * slot`.
        unsafe {
            self.ring_virt
                .as_ptr()
                .add(AVAIL_OFFSET_IN_RING + 4)
                .cast::<u16>()
                .add(usize::from(slot))
        }
    }

    #[inline]
    fn used_idx_ptr(&self) -> *const u16 {
        // SAFETY: `used.idx` sits at `USED_OFFSET_IN_RING + 2`.
        unsafe {
            self.ring_virt
                .as_ptr()
                .add(USED_OFFSET_IN_RING + 2)
                .cast::<u16>()
        }
    }

    #[inline]
    fn used_ring_entry(&self, slot: u16) -> *const VirtqUsedElem {
        // SAFETY: `used.ring[slot]` sits at `USED_OFFSET_IN_RING + 4 + 8 * slot`.
        unsafe {
            self.ring_virt
                .as_ptr()
                .add(USED_OFFSET_IN_RING + 4)
                .cast::<VirtqUsedElem>()
                .add(usize::from(slot))
        }
    }

    /// Pushes a chained request of descriptors into the available ring and
    /// returns the head descriptor index (token).
    ///
    /// Call [`Self::notify`] afterward (or batch multiple `push_chain` calls
    /// before ringing the doorbell once).
    pub fn push_chain(&mut self, bufs: &[DescBuf]) -> Result<u16, VirtioError> {
        if bufs.is_empty() {
            return Err(VirtioError::InvalidRequest);
        }
        if self.free_stack.len() < bufs.len() {
            return Err(VirtioError::QueueFull);
        }

        let mut indices = [0u16; 8];
        if bufs.len() > indices.len() {
            return Err(VirtioError::InvalidRequest);
        }
        for slot in indices.iter_mut().take(bufs.len()) {
            *slot = self.free_stack.pop().expect("checked length above");
        }

        for (i, buf) in bufs.iter().enumerate() {
            let desc_idx = indices[i];
            let has_next = i + 1 < bufs.len();
            let mut flags = 0u16;
            if has_next {
                flags |= VRING_DESC_F_NEXT;
            }
            if buf.device_writable {
                flags |= VRING_DESC_F_WRITE;
            }
            let desc = VirtqDesc {
                addr: buf.phys.as_u64(),
                len: buf.len,
                flags,
                next: if has_next { indices[i + 1] } else { 0 },
            };
            // SAFETY: `desc_idx` was popped exclusively from `free_stack`.
            unsafe {
                ptr::write_volatile(self.desc_ptr(desc_idx), desc);
            }
        }

        let head = indices[0];
        let avail_slot = self.avail_idx % self.size;
        // SAFETY: Driver owns `avail.ring[avail_slot]` before advancing `avail.idx`.
        unsafe {
            ptr::write_volatile(self.avail_ring_entry(avail_slot), head);
        }
        // Release fence guarantees all descriptor and buffer writes are visible
        // to the DMA device before `avail.idx` advances.
        fence(Ordering::Release);
        self.avail_idx = self.avail_idx.wrapping_add(1);
        // SAFETY: Driver owns `avail.idx`.
        unsafe {
            ptr::write_volatile(self.avail_idx_ptr(), self.avail_idx);
        }
        Ok(head)
    }

    /// Rings the VirtIO MMIO queue doorbell to alert the device of newly
    /// published available descriptors.
    #[inline]
    pub fn notify(&self) {
        if self.doorbell_virt != 0 {
            // Ensure `avail.idx` store is globally visible before MMIO doorbell write.
            fence(Ordering::SeqCst);
            let p = ptr::with_exposed_provenance_mut::<u16>(self.doorbell_virt);
            // SAFETY: Valid mapped VirtIO notify doorbell MMIO address.
            unsafe {
                ptr::write_volatile(p, self.queue_idx);
            }
        }
    }

    /// Polls the used ring for one completed descriptor chain, recycling all
    /// descriptors in the chain back to `free_stack` and returning `(head_id, bytes_written)`.
    pub fn pop_used(&mut self) -> Option<(u16, u32)> {
        // SAFETY: `used.idx` is written by the device and read volatile here.
        let device_used_idx = unsafe { ptr::read_volatile(self.used_idx_ptr()) };
        if device_used_idx == self.last_used_idx {
            return None;
        }
        // Acquire fence pairs with the device's publication of `used.idx`,
        // ensuring DMA buffer writes are visible before the CPU reads them.
        fence(Ordering::Acquire);

        let slot = self.last_used_idx % self.size;
        // SAFETY: `slot` was published by the device prior to advancing `used.idx`.
        let elem = unsafe { ptr::read_volatile(self.used_ring_entry(slot)) };
        self.last_used_idx = self.last_used_idx.wrapping_add(1);

        let head = elem.id as u16;
        // Recycle the entire descriptor chain back to `free_stack`.
        let mut cur = head;
        let mut steps = 0u16;
        while steps < self.size {
            steps += 1;
            // SAFETY: Completed descriptor chain belongs back to driver now.
            let desc = unsafe { ptr::read_volatile(self.desc_ptr(cur)) };
            self.free_stack.push(cur);
            if (desc.flags & VRING_DESC_F_NEXT) != 0 {
                cur = desc.next;
            } else {
                break;
            }
        }
        Some((head, elem.len))
    }
}
