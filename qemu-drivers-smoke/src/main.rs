//! Live bare-metal QEMU + OVMF end-to-end integration test for `glommio-metal-drivers`.
//!
//! Exercises the entire pure-Rust bare-metal stack with zero Linux kernel:
//! - Layer 0: `glommio-metal-hal` + `glommio-metal-shardheap` (`#[global_allocator] ShardAlloc`)
//! - Layer 1: `glommio-metal-runtime` (`MetalExecutor` + PIT TSC + IDT + Local APIC)
//! - Layer 2: `glommio-metal-drivers` PCIe ECAM + `virtio-rng` + `virtio-blk` + `virtio-net`
//! - Layer 3: `journal-core` CRC32C WAL persisted to raw `virtio-blk` disk +
//!   `smoltcp` IPv4/TCP stack over `virtio-net`
//! - Layer 4: `actor-core` actor serving live `HTTP/1.1` requests from the Linux host

#![no_std]
#![no_main]

extern crate alloc;

use alloc::{format, rc::Rc, string::String, sync::Arc, vec};
use core::{fmt::Write as _, panic::PanicInfo, ptr, slice, time::Duration};

use actor_core::{
    Actor, ActorConfig, ActorContext, ActorIdGenerator, ExitReason, LocalRef, LocalReplyTo,
    MailboxConfig, NoCatchBoundary, NodeId, PollBoundary, RunnerHooks, RuntimeHandle, ShardId,
    local_mailbox, run_actor_with_handles,
};
use glommio_metal_drivers::{
    EcamRegion, MsixRoute, NvmeController, VirtioBlk, VirtioNet, VirtioNetTx, VirtioRng,
    VirtioRxBuffer,
};
use glommio_metal_hal::{
    acpi::{parse_madt, parse_mcfg, parse_root_sdt_entries, parse_rsdp, parse_sdt_header},
    addr::{DirectMapOffset, PAGE_SIZE_4K, PhysAddr},
    arch::x86_64::{
        COM1_PORT, Serial16550, cpuid_initial_apic_id, disable_interrupts, qemu_debug_exit, rdtsc,
        read_per_cpu_self_ptr, write_gs_base,
    },
    frame_alloc::PhysFrameAllocator,
    per_cpu::PerCpuBlock,
    slab::PageProvider,
    uefi_abi::{Handle, Status, SystemTable, parse_uefi_memory_map},
};
use glommio_metal_runtime::{
    MetalActorRuntime, MetalClock, MetalExecutor, MetalExecutorConfig,
    arch::x86_64_irq::{ApicHltIdle, calibrate_tsc, init_local_apic_timer, install_idt},
    device_irq_count, device_irq_vector, now, sleep, spawn_local, timeout, wait_for_device_irq,
    yield_now,
};
use glommio_metal_shardheap::{
    install as install_shardheap, install_clock as install_shardheap_clock, shardheap::ShardAlloc,
    with_frame_provider,
};
use journal_core::{
    DEFAULT_MAX_FRAME_BYTES, RecoveryMode, encode_event_frame, encode_segment_header, scan_segment,
};
use smoltcp::{
    iface::{Config as IfaceConfig, Interface, PollResult, SocketSet},
    phy::{self, Device, DeviceCapabilities, Medium},
    socket::tcp::{self, State as TcpState},
    time::Instant as SmolInstant,
    wire::{EthernetAddress, IpAddress, IpCidr, Ipv4Address},
};

#[global_allocator]
static GLOBAL_ALLOC: ShardAlloc = ShardAlloc::new();

const EXIT_SUCCESS_CODE: u32 = 0x10;
const EXIT_FAILURE_CODE: u32 = 0x11;
/// Exact sector count of the 4 MiB raw WAL scratch disk attached by `run-qemu-smoke.sh`.
const WAL_DISK_SECTORS: u64 = 8192;

static mut UEFI_MMAP_BUF: [u8; 32 * 1024] = [0u8; 32 * 1024];
static mut FRAME_BITMAP: [u64; 2048] = [0u64; 2048];
static BSP_PER_CPU: PerCpuBlock = PerCpuBlock::new(0, 0, 0);

struct SmokeRxToken<'a>(VirtioRxBuffer<'a>);
impl phy::RxToken for SmokeRxToken<'_> {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
        f(self.0.as_slice())
    }
}

struct SmokeTxToken<'a>(&'a mut VirtioNetTx);
impl phy::TxToken for SmokeTxToken<'_> {
    fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
        self.0.send_in_place(len, f)
    }
}

struct VirtioSmoltcp(VirtioNet);
impl VirtioSmoltcp {
    fn has_rx_pending(&self) -> bool {
        self.0.has_rx_pending()
    }
    fn arm_rx_irq(&self) {
        self.0.arm_rx_irq();
    }
    fn disarm_rx_irq(&self) {
        self.0.disarm_rx_irq();
    }
    fn tx_drops(&self) -> u64 {
        self.0.tx_drops()
    }
}
impl Device for VirtioSmoltcp {
    type RxToken<'a> = SmokeRxToken<'a>;
    type TxToken<'a> = SmokeTxToken<'a>;
    fn receive(&mut self, _: SmolInstant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        let (buf, tx) = self.0.receive_zero_copy()?;
        Some((SmokeRxToken(buf), SmokeTxToken(tx)))
    }
    fn transmit(&mut self, _: SmolInstant) -> Option<Self::TxToken<'_>> {
        self.0.transmit_handle().map(SmokeTxToken)
    }
    fn capabilities(&self) -> DeviceCapabilities {
        let mut c = DeviceCapabilities::default();
        c.medium = Medium::Ethernet;
        c.max_transmission_unit = 1514;
        c
    }
}

#[panic_handler]
fn panic(info: &PanicInfo<'_>) -> ! {
    let mut serial = Serial16550::new(COM1_PORT);
    // SAFETY: CPL 0 after UEFI handoff with COM1 initialized.
    unsafe {
        disable_interrupts();
        let _ = writeln!(serial, "GLOMMIO_METAL_DRIVERS_SMOKE_PANIC: {info}");
        qemu_debug_exit(EXIT_FAILURE_CODE);
    }
}

unsafe fn read_phys_slice<'a>(phys: PhysAddr, len: usize) -> &'a [u8] {
    let p = ptr::with_exposed_provenance::<u8>(phys.as_u64() as usize);
    // SAFETY: Caller guarantees `phys..phys+len` is valid identity-mapped memory.
    unsafe { slice::from_raw_parts(p, len) }
}

unsafe fn read_acpi_table<'a>(phys: PhysAddr) -> &'a [u8] {
    // SAFETY: Every ACPI SDT starts with a 36-byte header containing its total length.
    let hdr_bytes = unsafe { read_phys_slice(phys, 36) };
    let total_len =
        u32::from_le_bytes([hdr_bytes[4], hdr_bytes[5], hdr_bytes[6], hdr_bytes[7]]) as usize;
    // SAFETY: ACPI firmware guarantees the table spans `total_len` bytes.
    unsafe { read_phys_slice(phys, total_len) }
}

enum HttpActorMsg {
    Ping(LocalReplyTo<String>),
    Stop,
}

struct HttpCounterActor {
    hits: u64,
    wal_events: usize,
}

impl Actor for HttpCounterActor {
    type Msg = HttpActorMsg;
    type Error = core::convert::Infallible;

    async fn handle(
        &mut self,
        msg: Self::Msg,
        ctx: &mut ActorContext<Self>,
    ) -> Result<(), Self::Error> {
        match msg {
            HttpActorMsg::Ping(reply) => {
                self.hits += 1;
                let body = format!(
                    "glommio-metal actor pong (hits={}, wal_events={})\n",
                    self.hits, self.wal_events
                );
                let _ = reply.send(body);
                Ok(())
            }
            HttpActorMsg::Stop => {
                ctx.stop();
                Ok(())
            }
        }
    }
}

/// UEFI firmware entry point.
///
/// # Safety
/// Must only be invoked by UEFI firmware with valid `image_handle` and `system_table`.
#[unsafe(no_mangle)]
pub unsafe extern "efiapi" fn efi_main(
    image_handle: Handle,
    system_table: *const SystemTable,
) -> Status {
    let mut serial = Serial16550::new(COM1_PORT);
    // SAFETY: CPL 0 on x86_64.
    unsafe { serial.init() };
    let _ = writeln!(serial, "[drivers-smoke] entered efi_main");

    // SAFETY: Firmware passes valid `SystemTable` and `BootServices`.
    let st = unsafe { &*system_table };
    let bs = unsafe { &*st.boot_services };
    // SAFETY: Configuration table is valid during Boot Services.
    let rsdp_phys =
        unsafe { st.find_acpi_rsdp() }.expect("UEFI configuration table missing ACPI RSDP");

    // 1. Exit UEFI Boot Services.
    let (mmap_len, desc_size) = loop {
        // SAFETY: Single-threaded BSP startup owns `UEFI_MMAP_BUF`.
        let mut map_size = core::mem::size_of_val(unsafe { &*ptr::addr_of!(UEFI_MMAP_BUF) });
        let mut map_key = 0usize;
        let mut desc_size = 0usize;
        let mut desc_ver = 0u32;
        let buf_ptr = ptr::addr_of_mut!(UEFI_MMAP_BUF).cast::<u8>();
        // SAFETY: Valid BootServices::get_memory_map call.
        let s = unsafe {
            (bs.get_memory_map)(
                &mut map_size,
                buf_ptr,
                &mut map_key,
                &mut desc_size,
                &mut desc_ver,
            )
        };
        assert!(s.is_success(), "GetMemoryMap failed: {s:?}");
        // SAFETY: Valid BootServices::exit_boot_services call with current `map_key`.
        let exit_status = unsafe { (bs.exit_boot_services)(image_handle, map_key) };
        if exit_status.is_success() {
            break (map_size, desc_size);
        }
    };
    // SAFETY: CPL 0 immediately after ExitBootServices.
    unsafe { disable_interrupts() };

    // SAFETY: `UEFI_MMAP_BUF[..mmap_len]` was written by `GetMemoryMap`.
    let mmap_bytes =
        unsafe { slice::from_raw_parts(ptr::addr_of!(UEFI_MMAP_BUF).cast::<u8>(), mmap_len) };
    let memory_map = parse_uefi_memory_map(mmap_bytes, desc_size).expect("parse UEFI memory map");

    // 2. Parse ACPI MADT (LAPIC) and MCFG (PCIe ECAM).
    // SAFETY: Identity-mapped ACPI tables.
    let rsdp = parse_rsdp(unsafe { read_phys_slice(rsdp_phys, 36) }).expect("parse RSDP");
    let root_sdt_phys = rsdp.xsdt_addr.unwrap_or(rsdp.rsdt_addr);
    let root_bytes = unsafe { read_acpi_table(root_sdt_phys) };
    let mut table_addrs = [PhysAddr::ZERO; 64];
    let table_count = parse_root_sdt_entries(root_bytes, &mut table_addrs).expect("parse root");
    let mut lapic_phys = PhysAddr::new(0xFEE0_0000);
    let mut mcfg = None;
    for &addr in &table_addrs[..table_count] {
        // SAFETY: Identity-mapped ACPI table.
        let bytes = unsafe { read_acpi_table(addr) };
        if let Ok((hdr, _)) = parse_sdt_header(bytes) {
            if &hdr.signature == b"APIC" {
                lapic_phys = parse_madt(bytes).expect("parse MADT").local_apic_addr;
            } else if &hdr.signature == b"MCFG" {
                mcfg = Some(parse_mcfg(bytes).expect("parse MCFG"));
            }
        }
    }
    let mcfg = mcfg.expect("ACPI MCFG missing (required for PCIe ECAM)");
    let ecam_desc = *mcfg.regions().first().expect("MCFG has zero ECAM regions");

    // 3. Bind PerCpuBlock, install `shardheap`, calibrate TSC, install GDT/IDT + LAPIC timer.
    BSP_PER_CPU.bind_self_ptr();
    let expected_self = (&BSP_PER_CPU as *const PerCpuBlock) as usize;
    // SAFETY: CPL 0 pinned `'static` `BSP_PER_CPU`.
    unsafe {
        write_gs_base(expected_self as u64);
        assert_eq!(read_per_cpu_self_ptr(), expected_self);
    }

    // SAFETY: Single-threaded BSP owns `FRAME_BITMAP`.
    let bitmap = unsafe { &mut *ptr::addr_of_mut!(FRAME_BITMAP) };
    let frames = PhysFrameAllocator::from_memory_map(&memory_map, &mut bitmap[..]);
    // OVMF identity-maps both low RAM and 64-bit PCI MMIO BARs above 4 GiB.
    let direct_map = DirectMapOffset::identity(1u64 << 46);
    // SAFETY: UEFI identity-maps usable RAM and PCI MMIO windows.
    unsafe {
        install_shardheap(frames, direct_map, None);
    }

    // SAFETY: CPL 0 with interrupts disabled.
    let cal = unsafe { calibrate_tsc() }.expect("calibrate TSC");
    let boot_tsc = rdtsc();
    let _ = install_shardheap_clock(cal, boot_tsc);
    // SAFETY: CPL 0 BSP setup.
    unsafe {
        install_idt();
        init_local_apic_timer(lapic_phys.as_u64() as usize);
    }

    // 4. Enumerate PCIe ECAM and initialize `virtio-rng`, `virtio-blk` (4 MiB WAL disk),
    //    and `virtio-net`.
    // SAFETY: ACPI MCFG ECAM window is identity-mapped under UEFI.
    let ecam = unsafe { EcamRegion::new(ecam_desc, direct_map) }.expect("map ECAM");
    let devices = ecam.enumerate_devices();
    let _ = writeln!(
        serial,
        "[drivers-smoke] PCIe ECAM scanned: {} devices found",
        devices.len()
    );

    let mut rng_dev = None;
    let mut blk_dev = None;
    let mut nvme_ctrl = None;
    let mut net_dev = None;
    let bsp_apic_id = cpuid_initial_apic_id();
    const NET_IRQ_SLOT: u8 = 0;
    const NVME_IRQ_SLOT: u8 = 1;
    let net_msix_route = MsixRoute::new(
        bsp_apic_id,
        device_irq_vector(NET_IRQ_SLOT).expect("valid net IRQ slot"),
    );
    let nvme_msix_route = MsixRoute::new(
        bsp_apic_id,
        device_irq_vector(NVME_IRQ_SLOT).expect("valid NVMe IRQ slot"),
    );

    for dev in &devices {
        if VirtioRng::matches(dev) && rng_dev.is_none() {
            let res =
                with_frame_provider(|p| unsafe { VirtioRng::init(&ecam, dev, direct_map, p) })
                    .expect("frame provider");
            if let Ok(r) = res {
                rng_dev = Some(r);
            }
        } else if VirtioBlk::matches(dev) && blk_dev.is_none() {
            let res =
                with_frame_provider(|p| unsafe { VirtioBlk::init(&ecam, dev, direct_map, p) })
                    .expect("frame provider");
            if let Ok(b) = res {
                // Only claim the 4 MiB scratch WAL disk (never overwrite the UEFI ESP disk).
                if b.capacity_sectors() == WAL_DISK_SECTORS {
                    blk_dev = Some(b);
                }
            }
        } else if NvmeController::matches(dev) && nvme_ctrl.is_none() {
            let res = with_frame_provider(|p| unsafe {
                NvmeController::init_with_msix(&ecam, dev, direct_map, p, 4, &[nvme_msix_route])
            })
            .expect("frame provider");
            if let Ok(ctrl) = res {
                nvme_ctrl = Some(ctrl);
            }
        } else if VirtioNet::matches(dev) && net_dev.is_none() {
            let res = with_frame_provider(|p| unsafe {
                VirtioNet::init_with_msix(&ecam, dev, direct_map, p, Some(net_msix_route))
            })
            .expect("frame provider");
            if let Ok(n) = res {
                net_dev = Some(n);
            }
        }
    }

    let mut rng = rng_dev.expect("virtio-rng-pci device not found");
    let mut blk = blk_dev.expect("4 MiB virtio-blk-pci WAL disk not found");
    let mut nvme = nvme_ctrl.expect("PCIe NVMe controller not found");
    let net = net_dev.expect("virtio-net-pci device not found");
    assert!(
        net.msix_enabled(),
        "virtio-net-pci should have PCIe MSI-X enabled on QEMU q35"
    );

    // 5. Verify `virtio-rng` hardware entropy.
    let mut entropy = [0u8; 32];
    rng.fill_bytes(&mut entropy).expect("virtio-rng fill_bytes");
    assert!(
        entropy.iter().any(|&b| b != 0),
        "virtio-rng returned all zeroes"
    );
    let _ = writeln!(
        serial,
        "[drivers-smoke] virtio-rng OK (sample={:02x}{:02x}{:02x}{:02x})",
        entropy[0], entropy[1], entropy[2], entropy[3]
    );

    // 6. Verify `virtio-blk` + `journal-core` CRC32C WAL persistence round-trip.
    let mut wal_bytes = vec![0u8; 0];
    wal_bytes.extend_from_slice(&encode_segment_header());
    encode_event_frame(
        "metal-node-0",
        1,
        1_000_000,
        b"boot:glommio-metal-drivers",
        DEFAULT_MAX_FRAME_BYTES,
        &mut wal_bytes,
    )
    .expect("encode event 1");
    encode_event_frame(
        "metal-node-0",
        2,
        2_000_000,
        &entropy[..16],
        DEFAULT_MAX_FRAME_BYTES,
        &mut wal_bytes,
    )
    .expect("encode event 2");
    let wal_len = wal_bytes.len();
    assert!(wal_len <= 4096);

    let mut write_buf = [0u8; 4096];
    write_buf[..wal_len].copy_from_slice(&wal_bytes);
    blk.write_sectors(0, &write_buf)
        .expect("virtio-blk write WAL sectors");
    blk.flush().expect("virtio-blk flush");

    let mut read_buf = [0u8; 4096];
    blk.read_sectors(0, &mut read_buf)
        .expect("virtio-blk read back WAL sectors");
    assert_eq!(&read_buf[..wal_len], wal_bytes.as_slice());

    let scan = scan_segment(
        &read_buf[..wal_len],
        DEFAULT_MAX_FRAME_BYTES,
        RecoveryMode::Strict,
    )
    .expect("journal-core CRC32C scan_segment");
    assert_eq!(scan.frames.len(), 2);
    assert_eq!(scan.frames[0].persistence_id, "metal-node-0");
    assert_eq!(scan.frames[0].payload, b"boot:glommio-metal-drivers");
    assert_eq!(scan.frames[1].payload, &entropy[..16]);
    let wal_event_count = scan.frames.len();
    let _ = writeln!(
        serial,
        "[drivers-smoke] virtio-blk + journal-core WAL OK (sectors={}, wal_bytes={}, events={})",
        blk.capacity_sectors(),
        wal_len,
        wal_event_count
    );

    // 6b. Verify PCIe NVMe controller + multi-queue (QID 1 write -> QID 2 read) + `journal-core` WAL.
    let mut nvme_queues = nvme.take_io_queues();
    assert!(
        nvme_queues.len() >= 2,
        "expected >= 2 per-core NVMe I/O queues"
    );
    let mut nvme_wal = vec![0u8; 0];
    nvme_wal.extend_from_slice(&encode_segment_header());
    encode_event_frame(
        "nvme-node-0",
        1,
        3_000_000,
        b"nvme:glommio-metal-drivers",
        DEFAULT_MAX_FRAME_BYTES,
        &mut nvme_wal,
    )
    .expect("encode nvme event");
    let mut nvme_wbuf = [0u8; 4096];
    nvme_wbuf[..nvme_wal.len()].copy_from_slice(&nvme_wal);
    nvme_queues[0]
        .write_blocks(0, &nvme_wbuf)
        .expect("nvme QID 1 write_blocks");
    nvme_queues[0].flush().expect("nvme QID 1 flush");

    let mut nvme_rbuf = [0u8; 4096];
    nvme_queues[1]
        .read_blocks(0, &mut nvme_rbuf)
        .expect("nvme QID 2 read_blocks");
    assert_eq!(&nvme_rbuf[..nvme_wal.len()], nvme_wal.as_slice());
    let nvme_scan = scan_segment(
        &nvme_rbuf[..nvme_wal.len()],
        DEFAULT_MAX_FRAME_BYTES,
        RecoveryMode::Strict,
    )
    .expect("nvme journal-core scan_segment");
    assert_eq!(nvme_scan.frames.len(), 1);
    assert_eq!(nvme_scan.frames[0].payload, b"nvme:glommio-metal-drivers");

    // 6c. Verify pipelined QD=32 zero-copy DMA NVMe writes on QID 1 + QD=32 reads on QID 2 (128 KiB)!
    const PIPE_QD: usize = 32;
    let lbas_per_4k = (PAGE_SIZE_4K as usize / nvme.namespace().lba_size) as u16;
    let (w_dma_virt, w_dma_phys) =
        with_frame_provider(|p| p.alloc_pages(PIPE_QD).expect("alloc 32 write DMA pages"))
            .expect("frame provider");
    let (r_dma_virt, r_dma_phys) =
        with_frame_provider(|p| p.alloc_pages(PIPE_QD).expect("alloc 32 read DMA pages"))
            .expect("frame provider");
    let mut w_reqs = [(0u64, PhysAddr::ZERO, 0u16); PIPE_QD];
    let mut r_reqs = [(0u64, PhysAddr::ZERO, 0u16); PIPE_QD];
    for i in 0..PIPE_QD {
        let byte_off = i * (PAGE_SIZE_4K as usize);
        let pattern = (0x30u8).wrapping_add(i as u8);
        // SAFETY: Freshly allocated 32-page exclusive DMA buffers.
        unsafe {
            ptr::write_bytes(
                w_dma_virt.as_ptr().add(byte_off),
                pattern,
                PAGE_SIZE_4K as usize,
            );
            ptr::write_bytes(r_dma_virt.as_ptr().add(byte_off), 0, PAGE_SIZE_4K as usize);
        }
        let lba = 16 + (i as u64) * u64::from(lbas_per_4k);
        w_reqs[i] = (
            lba,
            PhysAddr::new(w_dma_phys.as_u64() + byte_off as u64),
            lbas_per_4k,
        );
        r_reqs[i] = (
            lba,
            PhysAddr::new(r_dma_phys.as_u64() + byte_off as u64),
            lbas_per_4k,
        );
    }
    let w_sub = nvme_queues[0]
        .submit_write_batch_dma(&w_reqs)
        .expect("submit QD=32 NVMe write batch");
    assert_eq!(w_sub, PIPE_QD);
    nvme_queues[0]
        .enqueue_flush()
        .expect("enqueue flush after QD=32 batch");
    let w_done = nvme_queues[0]
        .drain_all()
        .expect("drain QD=32 NVMe writes + flush");
    assert_eq!(w_done, PIPE_QD + 1);

    let r_sub = nvme_queues[1]
        .submit_read_batch_dma(&r_reqs)
        .expect("submit QD=32 NVMe read batch");
    assert_eq!(r_sub, PIPE_QD);
    let r_done = nvme_queues[1].drain_all().expect("drain QD=32 NVMe reads");
    assert_eq!(r_done, PIPE_QD);

    for i in 0..PIPE_QD {
        let byte_off = i * (PAGE_SIZE_4K as usize);
        let expected = (0x30u8).wrapping_add(i as u8);
        // SAFETY: Read batch completed cleanly into `r_dma_virt`.
        let page_slice = unsafe {
            slice::from_raw_parts(r_dma_virt.as_ptr().add(byte_off), PAGE_SIZE_4K as usize)
        };
        assert!(
            page_slice.iter().all(|&b| b == expected),
            "NVMe QD=32 page {i} mismatch"
        );
    }
    with_frame_provider(|p| unsafe {
        p.free_pages(w_dma_virt, w_dma_phys, PIPE_QD);
        p.free_pages(r_dma_virt, r_dma_phys, PIPE_QD);
    });
    let nvme_msix_enabled = nvme_queues[0].msix_enabled();
    let _ = writeln!(
        serial,
        "[drivers-smoke] nvme + journal-core WAL + QD=32 pipelined 128 KiB OK (serial={}, queues={}, msix={}, lbas={}, lba_size={})",
        nvme.serial_str(),
        nvme_queues.len(),
        nvme_msix_enabled,
        nvme.namespace().lba_count,
        nvme.namespace().lba_size
    );

    // 7. Bring up `smoltcp` over `MetalNetSmoltcp::Virtio` and run a live `glommio-core` + `actor-core`
    //    HTTP/1.1 server on 10.0.2.15:8080 (QEMU SLIRP user-mode networking).
    let mac = net.mac_address();
    let mut nic = VirtioSmoltcp(net);
    let mut iface_cfg = IfaceConfig::new(EthernetAddress(mac).into());
    iface_cfg.random_seed = u64::from_le_bytes(entropy[0..8].try_into().unwrap());
    let mut iface = Interface::new(iface_cfg, &mut nic, SmolInstant::from_millis(0));
    iface.update_ip_addrs(|addrs| {
        addrs
            .push(IpCidr::new(IpAddress::v4(10, 0, 2, 15), 24))
            .expect("push IPv4 CIDR");
    });
    iface
        .routes_mut()
        .add_default_ipv4_route(Ipv4Address::new(10, 0, 2, 2))
        .expect("add default route");

    let clock = MetalClock::new(cal, boot_tsc, rdtsc);
    // SAFETY: `install_idt` and `init_local_apic_timer` completed above.
    let idle = Arc::new(unsafe { ApicHltIdle::new() });
    let cfg = MetalExecutorConfig::spin(bsp_apic_id, clock).with_idle_strategy(idle);
    let executor = MetalExecutor::new(cfg);

    let (served_requests, mac_out, tx_drops) = executor.run(async move {
        let id_gen = Rc::new(ActorIdGenerator::new(NodeId(0), ShardId(0)));
        let actor_id = id_gen.next_id();
        let (actor_tx, actor_rx) =
            local_mailbox::<HttpActorMsg>(actor_id, MailboxConfig::bounded(32));
        let actor_ref = LocalRef::new(actor_tx);
        let runtime_handle = RuntimeHandle::new(MetalActorRuntime, Rc::clone(&id_gen));
        let dyn_boundary: Rc<dyn PollBoundary> = Rc::new(NoCatchBoundary);

        let actor_task = spawn_local({
            let self_ref = actor_ref.clone();
            let id_gen = Rc::clone(&id_gen);
            async move {
                run_actor_with_handles(
                    actor_id,
                    move || HttpCounterActor {
                        hits: 0,
                        wal_events: wal_event_count,
                    },
                    actor_rx,
                    None,
                    Some(self_ref),
                    ActorConfig::default(),
                    MetalActorRuntime,
                    NoCatchBoundary,
                    runtime_handle,
                    dyn_boundary,
                    RunnerHooks {
                        id_gen: Some(id_gen),
                        ..RunnerHooks::default()
                    },
                )
                .await
            }
        });

        let rx_buf = tcp::SocketBuffer::new(vec![0u8; 4096]);
        let tx_buf = tcp::SocketBuffer::new(vec![0u8; 4096]);
        let mut sockets = SocketSet::new(vec![]);
        let tcp_handle = sockets.add(tcp::Socket::new(rx_buf, tx_buf));

        {
            let mut serial = Serial16550::new(COM1_PORT);
            let _ = writeln!(
                serial,
                "[drivers-smoke] HTTP actor listening on 10.0.2.15:8080 (mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x})",
                mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]
            );
        }

        let mut served = 0u64;
        let mut req_buf = [0u8; 1024];
        let mut req_len = 0usize;
        let mut shutting_down = false;

        loop {
            let now_ms = (now().as_nanos() / 1_000_000) as i64;
            let smol_now = SmolInstant::from_millis(now_ms);
            iface.poll(smol_now, &mut nic, &mut sockets);

            let sock = sockets.get_mut::<tcp::Socket<'_>>(tcp_handle);
            if !sock.is_open() {
                if shutting_down {
                    break;
                }
                req_len = 0;
                sock.listen(8080).expect("tcp listen 8080");
            }

            if sock.can_recv()
                && req_len < req_buf.len()
                && let Ok(n) = sock.recv_slice(&mut req_buf[req_len..])
            {
                req_len += n;
            }

            if req_len > 0 && req_buf[..req_len].windows(4).any(|w| w == b"\r\n\r\n") {
                let req_str = core::str::from_utf8(&req_buf[..req_len]).unwrap_or("");
                let is_shutdown = req_str.starts_with("GET /shutdown");
                req_len = 0;

                let body = if is_shutdown {
                    shutting_down = true;
                    String::from("bye\n")
                } else {
                    // Release socket borrow across async actor `ask` round-trip!
                    actor_ref.ask(HttpActorMsg::Ping).await.expect("actor ask")
                };

                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let sock = sockets.get_mut::<tcp::Socket<'_>>(tcp_handle);
                let _ = sock.send_slice(response.as_bytes());
                sock.close();
                served += 1;
            } else if shutting_down {
                let state = sock.state();
                if matches!(state, TcpState::Closed | TcpState::TimeWait) {
                    break;
                }
            }

            // Flush outgoing packets immediately, then park in `STI; HLT` waiting
            // for a hardware PCIe MSI-X RX interrupt (250 ms fallback timeout).
            let flush_ms = (now().as_nanos() / 1_000_000) as i64;
            let flush_now = SmolInstant::from_millis(flush_ms);
            let activity = iface.poll(flush_now, &mut nic, &mut sockets);
            if matches!(activity, PollResult::SocketStateChanged) {
                yield_now().await;
            } else {
                let wait_budget = iface
                    .poll_delay(flush_now, &sockets)
                    .map(|d| Duration::from_micros(d.total_micros()).max(Duration::from_millis(1)))
                    .unwrap_or(Duration::from_millis(250))
                    .min(Duration::from_millis(250));
                let _ = timeout(
                    wait_budget,
                    wait_for_device_irq(NET_IRQ_SLOT, || {
                        nic.arm_rx_irq();
                        nic.has_rx_pending()
                    }),
                )
                .await;
                nic.disarm_rx_irq();
            }
        }

        // Flush final FIN/ACK packets before stopping the actor and exiting.
        for _ in 0..5 {
            let flush_ms = (now().as_nanos() / 1_000_000) as i64;
            iface.poll(SmolInstant::from_millis(flush_ms), &mut nic, &mut sockets);
            sleep(Duration::from_millis(2)).await;
        }

        actor_ref.tell(HttpActorMsg::Stop).await.unwrap();
        assert_eq!(actor_task.await, ExitReason::Normal);
        (served, mac, nic.tx_drops())
    });

    let msix_irqs = device_irq_count(NET_IRQ_SLOT);
    let nvme_msix_irqs = device_irq_count(NVME_IRQ_SLOT);
    assert!(
        msix_irqs > 0,
        "expected live PCIe MSI-X interrupts on virtio-net RX (got 0)"
    );
    assert_eq!(tx_drops, 0, "expected zero TX drops during HTTP smoke test");

    ShardAlloc::maintain();
    ShardAlloc::trim();
    let _ = writeln!(
        serial,
        "[drivers-smoke] virtio-net + smoltcp + actor-core HTTP OK (requests={served_requests}, msix_irqs={msix_irqs}, nvme_msix_irqs={nvme_msix_irqs}, tx_drops={tx_drops}, mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x})",
        mac_out[0], mac_out[1], mac_out[2], mac_out[3], mac_out[4], mac_out[5]
    );
    let _ = writeln!(serial, "GLOMMIO_METAL_DRIVERS_SMOKE_PASS");

    // SAFETY: Exit QEMU cleanly with status 33 (`(0x10 << 1) | 1`).
    unsafe { qemu_debug_exit(EXIT_SUCCESS_CODE) }
}
