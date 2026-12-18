# `glommio-metal-drivers`

Pure-Rust `#![no_std]` + `alloc` Layer 2/3 PCIe ECAM, VirtIO 1.x (`virtio-blk`, `virtio-net`, `virtio-rng`), PCIe NVMe 1.4+, and AWS Nitro ENA drivers with `smoltcp` TCP/IP integration for bare-metal Glommio unikernels.

## Components

- **`pci`**: PCIe Enhanced Configuration Access Mechanism (`EcamRegion` over ACPI `MCFG`), 32-bit/64-bit BAR probing, Bus Master + Memory Space enabling, and VirtIO 1.x vendor-specific PCI capability discovery.
- **`virtio`**: Modern VirtIO 1.x PCI transport (`VirtioPciTransport`) and 2-page DMA split virtqueues (`SplitVirtqueue`) with release/acquire fences and chained descriptor recycling.
- **`virtio::blk`** (`VirtioBlk`): Poll-mode 512-byte sector read/write and `VIRTIO_BLK_T_FLUSH` over DMA bounce buffers.
- **`virtio::net`** (`VirtioNet`): Pre-posted DMA RX ring and zero-allocation TX buffer recycling with 12-byte VirtIO 1.0+ headers.
- **`virtio::rng`** (`VirtioRng`): Hardware/hypervisor CSPRNG entropy source.
- **`nvme`** (`NvmeController`, `NvmeIoQueue`): Pure-Rust PCIe NVMe 1.4+ driver with Admin queue, `Identify Controller`/`Identify Namespace`, and per-core lock-free I/O SQ/CQ pairs (`read_blocks`, `write_blocks`, zero-copy `read_page_dma`/`write_page_dma`, `flush`).
- **`ena`** (`EnaDevice`): Pure-Rust AWS EC2 Nitro Elastic Network Adapter driver (`BAR 0` + optional `BAR 2` Low Latency Queue, read-less DMA MMIO register reads, Admin Queue `AQ`/`ACQ`/`AENQ`, poll-mode TX/RX queues).
- **`net_smoltcp`** (`#![forbid(unsafe_code)]`, feature `smoltcp`): `smoltcp::phy::Device` adapters for `VirtioNetSmoltcp`, `EnaSmoltcp`, and unified `MetalNetSmoltcp` (auto-selecting VirtIO or AWS ENA at boot).

## Verification

```bash
# Host unit tests (PCIe 64-bit BAR + VirtIO capability + split virtqueue wrap-around)
cargo test

# Bare-metal target builds
cargo check --no-default-features
cargo check --target x86_64-unknown-none
cargo check --target x86_64-unknown-uefi
cargo check --target aarch64-unknown-none

# Live QEMU + OVMF integration test (virtio-rng + virtio-blk journal-core WAL + live curl HTTP into actor-core over virtio-net + smoltcp)
./scripts/run-qemu-smoke.sh

# Lints and docs
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

## License

Dual-licensed under Apache-2.0 OR MIT.
