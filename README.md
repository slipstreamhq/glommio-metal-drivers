# `glommio-metal-drivers`

Pure-Rust `#![no_std]` + `alloc` Layer 2/3 PCIe ECAM and VirtIO 1.x drivers (`virtio-blk`, `virtio-net`, `virtio-rng`) with `smoltcp` TCP/IP integration for bare-metal Glommio unikernels.

## Components

- **`pci`**: PCIe Enhanced Configuration Access Mechanism (`EcamRegion` over ACPI `MCFG`), 32-bit/64-bit BAR probing, Bus Master + Memory Space enabling, and VirtIO 1.x vendor-specific PCI capability discovery.
- **`virtio`**: Modern VirtIO 1.x PCI transport (`VirtioPciTransport`) and 2-page DMA split virtqueues (`SplitVirtqueue`) with release/acquire fences and chained descriptor recycling.
- **`virtio::blk`** (`VirtioBlk`): Poll-mode 512-byte sector read/write and `VIRTIO_BLK_T_FLUSH` over DMA bounce buffers.
- **`virtio::net`** (`VirtioNet`): Pre-posted DMA RX ring and zero-allocation TX buffer recycling with 12-byte VirtIO 1.0+ headers.
- **`virtio::rng`** (`VirtioRng`): Hardware/hypervisor CSPRNG entropy source.
- **`net_smoltcp`** (`#![forbid(unsafe_code)]`, feature `smoltcp`): `smoltcp::phy::Device` implementation over `VirtioNet`.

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
