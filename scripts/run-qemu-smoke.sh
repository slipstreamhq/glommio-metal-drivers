#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SMOKE_DIR="$ROOT_DIR/qemu-drivers-smoke"
TARGET="x86_64-unknown-uefi"
EFI_BIN="$SMOKE_DIR/target/$TARGET/debug/glommio-metal-drivers-smoke.efi"

if ! command -v qemu-system-x86_64 >/dev/null 2>&1; then
    echo "error: qemu-system-x86_64 not found in PATH" >&2
    exit 1
fi

OVMF_BIOS=""
for candidate in \
    /usr/share/edk2/x64/OVMF.4m.fd \
    /usr/share/edk2-ovmf/x64/OVMF.4m.fd \
    /usr/share/OVMF/OVMF.fd \
    /usr/share/ovmf/OVMF.fd; do
    if [[ -f "$candidate" ]]; then
        OVMF_BIOS="$candidate"
        break
    fi
done

OVMF_CODE=""
OVMF_VARS=""
if [[ -z "$OVMF_BIOS" ]]; then
    for candidate in \
        /usr/share/OVMF/OVMF_CODE_4M.fd \
        /usr/share/OVMF/OVMF_CODE.fd \
        /usr/share/edk2/x64/OVMF_CODE.4m.fd \
        /usr/share/edk2/x64/OVMF_CODE.fd; do
        if [[ -f "$candidate" ]]; then
            OVMF_CODE="$candidate"
            break
        fi
    done
    for candidate in \
        /usr/share/OVMF/OVMF_VARS_4M.fd \
        /usr/share/OVMF/OVMF_VARS.fd \
        /usr/share/edk2/x64/OVMF_VARS.4m.fd \
        /usr/share/edk2/x64/OVMF_VARS.fd; do
        if [[ -f "$candidate" ]]; then
            OVMF_VARS="$candidate"
            break
        fi
    done
    if [[ -z "$OVMF_CODE" || -z "$OVMF_VARS" ]]; then
        echo "error: OVMF firmware not found" >&2
        exit 1
    fi
fi

echo "==> Building glommio-metal-drivers-smoke for $TARGET"
(cd "$SMOKE_DIR" && cargo build --target "$TARGET")

WORK_DIR="$(mktemp -d)"
QEMU_PID=""
cleanup() {
    if [[ -n "$QEMU_PID" ]] && kill -0 "$QEMU_PID" 2>/dev/null; then
        kill "$QEMU_PID" 2>/dev/null || true
        wait "$QEMU_PID" 2>/dev/null || true
    fi
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

ESP_DIR="$WORK_DIR/esp"
mkdir -p "$ESP_DIR/EFI/BOOT"
cp "$EFI_BIN" "$ESP_DIR/EFI/BOOT/BOOTX64.EFI"

WAL_IMG="$WORK_DIR/wal.img"
truncate -s 4M "$WAL_IMG"

NVME_IMG="$WORK_DIR/nvme.img"
truncate -s 4M "$NVME_IMG"

HOST_PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"

QEMU_FW_ARGS=()
if [[ -n "$OVMF_BIOS" ]]; then
    QEMU_FW_ARGS+=(-bios "$OVMF_BIOS")
else
    VARS_COPY="$WORK_DIR/OVMF_VARS.fd"
    cp "$OVMF_VARS" "$VARS_COPY"
    QEMU_FW_ARGS+=(
        -drive "if=pflash,format=raw,unit=0,readonly=on,file=$OVMF_CODE"
        -drive "if=pflash,format=raw,unit=1,file=$VARS_COPY"
    )
fi

QEMU_ACCEL_ARGS=()
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
    QEMU_ACCEL_ARGS+=(-enable-kvm -cpu host)
else
    QEMU_ACCEL_ARGS+=(-cpu max)
fi

LOG_FILE="$WORK_DIR/serial.log"
echo "==> Booting bare-metal unikernel in QEMU (q35, 4 vCPUs, 256 MiB, virtio-blk + virtio-net + virtio-rng, hostfwd=127.0.0.1:$HOST_PORT->:8080)"
qemu-system-x86_64 \
    -machine q35 \
    "${QEMU_ACCEL_ARGS[@]}" \
    -smp 4 \
    -m 256M \
    -nodefaults \
    -nographic \
    -vga none \
    -serial "file:$LOG_FILE" \
    -no-reboot \
    -device isa-debug-exit,iobase=0xf4,iosize=0x04 \
    "${QEMU_FW_ARGS[@]}" \
    -drive "id=esp,format=raw,if=none,file=fat:rw:$ESP_DIR" \
    -device virtio-blk-pci,drive=esp,bootindex=1 \
    -drive "id=wal,format=raw,if=none,file=$WAL_IMG" \
    -device virtio-blk-pci,drive=wal,disable-legacy=on \
    -drive "id=nvme0,format=raw,if=none,file=$NVME_IMG" \
    -device nvme,drive=nvme0,serial=GLOMMIO-NVME-0 \
    -object rng-random,id=rng0,filename=/dev/urandom \
    -device virtio-rng-pci,rng=rng0,disable-legacy=on \
    -netdev "user,id=net0,hostfwd=tcp:127.0.0.1:${HOST_PORT}-:8080" \
    -device virtio-net-pci,netdev=net0,disable-legacy=on \
    </dev/null >/dev/null 2>&1 &
QEMU_PID=$!

# Wait for the bare-metal HTTP actor to print its listening banner.
READY=0
for _ in $(seq 1 150); do
    if [[ -f "$LOG_FILE" ]] && grep -q "HTTP actor listening on 10.0.2.15:8080" "$LOG_FILE"; then
        READY=1
        break
    fi
    if ! kill -0 "$QEMU_PID" 2>/dev/null; then
        break
    fi
    sleep 0.1
done

if [[ "$READY" -ne 1 ]]; then
    echo "error: unikernel did not reach HTTP listening state" >&2
    [[ -f "$LOG_FILE" ]] && cat "$LOG_FILE" >&2
    exit 1
fi

echo "==> Sending live HTTP/1.1 requests from Linux host to bare-metal actor unikernel..."
RESP1="$(curl -fsS --max-time 5 "http://127.0.0.1:${HOST_PORT}/ping")"
echo "    GET /ping #1 -> $RESP1"
grep -q "glommio-metal actor pong (hits=1, wal_events=2)" <<<"$RESP1"

RESP2="$(curl -fsS --max-time 5 "http://127.0.0.1:${HOST_PORT}/ping")"
echo "    GET /ping #2 -> $RESP2"
grep -q "glommio-metal actor pong (hits=2, wal_events=2)" <<<"$RESP2"

RESP3="$(curl -fsS --max-time 5 "http://127.0.0.1:${HOST_PORT}/shutdown")"
echo "    GET /shutdown -> $RESP3"
grep -q "bye" <<<"$RESP3"

set +e
wait "$QEMU_PID"
QEMU_RC=$?
set -e
QEMU_PID=""

echo "==> Unikernel serial output:"
cat "$LOG_FILE"

if [[ "$QEMU_RC" -ne 33 ]]; then
    echo "error: QEMU exited with code $QEMU_RC (expected 33 for isa-debug-exit 0x10)" >&2
    exit 1
fi

if ! grep -q "GLOMMIO_METAL_DRIVERS_SMOKE_PASS" "$LOG_FILE"; then
    echo "error: expected GLOMMIO_METAL_DRIVERS_SMOKE_PASS in serial log" >&2
    exit 1
fi
if ! grep -q "msix_irqs=[1-9]" "$LOG_FILE"; then
    echo "error: expected non-zero PCIe MSI-X interrupt count in serial log" >&2
    exit 1
fi

# Verify host-side disk images actually contain the persisted journal-core WAL bytes!
if ! grep -qa "boot:glommio-metal-drivers" "$WAL_IMG"; then
    echo "error: expected persisted journal-core WAL payload in host wal.img!" >&2
    exit 1
fi
if ! grep -qa "nvme:glommio-metal-drivers" "$NVME_IMG"; then
    echo "error: expected persisted journal-core WAL payload in host nvme.img!" >&2
    exit 1
fi
echo "==> Host verified persisted journal-core WAL payloads inside wal.img and nvme.img!"
echo "==> QEMU UEFI bare-metal drivers + VirtIO/NVMe + HTTP actor smoke test PASSED!"
