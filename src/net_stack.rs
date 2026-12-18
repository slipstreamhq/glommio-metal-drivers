//! Reusable, `#![forbid(unsafe_code)]` bare-metal IPv4/DHCPv4 + MSI-X async
//! reactor network stack ([`MetalNetStack`]) over [`MetalNetSmoltcp`],
//! [`smoltcp`], and [`glommio_metal_runtime`].
//!
//! Encapsulates:
//! - `smoltcp::iface::Interface` + `SocketSet` lifecycle
//! - DHCPv4 lease acquisition, renewal, and optional static IPv4 fallback
//! - Race-free MSI-X NAPI interrupt arm/disarm and reactor parking via
//!   [`glommio_metal_runtime::wait_for_device_irq`] (with automatic RAII
//!   disarm on cancellation and clean poll-mode fallback when MSI-X is absent)

#![forbid(unsafe_code)]

use alloc::vec;
use core::{fmt, time::Duration};

use glommio_metal_runtime::{
    device_irq_count, now, sleep, timeout, wait_for_device_irq, yield_now,
};
use smoltcp::{
    iface::{Config as IfaceConfig, Interface, PollResult, SocketHandle, SocketSet},
    socket::dhcpv4::{self, Event as DhcpEvent},
    time::Instant as SmolInstant,
    wire::{EthernetAddress, IpCidr, Ipv4Address, Ipv4Cidr},
};

use crate::net_smoltcp::MetalNetSmoltcp;

/// Optional static IPv4 configuration applied if DHCPv4 does not lease an
/// address within [`Self::after`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticFallbackIpv4 {
    /// Static IPv4 address and prefix length.
    pub cidr: Ipv4Cidr,
    /// Optional default IPv4 gateway.
    pub gateway: Option<Ipv4Address>,
    /// Uptime elapsed before applying the static fallback.
    pub after: Duration,
}

impl StaticFallbackIpv4 {
    /// QEMU user-mode SLIRP default (`10.0.2.15/24`, gateway `10.0.2.2`, after `3s`).
    #[inline]
    pub const fn qemu_slirp() -> Self {
        Self {
            cidr: Ipv4Cidr::new(Ipv4Address::new(10, 0, 2, 15), 24),
            gateway: Some(Ipv4Address::new(10, 0, 2, 2)),
            after: Duration::from_secs(3),
        }
    }
}

/// Reusable per-connection idle and Slowloris timeout budgets (in milliseconds).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnTimeoutConfig {
    /// Maximum time allowed for a TLS 1.3 handshake to complete (default `5_000` ms).
    pub tls_handshake_ms: u64,
    /// Maximum time allowed for a client to deliver complete HTTP request headers
    /// before Slowloris eviction (default `5_000` ms).
    pub http_header_ms: u64,
    /// Maximum time allowed for a stalled client to drain a queued HTTP response
    /// (default `10_000` ms).
    pub write_stall_ms: u64,
    /// Maximum idle period with zero RX/TX activity on an upgraded WebSocket
    /// before closing the connection (default `60_000` ms).
    pub ws_idle_ms: u64,
}

impl Default for ConnTimeoutConfig {
    fn default() -> Self {
        Self {
            tls_handshake_ms: 5_000,
            http_header_ms: 5_000,
            write_stall_ms: 10_000,
            ws_idle_ms: 60_000,
        }
    }
}

/// Configuration for [`MetalNetStack`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetStackConfig {
    /// Entropy seed mixed into `smoltcp`'s TCP ISN and ephemeral port RNG.
    pub random_seed: u64,
    /// Device IRQ slot (`0..16`) bound to the NIC's MSI-X RX route. Defaults to `0`.
    pub irq_slot: u8,
    /// Optional static IPv4 fallback if DHCPv4 does not answer in time.
    pub fallback_ipv4: Option<StaticFallbackIpv4>,
    /// Maximum sleep interval when running on a NIC without MSI-X interrupts.
    pub poll_fallback_interval: Duration,
}

impl Default for NetStackConfig {
    fn default() -> Self {
        Self {
            random_seed: 0x5A5A_A5A5_1234_5678,
            irq_slot: 0,
            fallback_ipv4: Some(StaticFallbackIpv4::qemu_slirp()),
            poll_fallback_interval: Duration::from_millis(2),
        }
    }
}

impl NetStackConfig {
    /// Creates a [`NetStackConfig`] seeded with `random_seed` and bound to `irq_slot`.
    #[inline]
    pub const fn new(random_seed: u64, irq_slot: u8) -> Self {
        Self {
            random_seed,
            irq_slot,
            fallback_ipv4: Some(StaticFallbackIpv4::qemu_slirp()),
            poll_fallback_interval: Duration::from_millis(2),
        }
    }

    /// Overrides (or disables with `None`) the static IPv4 fallback.
    #[inline]
    pub const fn with_fallback_ipv4(mut self, fallback: Option<StaticFallbackIpv4>) -> Self {
        self.fallback_ipv4 = fallback;
        self
    }

    /// Sets the poll-mode sleep cap used when MSI-X is unavailable.
    #[inline]
    pub const fn with_poll_fallback_interval(mut self, interval: Duration) -> Self {
        self.poll_fallback_interval = interval;
        self
    }
}

/// IPv4 address transition observed during [`MetalNetStack::poll`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpChange {
    /// DHCPv4 leased or renewed an IPv4 address.
    DhcpConfigured {
        /// Leased IPv4 CIDR.
        cidr: Ipv4Cidr,
        /// Optional default router returned by DHCPv4.
        router: Option<Ipv4Address>,
    },
    /// DHCPv4 lease expired or was deconfigured.
    DhcpDeconfigured,
    /// Static IPv4 fallback was activated after DHCPv4 timed out.
    StaticFallback {
        /// Static IPv4 CIDR.
        cidr: Ipv4Cidr,
        /// Optional default gateway.
        router: Option<Ipv4Address>,
    },
}

/// Summary of one [`MetalNetStack::poll`] pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetPollOutcome {
    /// Monotonic uptime in milliseconds observed at poll start.
    pub uptime_ms: u64,
    /// `true` if `smoltcp` processed packets or changed socket readiness.
    pub socket_changed: bool,
    /// Optional IPv4 lease or fallback change triggered on this poll.
    pub ip_change: Option<IpChange>,
}

/// RAII guard ensuring NIC RX MSI-X interrupts are always disarmed when
/// [`MetalNetStack::wait_for_activity`] completes or is cancelled.
struct DisarmOnDrop<'a>(&'a MetalNetSmoltcp);

impl Drop for DisarmOnDrop<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.disarm_rx_irq();
    }
}

/// Bare-metal async IPv4/DHCPv4 + MSI-X network stack over [`MetalNetSmoltcp`].
pub struct MetalNetStack<'a> {
    nic: MetalNetSmoltcp,
    iface: Interface,
    sockets: SocketSet<'a>,
    dhcp_handle: SocketHandle,
    irq_slot: u8,
    fallback_ipv4: Option<StaticFallbackIpv4>,
    poll_fallback_interval: Duration,
    leased_ip: Option<Ipv4Cidr>,
    using_fallback: bool,
}

impl fmt::Debug for MetalNetStack<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalNetStack")
            .field("driver", &self.nic.driver_name())
            .field("msix_enabled", &self.nic.msix_enabled())
            .field("irq_slot", &self.irq_slot)
            .field("leased_ip", &self.leased_ip)
            .field("using_fallback", &self.using_fallback)
            .finish_non_exhaustive()
    }
}

impl<'a> MetalNetStack<'a> {
    /// Wraps `nic` in a `smoltcp` Ethernet/IPv4 interface with an active DHCPv4
    /// client socket and MSI-X reactor wake integration.
    pub fn new(mut nic: MetalNetSmoltcp, config: NetStackConfig) -> Self {
        let mac = nic.mac_address();
        let mut iface_cfg = IfaceConfig::new(EthernetAddress(mac).into());
        iface_cfg.random_seed = config.random_seed;
        let iface = Interface::new(iface_cfg, &mut nic, SmolInstant::from_millis(0));
        let mut sockets = SocketSet::new(vec![]);
        let dhcp_handle = sockets.add(dhcpv4::Socket::new());
        Self {
            nic,
            iface,
            sockets,
            dhcp_handle,
            irq_slot: config.irq_slot,
            fallback_ipv4: config.fallback_ipv4,
            poll_fallback_interval: config.poll_fallback_interval,
            leased_ip: None,
            using_fallback: false,
        }
    }

    /// Underlying [`MetalNetSmoltcp`] driver.
    #[inline]
    pub const fn nic(&self) -> &MetalNetSmoltcp {
        &self.nic
    }

    /// Shared access to the `smoltcp` [`SocketSet`].
    #[inline]
    pub const fn sockets(&self) -> &SocketSet<'a> {
        &self.sockets
    }

    /// Mutable access to the `smoltcp` [`SocketSet`] for registering and
    /// driving TCP/UDP sockets.
    #[inline]
    pub fn sockets_mut(&mut self) -> &mut SocketSet<'a> {
        &mut self.sockets
    }

    /// Human-readable NIC driver label (`"aws-ena"` or `"virtio-net"`).
    #[inline]
    pub const fn driver_name(&self) -> &'static str {
        self.nic.driver_name()
    }

    /// 6-byte Ethernet MAC address of the NIC.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        self.nic.mac_address()
    }

    /// Returns `true` if PCIe MSI-X RX interrupts are enabled on the NIC.
    #[inline]
    pub const fn msix_enabled(&self) -> bool {
        self.nic.msix_enabled()
    }

    /// Device IRQ slot wired to this NIC's MSI-X RX route.
    #[inline]
    pub const fn irq_slot(&self) -> u8 {
        self.irq_slot
    }

    /// Total MSI-X device interrupts recorded on [`Self::irq_slot`].
    #[inline]
    pub fn irq_count(&self) -> u64 {
        device_irq_count(self.irq_slot)
    }

    /// Total TX frames dropped due to DMA ring exhaustion.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.nic.tx_drops()
    }

    /// Currently active IPv4 address (either DHCPv4 lease or static fallback).
    #[inline]
    pub const fn leased_ip(&self) -> Option<Ipv4Cidr> {
        self.leased_ip
    }

    /// Returns `true` if the active IPv4 address came from the static fallback.
    #[inline]
    pub const fn is_fallback_ip(&self) -> bool {
        self.using_fallback
    }

    /// Polls the NIC, advances `smoltcp`, drives the DHCPv4 client state
    /// machine, and activates the optional static IPv4 fallback if configured.
    pub fn poll(&mut self) -> NetPollOutcome {
        let uptime_ms = now().as_nanos() / 1_000_000;
        let ts = SmolInstant::from_millis(uptime_ms as i64);
        let activity = self.iface.poll(ts, &mut self.nic, &mut self.sockets);
        let mut ip_change = None;

        if let Some(event) = self
            .sockets
            .get_mut::<dhcpv4::Socket<'_>>(self.dhcp_handle)
            .poll()
        {
            match event {
                DhcpEvent::Configured(cfg) => {
                    self.iface.update_ip_addrs(|addrs| {
                        addrs.clear();
                        let _ = addrs.push(IpCidr::Ipv4(cfg.address));
                    });
                    if let Some(router) = cfg.router {
                        let _ = self.iface.routes_mut().add_default_ipv4_route(router);
                    }
                    self.leased_ip = Some(cfg.address);
                    self.using_fallback = false;
                    ip_change = Some(IpChange::DhcpConfigured {
                        cidr: cfg.address,
                        router: cfg.router,
                    });
                }
                DhcpEvent::Deconfigured => {
                    self.iface.update_ip_addrs(|addrs| addrs.clear());
                    self.iface.routes_mut().remove_default_ipv4_route();
                    self.leased_ip = None;
                    self.using_fallback = false;
                    ip_change = Some(IpChange::DhcpDeconfigured);
                }
            }
        }

        if self.leased_ip.is_none()
            && let Some(fb) = self.fallback_ipv4
            && Duration::from_millis(uptime_ms) >= fb.after
        {
            self.iface.update_ip_addrs(|addrs| {
                addrs.clear();
                let _ = addrs.push(IpCidr::Ipv4(fb.cidr));
            });
            if let Some(gw) = fb.gateway {
                let _ = self.iface.routes_mut().add_default_ipv4_route(gw);
            }
            self.leased_ip = Some(fb.cidr);
            self.using_fallback = true;
            ip_change = Some(IpChange::StaticFallback {
                cidr: fb.cidr,
                router: fb.gateway,
            });
        }

        NetPollOutcome {
            uptime_ms,
            socket_changed: matches!(activity, PollResult::SocketStateChanged),
            ip_change,
        }
    }

    /// Immediately flushes queued outbound TCP/UDP frames onto the NIC DMA TX
    /// ring, returning `(uptime_ms, socket_changed)`.
    pub fn flush(&mut self) -> (u64, bool) {
        let flush_ms = now().as_nanos() / 1_000_000;
        let ts = SmolInstant::from_millis(flush_ms as i64);
        let res = self.iface.poll(ts, &mut self.nic, &mut self.sockets);
        (flush_ms, matches!(res, PollResult::SocketStateChanged))
    }

    /// Parks the calling [`glommio_metal_runtime::MetalExecutor`] until either:
    ///
    /// - an MSI-X RX interrupt arrives on [`Self::irq_slot`] (zero-polling,
    ///   sub-100 us wake latency),
    /// - `smoltcp`'s next internal retransmit/timer deadline expires, or
    /// - `max_budget` elapses.
    ///
    /// Falls back cleanly to bounded timer sleeps (`poll_fallback_interval`)
    /// when running on a NIC without MSI-X. Always disarms NIC RX interrupts
    /// via an RAII drop guard even if this future is cancelled.
    pub async fn wait_for_activity(&mut self, max_budget: Duration) {
        let now_ms = now().as_nanos() / 1_000_000;
        let ts = SmolInstant::from_millis(now_ms as i64);
        let mut budget = max_budget;
        if let Some(smol_delay) = self.iface.poll_delay(ts, &self.sockets) {
            budget = budget.min(Duration::from_micros(smol_delay.total_micros()));
        }

        if budget.is_zero() {
            yield_now().await;
            return;
        }

        if self.nic.msix_enabled() {
            let slot = self.irq_slot;
            let _disarm = DisarmOnDrop(&self.nic);
            let _ = timeout(
                budget,
                wait_for_device_irq(slot, || {
                    self.nic.arm_rx_irq();
                    self.nic.has_rx_pending()
                }),
            )
            .await;
        } else {
            sleep(budget.min(self.poll_fallback_interval)).await;
        }
    }
}
