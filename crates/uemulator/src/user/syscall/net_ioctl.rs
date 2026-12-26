//! `ioctl` on sockets: what is in their queues, and the interface questions of `ifconfig`.

use super::SyscallResult;
use super::net::socket_of;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::user::errno::Errno;
use crate::user::file::O_NONBLOCK;
use crate::user::kernel::Kernel;
use crate::user::network::{InterfaceAddress, NetworkInterface, SocketAddress};
use crate::user::socket::netlink::{hardware_type, interface_flags};
use crate::user::socket::{AF_INET, Backend};
use crate::user::task::Task;

const FIONREAD: u32 = 0x541b;
/// Also TIOCOUTQ.
const SIOCOUTQ: u32 = 0x5411;
const FIONBIO: u32 = 0x5421;
const FIONCLEX: u32 = 0x5450;
const FIOCLEX: u32 = 0x5451;
const SIOCGIFNAME: u32 = 0x8910;
const SIOCGIFCONF: u32 = 0x8912;
const SIOCGIFFLAGS: u32 = 0x8913;
const SIOCGIFADDR: u32 = 0x8915;
const SIOCGIFBRDADDR: u32 = 0x8919;
const SIOCGIFNETMASK: u32 = 0x891b;
const SIOCGIFMTU: u32 = 0x8921;
const SIOCGIFHWADDR: u32 = 0x8927;
const SIOCGIFINDEX: u32 = 0x8933;

/// `struct ifreq`: a name and a union.
const REQUEST_BYTES: usize = 40;
const NAME_BYTES: usize = 16;
const INET_ADDRESS_BYTES: usize = 16;

impl Kernel {
    pub(super) fn sys_socket_ioctl(
        &mut self,
        task: &Task,
        fd: u64,
        request: u64,
        at: u64,
    ) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        let backend = socket_of(&file)?.backend();
        match request as u32 {
            FIONREAD => {
                let count = match backend {
                    Backend::Host(host) => host.socket.available()?,
                    Backend::Unix(endpoint) => endpoint.available(),
                    Backend::Netlink(netlink) => netlink.available(),
                };
                self.write(task, at, &(count as u32).to_le_bytes())?;
            }
            SIOCOUTQ => {
                let count = match backend {
                    Backend::Host(host) => host.socket.unsent()?,
                    Backend::Unix(endpoint) => endpoint.unsent(),
                    Backend::Netlink(_) => 0,
                };
                self.write(task, at, &(count as u32).to_le_bytes())?;
            }
            FIONBIO => {
                let flag = match self.read_u32(task, at)? {
                    0 => 0,
                    _ => O_NONBLOCK,
                };
                file.set_flags(file.flags() & !O_NONBLOCK | flag);
            }
            change @ (FIOCLEX | FIONCLEX) => {
                let mut files = task.files.lock().unwrap();
                files.descriptor_mut(fd as u32)?.close_on_exec = change == FIOCLEX;
            }
            SIOCGIFCONF => self.list_interfaces(task, at)?,
            request @ (SIOCGIFNAME | SIOCGIFFLAGS | SIOCGIFADDR | SIOCGIFBRDADDR
            | SIOCGIFNETMASK | SIOCGIFMTU | SIOCGIFHWADDR | SIOCGIFINDEX) => {
                let mut bytes = [0; REQUEST_BYTES];
                self.read(task, at, &mut bytes)?;
                self.describe_interface(request, &mut bytes)?;
                self.write(task, at, &bytes)?;
            }
            other => {
                self.host
                    .log(&format!("socket ioctl {other:#x} is not implemented"));
                return Err(Errno::ENOTTY.into());
            }
        }
        Ok(0)
    }

    /// The IPv4 addresses, one `struct ifreq` each, for a `struct ifconf`.
    fn list_interfaces(&mut self, task: &Task, at: u64) -> Result<(), Errno> {
        let size = self.read_u32(task, at)?;
        let buffer = self.read_u64(task, at.wrapping_add(8))?;
        if size > i32::MAX as u32 {
            return Err(Errno::EINVAL);
        }
        let mut list = Vec::new();
        for interface in self.host.network_interfaces() {
            for address in interface.addresses.iter().filter_map(inet_address) {
                let mut entry = [0; REQUEST_BYTES];
                put_name(&mut entry, &interface);
                put_address(&mut entry, address);
                list.extend_from_slice(&entry);
            }
        }
        // Without a buffer the question is how long one has to be.
        if buffer != 0 {
            let room = size as usize / REQUEST_BYTES * REQUEST_BYTES;
            list.truncate(room);
            self.write(task, buffer, &list)?;
        }
        self.write(task, at, &(list.len() as u32).to_le_bytes())
    }

    fn describe_interface(
        &mut self,
        request: u32,
        bytes: &mut [u8; REQUEST_BYTES],
    ) -> Result<(), Errno> {
        let interfaces = self.host.network_interfaces();
        let index = i32::from_le_bytes([
            bytes[NAME_BYTES],
            bytes[NAME_BYTES + 1],
            bytes[NAME_BYTES + 2],
            bytes[NAME_BYTES + 3],
        ]);
        let name = bytes[..NAME_BYTES]
            .split(|&byte| byte == 0)
            .next()
            .unwrap_or_default();
        let interface = interfaces
            .iter()
            .find(|interface| match request {
                SIOCGIFNAME => interface.index as i32 == index,
                _ => interface.name == name,
            })
            .ok_or(Errno::ENODEV)?;
        if request == SIOCGIFNAME {
            put_name(bytes, interface);
            return Ok(());
        }
        let mut put = |value: &[u8]| {
            bytes[NAME_BYTES..NAME_BYTES + value.len()].copy_from_slice(value);
        };
        match request {
            SIOCGIFFLAGS => put(&(interface_flags(interface) as u16).to_le_bytes()),
            SIOCGIFMTU => put(&interface.mtu.to_le_bytes()),
            SIOCGIFINDEX => put(&interface.index.to_le_bytes()),
            SIOCGIFHWADDR => {
                put(&hardware_type(interface).to_le_bytes());
                let address = interface.hardware_address.unwrap_or_default();
                bytes[NAME_BYTES + 2..][..address.len()].copy_from_slice(&address);
            }
            _ => {
                let (entry, address) = interface
                    .addresses
                    .iter()
                    .find_map(|entry| Some((entry, inet_address(entry)?)))
                    .ok_or(Errno::EADDRNOTAVAIL)?;
                put_address(
                    bytes,
                    match request {
                        SIOCGIFADDR => address,
                        SIOCGIFBRDADDR => entry.broadcast.unwrap_or_default(),
                        _ => netmask(entry.prefix_bits),
                    },
                );
            }
        }
        Ok(())
    }
}

fn inet_address(entry: &InterfaceAddress) -> Option<[u8; 4]> {
    match entry.address {
        SocketAddress::Inet { address, .. } => Some(address),
        _ => None,
    }
}

fn netmask(prefix_bits: u8) -> [u8; 4] {
    u32::MAX
        .checked_shl(u32::BITS.saturating_sub(prefix_bits as u32))
        .unwrap_or(0)
        .to_be_bytes()
}

fn put_name(bytes: &mut [u8; REQUEST_BYTES], interface: &NetworkInterface) {
    let count = interface.name.len().min(NAME_BYTES - 1);
    bytes[..NAME_BYTES].fill(0);
    bytes[..count].copy_from_slice(&interface.name[..count]);
}

/// A `struct sockaddr_in` in the union.
fn put_address(bytes: &mut [u8; REQUEST_BYTES], address: [u8; 4]) {
    let entry = &mut bytes[NAME_BYTES..NAME_BYTES + INET_ADDRESS_BYTES];
    entry.fill(0);
    entry[..2].copy_from_slice(&AF_INET.to_le_bytes());
    entry[4..8].copy_from_slice(&address);
}
