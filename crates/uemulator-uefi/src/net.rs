//! The guest's network card on the machine's own: frames move between the guest's virtio-net
//! device (`NetHandle`) and a firmware NIC (`EFI_SIMPLE_NETWORK_PROTOCOL`) from the poll hook.
//!
//! The guest takes the NIC's own MAC address, so the network sees one machine and the NIC's
//! unicast filter already passes the guest's frames: no promiscuous mode. The NIC is opened
//! exclusively, which disconnects the firmware's own network stack (MNP, IP4, PXE) from it;
//! otherwise that stack would consume received frames before the guest saw them.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use uefi::Handle;
use uefi::boot::{self, ScopedProtocol};
use uefi::proto::network::snp::{NetworkState, ReceiveFlags, SimpleNetwork};
use uemulator::NetHandle;

const ETHERNET_ADDRESS_BYTES: usize = 6;
/// Ethernet header plus a 1500-byte payload; what virtio-net hands over without offloads (the
/// app never enables them).
const MAX_FRAME_BYTES: usize = 1514;
/// Frames moved per direction per poll, so a flood cannot hold the vCPU in the poll hook.
const FRAMES_PER_POLL: usize = 64;
/// Transmit buffers the firmware may still own. Past this the oldest frames are dropped rather
/// than queued, as a full NIC queue would drop them.
const MAX_IN_FLIGHT: usize = 32;

pub struct FirmwareNic {
    snp: ScopedProtocol<SimpleNetwork>,
    mac: [u8; ETHERNET_ADDRESS_BYTES],
    /// Frames handed to `Transmit` that the firmware has not yet returned through `GetStatus`.
    /// The UEFI spec (Simple Network Protocol, Transmit) has the driver read the buffer until it
    /// is recycled, so it must not be freed or reused before then.
    in_flight: Vec<Box<[u8]>>,
    receive_buffer: Vec<u8>,
}

// Only the boot-services processor calls into it, from the poll hook (as `storage.rs` says for
// the disks).
unsafe impl Send for FirmwareNic {}

/// The SNP handles the firmware offers, in its order (`net=snp:N` counts in it).
pub fn nics() -> Vec<Handle> {
    boot::find_handles::<SimpleNetwork>().unwrap_or_default()
}

impl FirmwareNic {
    pub fn open(handle: Handle) -> Result<FirmwareNic, String> {
        let mut snp = boot::open_protocol_exclusive::<SimpleNetwork>(handle)
            .map_err(|e| format!("cannot take the network card: {e}"))?;
        // `Start` and `Initialize` fail when the firmware already did them; the state says
        // whether there is anything left to do.
        if snp.mode().state == NetworkState::STOPPED {
            snp.start()
                .map_err(|e| format!("network card start: {e}"))?;
        }
        if snp.mode().state == NetworkState::STARTED {
            snp.initialize(0, 0)
                .map_err(|e| format!("network card initialize: {e}"))?;
        }
        if (snp.mode().hw_address_size as usize) != ETHERNET_ADDRESS_BYTES {
            return Err("the network card is not Ethernet".into());
        }
        let wanted = ReceiveFlags::UNICAST
            | ReceiveFlags::BROADCAST
            // IPv6 neighbor discovery and mDNS need multicast; filtering it per group would mean
            // following the guest's joins.
            | ReceiveFlags::PROMISCUOUS_MULTICAST;
        let supported = ReceiveFlags::from_bits_truncate(snp.mode().receive_filter_mask);
        snp.receive_filters(wanted & supported, ReceiveFlags::empty(), false, None)
            .map_err(|e| format!("network card receive filters: {e}"))?;
        let mut mac = [0; ETHERNET_ADDRESS_BYTES];
        mac.copy_from_slice(&snp.mode().current_address.0[..ETHERNET_ADDRESS_BYTES]);
        let receive_size = (snp.mode().max_packet_size + snp.mode().media_header_size) as usize;
        Ok(FirmwareNic {
            snp,
            mac,
            in_flight: Vec::new(),
            receive_buffer: vec![0; receive_size.max(MAX_FRAME_BYTES)],
        })
    }

    /// The address the guest's card gets: the NIC's own.
    pub fn mac(&self) -> [u8; ETHERNET_ADDRESS_BYTES] {
        self.mac
    }

    /// Moves what is waiting in both directions.
    pub fn poll(&mut self, guest: &NetHandle) {
        self.recycle();
        for _ in 0..FRAMES_PER_POLL {
            let Some(frame) = guest.try_recv_frame() else {
                break;
            };
            self.transmit(frame);
        }
        for _ in 0..FRAMES_PER_POLL {
            match self
                .snp
                .receive(&mut self.receive_buffer, None, None, None, None)
            {
                Ok(len) => {
                    guest.send_frame(&self.receive_buffer[..len]);
                }
                // NOT_READY is "nothing waiting"; anything else is a frame lost, not a reason to
                // stop the machine.
                Err(_) => break,
            }
        }
    }

    fn transmit(&mut self, frame: Vec<u8>) {
        if self.in_flight.len() >= MAX_IN_FLIGHT {
            return;
        }
        let mut buffer = frame.into_boxed_slice();
        // Header size 0: the frame already carries its Ethernet header. A refusal (NOT_READY:
        // the NIC's queue is full) drops the frame, as a busy wire would.
        if self.snp.transmit(0, &mut buffer, None, None, None).is_ok() {
            self.in_flight.push(buffer);
        }
    }

    /// Frees the buffers the firmware is done with.
    fn recycle(&mut self) {
        while !self.in_flight.is_empty() {
            let Ok(Some(done)) = self.snp.get_recycled_transmit_buffer_status() else {
                return;
            };
            let done = done.as_ptr() as *const u8;
            self.in_flight.retain(|buffer| buffer.as_ptr() != done);
        }
    }
}
