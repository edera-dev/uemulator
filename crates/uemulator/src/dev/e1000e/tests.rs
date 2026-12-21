use super::*;
use crate::dev::guestmem::test_mem;

const RAM_BYTES: usize = 1 << 20;
const TRANSMIT_RING: u64 = 0x1000;
const RECEIVE_RING: u64 = 0x2000;
const RING_DESCRIPTORS: u32 = 16;
const TRANSMIT_DATA: u64 = 0x1_0000;
const RECEIVE_BUFFERS: u64 = 0x4_0000;
const RECEIVE_BUFFER_STRIDE: u64 = 0x1000;
const MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
const PEER: [u8; 6] = [0x52, 0x54, 0x00, 0xab, 0xcd, 0xef];
const ETHERTYPE_IPV4: u16 = 0x0800;
const ETHERNET_HEADER: usize = 14;
const IPV4_HEADER: usize = 20;
const TCP_HEADER: usize = 20;
const IP_PROTOCOL_TCP: u8 = 6;

struct Rig {
    ram: Vec<u8>,
    nic: E1000e,
    net: NetHandle,
    transmit_tail: u32,
}

impl Rig {
    fn new() -> Rig {
        let net = NetHandle::default();
        Rig {
            ram: vec![0; RAM_BYTES],
            nic: E1000e::new(MAC, net.clone()),
            net,
            transmit_tail: 0,
        }
    }

    fn read(&mut self, offset: usize) -> u32 {
        self.nic.mmio_read(offset)
    }

    fn write(&mut self, offset: usize, value: u32) {
        let mut mem = test_mem(&mut self.ram);
        self.nic.mmio_write(offset, value, &mut mem);
    }

    fn put(&mut self, at: u64, bytes: &[u8]) {
        self.ram[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
    }

    fn get(&self, at: u64, length: usize) -> &[u8] {
        &self.ram[at as usize..at as usize + length]
    }

    fn mdic_read(&mut self, phy: u32, register: u32) -> u32 {
        self.write(
            MDIC,
            MDIC_OP_READ | phy << MDIC_PHY_SHIFT | register << MDIC_REGISTER_SHIFT,
        );
        self.read(MDIC)
    }

    fn start_transmit(&mut self) {
        self.write(TDBAL, TRANSMIT_RING as u32);
        self.write(TDLEN, RING_DESCRIPTORS * DESCRIPTOR_BYTES as u32);
        self.write(TCTL, TCTL_ENABLE);
    }

    /// Writes a descriptor at the tail and moves the tail past it, unless `hold`.
    fn queue_descriptor(&mut self, descriptor: [u8; 16], hold: bool) {
        let at = TRANSMIT_RING + self.transmit_tail as u64 * DESCRIPTOR_BYTES;
        self.put(at, &descriptor);
        self.transmit_tail = (self.transmit_tail + 1) % RING_DESCRIPTORS;
        if !hold {
            self.write(TDT, self.transmit_tail);
        }
    }

    /// Posts every descriptor but one to a ring whose buffers are `RECEIVE_BUFFER_STRIDE` apart.
    fn start_receive(&mut self, control: u32) {
        for index in 0..RING_DESCRIPTORS as u64 {
            let buffer = RECEIVE_BUFFERS + index * RECEIVE_BUFFER_STRIDE;
            self.put(
                RECEIVE_RING + index * DESCRIPTOR_BYTES,
                &buffer.to_le_bytes(),
            );
        }
        self.write(RDBAL, RECEIVE_RING as u32);
        self.write(RDLEN, RING_DESCRIPTORS * DESCRIPTOR_BYTES as u32);
        self.write(RDT, RING_DESCRIPTORS - 1);
        self.write(RCTL, control | RCTL_ENABLE);
    }

    fn poll(&mut self) {
        let mut mem = test_mem(&mut self.ram);
        self.nic.poll(&mut mem);
    }

    fn receive_descriptor(&self, index: u64) -> &[u8] {
        self.get(
            RECEIVE_RING + index * DESCRIPTOR_BYTES,
            DESCRIPTOR_BYTES as usize,
        )
    }
}

fn legacy_descriptor(address: u64, length: u16, command: u8) -> [u8; 16] {
    let mut descriptor = [0u8; 16];
    descriptor[..8].copy_from_slice(&address.to_le_bytes());
    descriptor[8..10].copy_from_slice(&length.to_le_bytes());
    descriptor[11] = command;
    descriptor
}

fn context_descriptor(context: Context, payload_bytes: u32) -> [u8; 16] {
    let mut descriptor = [0u8; 16];
    descriptor[0] = context.ip_start;
    descriptor[1] = context.ip_checksum_at;
    descriptor[2..4].copy_from_slice(&context.ip_end.to_le_bytes());
    descriptor[4] = context.l4_start;
    descriptor[5] = context.l4_checksum_at;
    descriptor[6..8].copy_from_slice(&context.l4_end.to_le_bytes());
    let dword2 = payload_bytes | DESCRIPTOR_TYPE_CONTEXT << DESCRIPTOR_TYPE_SHIFT;
    descriptor[8..12].copy_from_slice(&dword2.to_le_bytes());
    descriptor[11] = context.command | COMMAND_EXTENSION;
    descriptor[13] = context.header_bytes;
    descriptor[14..16].copy_from_slice(&context.segment_size.to_le_bytes());
    descriptor
}

fn data_descriptor(address: u64, length: u32, command: u8, options: u8) -> [u8; 16] {
    let mut descriptor = [0u8; 16];
    descriptor[..8].copy_from_slice(&address.to_le_bytes());
    let dword2 = length | DESCRIPTOR_TYPE_DATA << DESCRIPTOR_TYPE_SHIFT;
    descriptor[8..12].copy_from_slice(&dword2.to_le_bytes());
    descriptor[11] = command | COMMAND_EXTENSION;
    descriptor[13] = options;
    descriptor
}

fn ethernet(destination: [u8; 6], ethertype: u16, payload: &[u8]) -> Vec<u8> {
    let mut frame = destination.to_vec();
    frame.extend_from_slice(&PEER);
    frame.extend_from_slice(&ethertype.to_be_bytes());
    frame.extend_from_slice(payload);
    frame
}

const SOURCE_IP: [u8; 4] = [10, 0, 2, 15];
const DESTINATION_IP: [u8; 4] = [10, 0, 2, 2];

/// The pseudo-header sum Linux leaves in the TCP checksum field: with the TCP length, or
/// without it for TSO.
fn pseudo_header_sum(tcp_bytes: Option<u16>) -> u16 {
    let mut pseudo = Vec::new();
    pseudo.extend_from_slice(&SOURCE_IP);
    pseudo.extend_from_slice(&DESTINATION_IP);
    pseudo.extend_from_slice(&[0, IP_PROTOCOL_TCP]);
    pseudo.extend_from_slice(&tcp_bytes.unwrap_or(0).to_be_bytes());
    ones_complement_sum(0, &pseudo)
}

/// An Ethernet/IPv4/TCP frame with `payload`, PSH and FIN set, checksums left as a driver
/// offloading them would.
fn tcp_frame(payload: &[u8], for_segmentation: bool) -> Vec<u8> {
    let mut ip = vec![0u8; IPV4_HEADER];
    ip[0] = 0x45;
    let total = (IPV4_HEADER + TCP_HEADER + payload.len()) as u16;
    ip[2..4].copy_from_slice(&total.to_be_bytes());
    ip[4..6].copy_from_slice(&0x1000u16.to_be_bytes());
    ip[8] = 64;
    ip[9] = IP_PROTOCOL_TCP;
    ip[12..16].copy_from_slice(&SOURCE_IP);
    ip[16..20].copy_from_slice(&DESTINATION_IP);
    let mut tcp = vec![0u8; TCP_HEADER];
    tcp[0..2].copy_from_slice(&1234u16.to_be_bytes());
    tcp[2..4].copy_from_slice(&80u16.to_be_bytes());
    tcp[4..8].copy_from_slice(&0x0100_0000u32.to_be_bytes());
    tcp[12] = 5 << 4;
    tcp[13] = 0x18 | 0x01;
    let length = (!for_segmentation).then_some((TCP_HEADER + payload.len()) as u16);
    tcp[16..18].copy_from_slice(&pseudo_header_sum(length).to_be_bytes());
    let mut packet = ip;
    packet.extend_from_slice(&tcp);
    packet.extend_from_slice(payload);
    ethernet(MAC, ETHERTYPE_IPV4, &packet)
}

fn checksums_hold(frame: &[u8]) -> bool {
    let ip = &frame[ETHERNET_HEADER..];
    let ip_ok = ones_complement_sum(0, &ip[..IPV4_HEADER]) == 0xffff;
    let tcp = &ip[IPV4_HEADER..u16::from_be_bytes([ip[2], ip[3]]) as usize];
    let tcp_ok = ones_complement_sum(pseudo_header_sum(Some(tcp.len() as u16)), tcp) == 0xffff;
    ip_ok && tcp_ok
}

fn offload_context(segment_size: u16, segment: bool) -> Context {
    let ip_start = ETHERNET_HEADER as u8;
    let l4_start = (ETHERNET_HEADER + IPV4_HEADER) as u8;
    Context {
        ip_start,
        ip_checksum_at: ip_start + 10,
        ip_end: l4_start as u16 - 1,
        l4_start,
        l4_checksum_at: l4_start + 16,
        l4_end: 0,
        command: transmit::TUCMD_TCP
            | transmit::TUCMD_IPV4
            | if segment { transmit::TUCMD_SEGMENT } else { 0 },
        header_bytes: l4_start + TCP_HEADER as u8,
        segment_size,
    }
}

#[test]
fn the_eeprom_checks_out_and_the_receive_address_comes_from_it() {
    let mut rig = Rig::new();
    let sum = (0..EEPROM_WORDS as u32).fold(0u16, |sum, word| {
        rig.write(EERD, EEPROM_START | word << EEPROM_ADDRESS_SHIFT);
        let value = rig.read(EERD);
        assert_ne!(value & EEPROM_DONE, 0);
        sum.wrapping_add((value >> EEPROM_DATA_SHIFT) as u16)
    });
    assert_eq!(sum, EEPROM_CHECKSUM_TARGET);
    rig.write(EERD, EEPROM_START);
    assert_eq!(rig.read(EERD) >> EEPROM_DATA_SHIFT, 0x5452);
    assert_eq!(rig.read(RAL0), 0x1200_5452);
    assert_eq!(rig.read(RAH0), 0x5634 | RAH_VALID);
    assert_ne!(rig.read(EECD) & EECD_AUTO_READ_DONE, 0);
    rig.write(EECD, EECD_REQUEST);
    assert_ne!(rig.read(EECD) & EECD_GRANT, 0);
    assert_ne!(rig.read(EEMNGCTL) & EEMNGCTL_CONFIG_DONE, 0);
}

#[test]
fn the_phy_is_a_bme1000_with_its_link_up() {
    let mut rig = Rig::new();
    assert_eq!(
        rig.mdic_read(PHY_ADDRESS, PHY_ID_1 as u32) & MDIC_DATA_MASK,
        0x0141
    );
    assert_eq!(
        rig.mdic_read(PHY_ADDRESS, PHY_ID_2 as u32) & MDIC_DATA_MASK,
        0x0cb1
    );
    let status = rig.mdic_read(PHY_ADDRESS, PHY_STATUS as u32);
    assert_ne!(status & MDIC_READY, 0);
    assert_ne!(status & (1 << 2), 0, "link up");
    assert_ne!(
        rig.mdic_read(2, PHY_STATUS as u32) & MDIC_ERROR,
        0,
        "nobody at address 2"
    );
    rig.write(
        MDIC,
        MDIC_OP_WRITE | PHY_ADDRESS << MDIC_PHY_SHIFT | 0x8000 | 0x1140,
    );
    assert_eq!(
        rig.mdic_read(PHY_ADDRESS, PHY_CONTROL as u32) & MDIC_DATA_MASK,
        0x1140,
        "reset self-clears"
    );
    let status = rig.read(STATUS);
    assert_eq!(
        status & (STATUS_LINK_UP | STATUS_FULL_DUPLEX | STATUS_SPEED_1000),
        STATUS_LINK_UP | STATUS_FULL_DUPLEX | STATUS_SPEED_1000
    );
}

#[test]
fn a_reset_clears_the_registers_and_the_master_disable_shows_in_status() {
    let mut rig = Rig::new();
    assert_ne!(rig.read(STATUS) & STATUS_GIO_MASTER_ENABLE, 0);
    rig.write(CTRL, CTRL_GIO_MASTER_DISABLE);
    assert_eq!(rig.read(STATUS) & STATUS_GIO_MASTER_ENABLE, 0);
    rig.write(IMS, INTERRUPT_RECEIVE_TIMER);
    rig.write(RAL0 + 8, 0x1234);
    rig.write(CTRL, CTRL_RESET);
    assert_eq!(rig.read(CTRL) & CTRL_RESET, 0);
    assert_eq!(rig.read(IMS), 0);
    assert_eq!(rig.read(RAL0 + 8), 0);
    assert_eq!(rig.read(RAH0) & RAH_VALID, RAH_VALID);
}

#[test]
fn icr_reports_an_asserted_interrupt_and_clears_when_read() {
    let mut rig = Rig::new();
    rig.write(ICS, INTERRUPT_RECEIVE_TIMER);
    assert!(!rig.nic.interrupt_asserted());
    rig.write(IMS, INTERRUPT_RECEIVE_TIMER);
    assert!(rig.nic.interrupt_asserted());
    // Also the link change E1000e::new does not raise; only link_up does.
    assert_eq!(rig.read(ICR), INTERRUPT_RECEIVE_TIMER | INTERRUPT_ASSERTED);
    assert_eq!(rig.read(ICR), 0);
    assert!(!rig.nic.interrupt_asserted());
    rig.write(ICS, INTERRUPT_TRANSMIT_DONE);
    rig.write(IMC, u32::MAX);
    assert_eq!(
        rig.read(ICR),
        INTERRUPT_TRANSMIT_DONE,
        "masked: no ASSERTED, but cleared"
    );
    assert_eq!(rig.read(ICR), 0);
}

#[test]
fn a_legacy_descriptor_sends_its_frame_and_reports_done() {
    let mut rig = Rig::new();
    rig.start_transmit();
    let frame = ethernet(PEER, 0x88b5, &[7u8; 50]);
    rig.put(TRANSMIT_DATA, &frame);
    rig.queue_descriptor(
        legacy_descriptor(
            TRANSMIT_DATA,
            frame.len() as u16,
            COMMAND_END_OF_PACKET | COMMAND_REPORT_STATUS,
        ),
        false,
    );
    assert_eq!(rig.net.try_recv_frame(), Some(frame));
    assert_eq!(
        rig.get(TRANSMIT_RING + 12, 1)[0] & STATUS_DESCRIPTOR_DONE,
        1
    );
    assert_eq!(rig.read(TDH), 1);
    assert_eq!(
        rig.read(ICR) & (INTERRUPT_TRANSMIT_DONE | INTERRUPT_TRANSMIT_EMPTY),
        INTERRUPT_TRANSMIT_DONE | INTERRUPT_TRANSMIT_EMPTY
    );
    assert_eq!(rig.read(GPTC), 1);
    assert_eq!(rig.read(GPTC), 0, "statistics clear when read");
}

#[test]
fn a_packet_over_several_descriptors_waits_for_its_end() {
    let mut rig = Rig::new();
    rig.start_transmit();
    let frame = ethernet(PEER, 0x88b5, &[9u8; 100]);
    rig.put(TRANSMIT_DATA, &frame);
    rig.queue_descriptor(legacy_descriptor(TRANSMIT_DATA, 40, 0), false);
    assert_eq!(rig.net.try_recv_frame(), None);
    rig.queue_descriptor(
        legacy_descriptor(
            TRANSMIT_DATA + 40,
            frame.len() as u16 - 40,
            COMMAND_END_OF_PACKET,
        ),
        false,
    );
    assert_eq!(rig.net.try_recv_frame(), Some(frame));
}

#[test]
fn checksum_offload_fills_in_the_ip_and_tcp_checksums() {
    let mut rig = Rig::new();
    rig.start_transmit();
    let frame = tcp_frame(b"hello, checksums", false);
    rig.put(TRANSMIT_DATA, &frame);
    rig.queue_descriptor(context_descriptor(offload_context(0, false), 0), true);
    rig.queue_descriptor(
        data_descriptor(
            TRANSMIT_DATA,
            frame.len() as u32,
            COMMAND_END_OF_PACKET,
            POPTS_IP_CHECKSUM | POPTS_L4_CHECKSUM,
        ),
        false,
    );
    let sent = rig.net.try_recv_frame().unwrap();
    assert_eq!(sent.len(), frame.len());
    assert!(checksums_hold(&sent));
}

#[test]
fn tso_cuts_the_payload_into_segments_with_their_own_headers() {
    let mut rig = Rig::new();
    rig.start_transmit();
    const SEGMENT: u16 = 1000;
    let payload: Vec<u8> = (0..2500u32).map(|index| index as u8).collect();
    let frame = tcp_frame(&payload, true);
    rig.put(TRANSMIT_DATA, &frame);
    let context = offload_context(SEGMENT, true);
    rig.queue_descriptor(context_descriptor(context, payload.len() as u32), true);
    // Header and payload in separate descriptors, as Linux queues them.
    let header = context.header_bytes as u32;
    rig.queue_descriptor(
        data_descriptor(
            TRANSMIT_DATA,
            header,
            COMMAND_SEGMENT,
            POPTS_IP_CHECKSUM | POPTS_L4_CHECKSUM,
        ),
        true,
    );
    rig.queue_descriptor(
        data_descriptor(
            TRANSMIT_DATA + header as u64,
            frame.len() as u32 - header,
            COMMAND_SEGMENT | COMMAND_END_OF_PACKET,
            0,
        ),
        false,
    );
    let segments: Vec<Vec<u8>> = core::iter::from_fn(|| rig.net.try_recv_frame()).collect();
    assert_eq!(segments.len(), 3);
    for (index, segment) in segments.iter().enumerate() {
        assert!(checksums_hold(segment), "segment {index}");
        let ip = &segment[ETHERNET_HEADER..];
        let tcp = &ip[IPV4_HEADER..];
        let expected_payload =
            &payload[index * SEGMENT as usize..((index + 1) * SEGMENT as usize).min(payload.len())];
        assert_eq!(&tcp[TCP_HEADER..], expected_payload);
        assert_eq!(
            u16::from_be_bytes([ip[4], ip[5]]),
            0x1000 + index as u16,
            "IP id"
        );
        let sequence = u32::from_be_bytes(tcp[4..8].try_into().unwrap());
        assert_eq!(sequence, 0x0100_0000 + index as u32 * SEGMENT as u32);
        let last = index == 2;
        assert_eq!(tcp[13] & 0x09 != 0, last, "FIN and PSH only on the last");
    }
}

#[test]
fn a_frame_for_this_nic_lands_in_a_legacy_descriptor() {
    let mut rig = Rig::new();
    rig.start_receive(RCTL_STRIP_CRC);
    rig.write(IMS, INTERRUPT_RECEIVE_TIMER);
    let frame = ethernet(MAC, 0x88b5, &[3u8; 80]);
    rig.net.send_frame(&frame);
    rig.poll();
    assert_eq!(rig.get(RECEIVE_BUFFERS, frame.len()), &frame[..]);
    let descriptor = rig.receive_descriptor(0);
    assert_eq!(
        u16::from_le_bytes([descriptor[8], descriptor[9]]) as usize,
        frame.len()
    );
    assert_eq!(
        descriptor[12] as u32 & (RECEIVE_DONE | RECEIVE_END_OF_PACKET),
        RECEIVE_DONE | RECEIVE_END_OF_PACKET
    );
    assert_eq!(rig.read(RDH), 1);
    assert!(rig.nic.interrupt_asserted());
}

#[test]
fn extended_descriptors_take_the_writeback_layout_and_the_crc_when_not_stripped() {
    let mut rig = Rig::new();
    rig.write(RFCTL, RFCTL_EXTENDED);
    rig.start_receive(0);
    let frame = ethernet(MAC, 0x88b5, &[4u8; 60]);
    rig.net.send_frame(&frame);
    rig.poll();
    let descriptor = rig.receive_descriptor(0);
    let status = u32::from_le_bytes(descriptor[8..12].try_into().unwrap());
    assert_eq!(
        status & (RECEIVE_DONE | RECEIVE_END_OF_PACKET),
        RECEIVE_DONE | RECEIVE_END_OF_PACKET
    );
    let length = u16::from_le_bytes([descriptor[12], descriptor[13]]) as usize;
    assert_eq!(length, frame.len() + CRC_BYTES);
    let crc = crate::kv::crc32(&frame).to_le_bytes();
    assert_eq!(
        rig.get(RECEIVE_BUFFERS + frame.len() as u64, CRC_BYTES),
        &crc
    );
}

#[test]
fn the_filters_take_unicast_to_us_broadcast_and_listed_multicast_only() {
    let mut rig = Rig::new();
    rig.start_receive(RCTL_STRIP_CRC);
    rig.net.send_frame(&ethernet(PEER, 0x88b5, &[0; 46]));
    rig.net.send_frame(&ethernet([0xff; 6], 0x88b5, &[0; 46]));
    let multicast = [0x01, 0x00, 0x5e, 0x00, 0x00, 0xfb];
    rig.net.send_frame(&ethernet(multicast, 0x88b5, &[0; 46]));
    rig.poll();
    assert_eq!(rig.read(RDH), 0, "none taken without BAM or a table bit");
    let control = rig.read(RCTL);
    rig.write(RCTL, control | RCTL_BROADCAST);
    let bit = multicast_bit(&multicast, 0);
    rig.write(MTA + (bit / 32) * 4, 1 << (bit % 32));
    rig.net.send_frame(&ethernet([0xff; 6], 0x88b5, &[0; 46]));
    rig.net.send_frame(&ethernet(multicast, 0x88b5, &[0; 46]));
    rig.poll();
    assert_eq!(rig.read(RDH), 2);
}

#[test]
fn a_frame_waits_for_descriptors_and_spans_several_small_buffers() {
    let mut rig = Rig::new();
    // 256-byte buffers (BSIZE 11b), and no descriptor handed over yet.
    rig.start_receive(RCTL_STRIP_CRC | 3 << RCTL_BUFFER_SIZE_SHIFT);
    rig.write(RDT, 0);
    let frame = ethernet(MAC, 0x88b5, &[5u8; 586]);
    rig.net.send_frame(&frame);
    rig.poll();
    assert!(rig.net.has_pending(), "kept for later");
    rig.write(RDT, 5);
    assert!(!rig.net.has_pending());
    assert_eq!(rig.read(RDH), 3);
    for index in 0..3u64 {
        let descriptor = rig.receive_descriptor(index);
        let end = descriptor[12] as u32 & RECEIVE_END_OF_PACKET != 0;
        assert_eq!(end, index == 2);
        let chunk = &frame[index as usize * 256..((index as usize + 1) * 256).min(frame.len())];
        assert_eq!(
            rig.get(RECEIVE_BUFFERS + index * RECEIVE_BUFFER_STRIDE, chunk.len()),
            chunk
        );
    }
}

#[test]
fn a_host_tcp_segment_gets_its_checksum_finished_or_is_dropped_when_too_long() {
    let mut rig = Rig::new();
    rig.start_receive(RCTL_STRIP_CRC);
    let frame = tcp_frame(&[1u8; 100], false);
    rig.net.send_tcp_segment(&frame, 1460);
    rig.net.send_tcp_segment(&frame, 50);
    rig.poll();
    assert_eq!(rig.read(RDH), 1, "the second is longer than its MSS");
    assert!(checksums_hold_tcp_only(
        rig.get(RECEIVE_BUFFERS, frame.len())
    ));
}

/// The IP checksum of `tcp_frame` is left zero; only the TCP one is the host's to finish.
fn checksums_hold_tcp_only(frame: &[u8]) -> bool {
    let ip = &frame[ETHERNET_HEADER..];
    let tcp = &ip[IPV4_HEADER..u16::from_be_bytes([ip[2], ip[3]]) as usize];
    ones_complement_sum(pseudo_header_sum(Some(tcp.len() as u16)), tcp) == 0xffff
}

/// Both rings at the very top of the address space, where the next descriptor's address wraps.
#[test]
fn rings_that_run_off_the_end_of_the_address_space_do_nothing() {
    let mut rig = Rig::new();
    rig.start_transmit();
    rig.start_receive(RCTL_UNICAST_PROMISCUOUS);
    for (low, high, head) in [(TDBAL, TDBAH, TDH), (RDBAL, RDBAH, RDH)] {
        rig.write(low, u32::MAX);
        rig.write(high, u32::MAX);
        rig.write(head, 2);
    }
    rig.write(TDT, 4);
    rig.net.send_frame(&ethernet(MAC, ETHERTYPE_IPV4, &[0; 64]));
    rig.poll();
    assert!(rig.net.try_recv_frame().is_none());
}

#[test]
fn segmentation_with_any_offsets_never_panics() {
    let packet = tcp_frame(&[7; 300], true);
    let offsets = [0u8, 13, 14, 34, 50, 54, 55, 200, 255];
    for ip_start in offsets {
        for l4_start in offsets {
            for header_bytes in offsets {
                for command in 0..4 {
                    let context = Context {
                        ip_start,
                        l4_start,
                        header_bytes,
                        command,
                        ..offload_context(100, true)
                    };
                    let offloads = Offloads {
                        segment: true,
                        ip_checksum: true,
                        l4_checksum: true,
                    };
                    let _ = transmit::frames(&packet, &context, offloads);
                }
            }
        }
    }
}
