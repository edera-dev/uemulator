//! What the 82574 does to a packet the driver queued before it leaves: TCP segmentation and the
//! IP and TCP/UDP checksums a context descriptor asks for (82574 datasheet 7.3.4-7.3.6), done in
//! full here so the host always gets ordinary frames, whatever it declared it takes.
//!
//! The driver leaves in the TCP/UDP checksum field the pseudo-header sum, complemented back to a
//! plain sum, and with TSO without the length: the device adds each segment's length to it.

#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;

use super::super::vnet::ones_complement_sum;

/// TUCMD in a context descriptor.
pub(crate) const TUCMD_TCP: u8 = 1;
pub(crate) const TUCMD_IPV4: u8 = 1 << 1;
/// Only the data descriptor's DCMD.TSE turns segmentation on; drivers set this as well.
#[cfg(test)]
pub(crate) const TUCMD_SEGMENT: u8 = 1 << 2;

const IPV4_TOTAL_LENGTH: usize = 2;
const IPV4_IDENTIFICATION: usize = 4;
const IPV6_PAYLOAD_LENGTH: usize = 4;
const IPV6_HEADER_BYTES: usize = 40;
const TCP_SEQUENCE: usize = 4;
const TCP_FLAGS: usize = 13;
const TCP_FIN: u8 = 0x01;
const TCP_PUSH: u8 = 0x08;
const UDP_LENGTH: usize = 4;
/// A UDP checksum that comes out zero is sent as all ones: zero means "none" (RFC 768).
const UDP_ZERO_CHECKSUM: u16 = 0xffff;

/// The last context descriptor's offsets and command (82574 7.2.10.1). An end offset of zero is
/// the end of the packet.
#[derive(Clone, Copy, Default, Debug, Snapshot)]
pub(crate) struct Context {
    pub ip_start: u8,
    pub ip_checksum_at: u8,
    pub ip_end: u16,
    pub l4_start: u8,
    pub l4_checksum_at: u8,
    pub l4_end: u16,
    pub command: u8,
    pub header_bytes: u8,
    pub segment_size: u16,
}

/// The offloads the packet's first data descriptor asked for.
#[derive(Clone, Copy, Default, Debug, Snapshot)]
pub(crate) struct Offloads {
    pub segment: bool,
    pub ip_checksum: bool,
    pub l4_checksum: bool,
}

fn get16(frame: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*frame.get(at)?, *frame.get(at + 1)?]))
}

fn put16(frame: &mut [u8], at: usize, value: u16) -> Option<()> {
    frame
        .get_mut(at..at + 2)?
        .copy_from_slice(&value.to_be_bytes());
    Some(())
}

/// The inclusive end of a checksummed span, as an exclusive one: zero runs to the frame's end.
fn span_end(end: u16, frame_bytes: usize) -> usize {
    if end == 0 {
        frame_bytes
    } else {
        (end as usize + 1).min(frame_bytes)
    }
}

fn ip_checksum(frame: &mut [u8], context: &Context) -> Option<()> {
    let start = context.ip_start as usize;
    let at = context.ip_checksum_at as usize;
    let end = span_end(context.ip_end, frame.len());
    put16(frame, at, 0)?;
    let sum = ones_complement_sum(0, frame.get(start..end)?);
    put16(frame, at, !sum)
}

/// Adds `length` (the segment's L4 bytes, which the driver left out with TSO) to the sum the
/// driver left in the checksum field, then sums the span over it.
fn l4_checksum(frame: &mut [u8], context: &Context, length: Option<u16>) -> Option<()> {
    let start = context.l4_start as usize;
    let at = context.l4_checksum_at as usize;
    let end = span_end(context.l4_end, frame.len());
    let mut initial = get16(frame, at)?;
    if let Some(length) = length {
        initial = ones_complement_sum(initial, &length.to_be_bytes());
    }
    put16(frame, at, 0)?;
    let sum = !ones_complement_sum(initial, frame.get(start..end)?);
    let tcp = context.command & TUCMD_TCP != 0;
    put16(
        frame,
        at,
        if sum == 0 && !tcp {
            UDP_ZERO_CHECKSUM
        } else {
            sum
        },
    )
}

/// The frames `packet` leaves as: itself with the checksums filled in, or with TSO one frame per
/// `segment_size` bytes of payload, each with the header's lengths, IPv4 identification, TCP
/// sequence number and flags fixed up. `None` for a packet whose offsets fall outside it.
pub(crate) fn frames(packet: &[u8], context: &Context, offloads: Offloads) -> Option<Vec<Vec<u8>>> {
    if !offloads.segment {
        let mut frame = packet.to_vec();
        if offloads.ip_checksum {
            ip_checksum(&mut frame, context)?;
        }
        if offloads.l4_checksum {
            l4_checksum(&mut frame, context, None)?;
        }
        return Some(vec![frame]);
    }
    let header_bytes = context.header_bytes as usize;
    let segment_size = context.segment_size as usize;
    if segment_size == 0 || header_bytes > packet.len() {
        return None;
    }
    let (header, payload) = packet.split_at(header_bytes);
    let ip_start = context.ip_start as usize;
    let l4_start = context.l4_start as usize;
    let tcp = context.command & TUCMD_TCP != 0;
    let ipv4 = context.command & TUCMD_IPV4 != 0;
    let first_sequence = if tcp {
        u32::from_be_bytes(
            header
                .get(l4_start + TCP_SEQUENCE..l4_start + TCP_SEQUENCE + 4)?
                .try_into()
                .ok()?,
        )
    } else {
        0
    };
    let first_identification = if ipv4 {
        get16(header, ip_start + IPV4_IDENTIFICATION)?
    } else {
        0
    };
    let chunks = payload.chunks(segment_size).count().max(1);
    let mut frames = Vec::with_capacity(chunks);
    for (index, chunk) in payload.chunks(segment_size).enumerate() {
        let mut frame = Vec::with_capacity(header_bytes + chunk.len());
        frame.extend_from_slice(header);
        frame.extend_from_slice(chunk);
        let last = index + 1 == chunks;
        if ipv4 {
            let total_length = (frame.len() - ip_start) as u16;
            put16(&mut frame, ip_start + IPV4_TOTAL_LENGTH, total_length)?;
            put16(
                &mut frame,
                ip_start + IPV4_IDENTIFICATION,
                first_identification.wrapping_add(index as u16),
            )?;
        } else {
            let length = frame.len().checked_sub(ip_start + IPV6_HEADER_BYTES)?;
            put16(&mut frame, ip_start + IPV6_PAYLOAD_LENGTH, length as u16)?;
        }
        if tcp {
            let sequence = first_sequence.wrapping_add((index * segment_size) as u32);
            frame
                .get_mut(l4_start + TCP_SEQUENCE..l4_start + TCP_SEQUENCE + 4)?
                .copy_from_slice(&sequence.to_be_bytes());
            if !last {
                *frame.get_mut(l4_start + TCP_FLAGS)? &= !(TCP_FIN | TCP_PUSH);
            }
        } else {
            let udp_length = frame.len().checked_sub(l4_start)? as u16;
            put16(&mut frame, l4_start + UDP_LENGTH, udp_length)?;
        }
        if offloads.ip_checksum && ipv4 {
            ip_checksum(&mut frame, context)?;
        }
        if offloads.l4_checksum {
            let length = frame.len().checked_sub(l4_start)? as u16;
            // A segment's span runs to its own end, whatever end the context gave.
            let segment_context = Context {
                l4_end: 0,
                ..*context
            };
            l4_checksum(&mut frame, &segment_context, Some(length))?;
        }
        frames.push(frame);
    }
    if frames.is_empty() {
        // A TSO packet with no payload goes out as its header.
        frames.push(header.to_vec());
    }
    Some(frames)
}
