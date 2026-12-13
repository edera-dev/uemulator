use super::*;

fn record(kind: u32, words: &[u32], tail: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    encode(&mut out, kind, words, tail);
    out
}

fn decode_all(bytes: &[u8]) -> Vec<String> {
    let mut seen = Vec::new();
    for_each_command(bytes, |command| seen.push(format!("{command:?}")));
    seen
}

#[test]
fn every_kind_decodes_as_gpu_rs_lays_it_out() {
    let mut bytes = Vec::new();
    bytes.extend(record(RECORD_RESET, &[], &[]));
    bytes.extend(record(RECORD_CREATE_CONTEXT, &[3], b"kmscube"));
    bytes.extend(record(RECORD_ATTACH_RESOURCE, &[3, 7], &[]));
    bytes.extend(record(
        RECORD_CREATE_RESOURCE,
        &[7, 2, 2, 0x1_0000, 1280, 800, 1, 1, 0, 0, 1],
        &[],
    ));
    bytes.extend(record(
        RECORD_WRITE_RESOURCE,
        &[3, 7, 0, 1, 2, 0, 3, 4, 1],
        &[9, 8, 7],
    ));
    bytes.extend(record(
        RECORD_READ_RESOURCE,
        &[3, 7, 0, 0, 0, 0, 4, 4, 1, 0x89ab_cdef, 0x1234, 64, 0],
        &[],
    ));
    bytes.extend(record(RECORD_SUBMIT, &[3], &[1, 0, 0, 0]));
    bytes.extend(record(RECORD_SET_SCANOUT, &[0, 7, 0, 0, 1280, 800], &[]));
    bytes.extend(record(RECORD_FLUSH, &[7, 0, 0, 1280, 800], &[]));
    bytes.extend(record(RECORD_FENCE, &[5, 1], &[]));
    bytes.extend(record(RECORD_DETACH_RESOURCE, &[3, 7], &[]));
    bytes.extend(record(RECORD_DESTROY_RESOURCE, &[7], &[]));
    bytes.extend(record(RECORD_DESTROY_CONTEXT, &[3], &[]));

    let mut commands = Vec::new();
    for_each_command(&bytes, |command| commands.push(format!("{command:?}")));
    let expected = [
        format!("{:?}", Command::Reset),
        format!(
            "{:?}",
            Command::CreateContext {
                context: 3,
                name: b"kmscube"
            }
        ),
        format!(
            "{:?}",
            Command::AttachResource {
                context: 3,
                resource: 7
            }
        ),
        format!(
            "{:?}",
            Command::CreateResource(ResourceDescription {
                id: 7,
                target: 2,
                format: 2,
                bind: 0x1_0000,
                width: 1280,
                height: 800,
                depth: 1,
                array_size: 1,
                last_level: 0,
                samples: 0,
                flags: 1,
            })
        ),
        format!(
            "{:?}",
            Command::WriteResource {
                context: 3,
                resource: 7,
                level: 0,
                region: Region {
                    x: 1,
                    y: 2,
                    z: 0,
                    width: 3,
                    height: 4,
                    depth: 1
                },
                data: &[9, 8, 7],
            }
        ),
        format!(
            "{:?}",
            Command::ReadResource {
                context: 3,
                resource: 7,
                level: 0,
                region: Region {
                    x: 0,
                    y: 0,
                    z: 0,
                    width: 4,
                    height: 4,
                    depth: 1
                },
                token: 0x1234_89ab_cdef,
                bytes: 64,
            }
        ),
        format!(
            "{:?}",
            Command::Submit {
                context: 3,
                commands: &[1, 0, 0, 0]
            }
        ),
        format!(
            "{:?}",
            Command::SetScanout {
                scanout: 0,
                resource: 7,
                rect: Rect {
                    x: 0,
                    y: 0,
                    width: 1280,
                    height: 800
                },
            }
        ),
        format!(
            "{:?}",
            Command::Flush {
                resource: 7,
                rect: Rect {
                    x: 0,
                    y: 0,
                    width: 1280,
                    height: 800
                },
            }
        ),
        format!(
            "{:?}",
            Command::Fence {
                sequence: (1 << 32) | 5
            }
        ),
        format!(
            "{:?}",
            Command::DetachResource {
                context: 3,
                resource: 7
            }
        ),
        format!("{:?}", Command::DestroyResource { resource: 7 }),
        format!("{:?}", Command::DestroyContext { context: 3 }),
    ];
    assert_eq!(commands, expected);
}

#[test]
fn short_unknown_and_cut_records_are_skipped_without_losing_the_next() {
    let mut bytes = Vec::new();
    // A fence with one word of its two.
    bytes.extend(record(RECORD_FENCE, &[5], &[]));
    bytes.extend(record(99, &[1, 2, 3], &[]));
    bytes.extend(record(RECORD_FENCE, &[6, 0], &[]));
    assert_eq!(
        decode_all(&bytes),
        [format!("{:?}", Command::Fence { sequence: 6 })]
    );
    // A record whose length runs past the end stops decoding there.
    let mut cut = record(RECORD_FENCE, &[7, 0], &[]);
    cut.truncate(cut.len() - 1);
    assert!(decode_all(&cut).is_empty());
}

fn completions(bytes: &[u8]) -> Vec<(u32, Vec<u8>)> {
    let mut out = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let kind = word_at(rest, 0);
        let length = word_at(rest, 1) as usize;
        out.push((kind, rest[HEADER_BYTES..HEADER_BYTES + length].to_vec()));
        rest = &rest[HEADER_BYTES + length.next_multiple_of(WORD_BYTES)..];
    }
    out
}

#[test]
fn a_big_readback_goes_in_pieces_that_join_to_the_bytes() {
    let data: Vec<u8> = (0..READ_CHUNK_BYTES * 2 + 5).map(|at| at as u8).collect();
    let mut out = Vec::new();
    encode_completion(
        &mut out,
        &Completion::Read {
            token: 0x1_0000_0002,
            data: data.clone(),
        },
    );
    let records = completions(&out);
    let kinds: Vec<u32> = records.iter().map(|(kind, _)| *kind).collect();
    assert_eq!(
        kinds,
        [COMPLETION_READ_PART, COMPLETION_READ_PART, COMPLETION_READ]
    );
    let mut joined = Vec::new();
    for (_, payload) in &records {
        assert_eq!(payload[..8], [2, 0, 0, 0, 1, 0, 0, 0]);
        joined.extend_from_slice(&payload[8..]);
    }
    assert_eq!(joined, data);
}

#[test]
fn fences_and_empty_reads_are_one_record() {
    let mut out = Vec::new();
    encode_completion(&mut out, &Completion::Fence(9));
    encode_completion(
        &mut out,
        &Completion::Read {
            token: 4,
            data: Vec::new(),
        },
    );
    encode_completion(
        &mut out,
        &Completion::Read {
            token: 5,
            data: vec![1, 2, 3],
        },
    );
    assert_eq!(
        completions(&out),
        [
            (COMPLETION_FENCE, vec![9, 0, 0, 0, 0, 0, 0, 0]),
            (COMPLETION_READ, vec![4, 0, 0, 0, 0, 0, 0, 0]),
            (COMPLETION_READ, vec![5, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3]),
        ]
    );
}
