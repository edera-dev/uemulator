# Guest-visible performance: syscalls, memory, disk, network

**Status:** implemented: two rounds of measurements and fixes, a third that checks the move of usernet's protocol code into the library, a fourth with scaled TCP windows, a fifth on the kernel's entry and exit instructions, a sixth for disk I/O with several vCPUs, and a seventh for NVMe, SATA, udisk images, the serial console and idle guests; "What bounds the rest, and what is left" lists the open items.

Round 1 (2026-10-31). Measured from inside an Alpine guest (`quick create perf-test --install alpine`, installed to disk, logs in as root by itself) with the tools in `hack/perf/guest/`:

- `ubench.c`: static guest binary. `sys` (raw `getppid`, 1-byte `read`+`write` on /dev/zero and /dev/null, vDSO `clock_gettime`), `mem` (musl `memcpy`/`memset` and hand-written `rep movsb`/`rep stosb` at 4K, 64K, 64M), `disk` (O_DIRECT 1M sequential write+fsync and read of a 512 MB file, then 4K random reads and writes), `net` (256 MB from and to the host, 1-byte TCP request/response), `randread` (200K 4K random reads, for profiling).
- `netsrv.py`: the host side on loopback (the guest's 10.0.2.2): HTTP for the binary and the three TCP peers.
- `drive.py`: boots the machine, runs a command file at the prompt (`SAMPLE=N` runs macOS `sample` on the emulator during line N), `ab.py`: interleaves binaries and prints medians.

```
x86_64-linux-musl-gcc -O2 -static -o target/perf-guest/ubench hack/perf/guest/ubench.c
python3 hack/perf/guest/netsrv.py &
hack/perf/guest/ab.py hack/perf/guest/all.txt 3 base=OLD_BINARY new=target/release/uemulator [-- --cpus 4]
```

The guest's clock follows the host's (realtime is the default), so its own timings are wall time; a `sleep 5` takes 4.94 s of host time. The host here (M3 Max) had another emulator using a full core the whole time, so absolute numbers moved by up to 10% between runs: only interleaved A/B medians are comparable, and single runs are not.

## Results

`ab.py`, medians, one vCPU (`perf-test` as created), 3 rounds:

| benchmark | before | after | |
|---|---:|---:|---:|
| syscall getppid, calls/s | 1.68M | 2.16M | 1.28x |
| syscall read+write 1B, calls/s | 1.15M | 1.50M | 1.31x |
| vDSO clock_gettime, calls/s | 7.18M | 8.82M | 1.23x |
| memset 4K / 64K / 64M, MB/s | 13.6K / 15.4K / 12.1K | 35.2K / 41.3K / 33.4K | 2.6-2.8x |
| rep movsb 4K, MB/s | 14.5K | 29.2K | 2.0x |
| rep stosb 4K, MB/s | 15.8K | 33.9K | 2.1x |
| memcpy 4K / 64K / 64M, MB/s | 27.6K / 27.5K / 21.3K | 30.6K / 32.9K / 22.1K | 1.04-1.2x |
| disk seq write / read 1M, MB/s | 920 / 1966 | 1013 / 2088 | 1.06-1.1x |
| disk rand read / write 4K, IOPS | 29.1K / 23.8K | 29.1K / 24.2K | 1.0x |
| net rx / tx, MB/s | 64 / 51 | 87 / 75 | 1.35x / 1.47x |
| net TCP request/response, trans/s | 246 | 7189 | 29x |

Four vCPUs (`-- --cpus 4`, a host thread per vCPU plus the device thread), 3 rounds:

| benchmark | before | after | |
|---|---:|---:|---:|
| syscall getppid / read+write, calls/s | 1.63M / 1.16M | 1.56M / 1.47M | 0.96x / 1.27x |
| vDSO clock_gettime, calls/s | 7.63M | 8.71M | 1.14x |
| memset 4K / 64K / 64M, MB/s | 14.9K / 17.3K / 12.6K | 36.4K / 44.6K / 30.7K | 2.4-2.6x |
| memcpy, rep movsb, rep stosb (all sizes) | | | 0.93-1.05x |
| disk seq write / read 1M, MB/s | 1100 / 2161 | 963 / 2093 | 0.88x / 0.97x |
| disk rand read / write 4K, IOPS | 12.9K / 11.9K | 13.4K / 12.1K | 1.04x / 1.02x |
| net rx / tx, MB/s | 103 / 39 | 104 / 66 | 1.01x / 1.69x |
| net TCP request/response, trans/s | 216 | 5255 | 24x |

At three rounds the lines this round did not touch (rep movsb/stosb, memcpy, the disk) moved by up to 12% either way, and so did getppid; five rounds of the syscall benchmark alone gave getppid 1.54M -> 2.06M (1.34x) and read+write 1.09M -> 1.48M (1.37x). Read single lines of a 3-round table as +-10%.

The serial-console boot of the same kernel (`hack/perf/unpack.sh` with the `perf-test` artifacts, which pushes the whole boot log through the UART) is unchanged by the tick limit: 2.15 s before, 2.14 s after (medians of three, interleaved). The UART does not depend on the tick: LSR always reads empty and a port access routes its interrupt at once.

## What was slow, and what changed

- **Network round trips were timer-bound.** A frame from the host waited for whoever ran the devices to wake up on its own: the halted vCPU slept in 2 ms `thread::sleep` slices (one vCPU) or the device thread in 1 ms parks (threads). The usernet worker looked at its host sockets only when a guest frame arrived or its 2 ms wait ran out. A round trip was about 4.3 ms, and with no TCP window scaling 64 KiB per round trip capped bulk transfers near 64 MB/s. Now `NetHandle::send_frame` unparks the thread that runs the devices (installed in `Vcpu::run_once`; the idle wait parks instead of sleeping), and usernet waits in `poll(2)` on its sockets plus a socket pair that guest frames (`NetHandle::on_guest_frame`, written only while the worker waits) and finished connects write to. Without `poll(2)` (Windows) the old timed loop stays.
- **The kernel's syscall path was cut into tiny blocks.** `ends_block` ended a block after `cli` and after every group-7 instruction, so `swapgs`, `clac`, `stac` and `rdtscp` each cost a trip through the run loop and a block lookup. They now continue the block: the GS base is read from `Cpu` on every access, the soft TLB never caches a supervisor access to a user page while SMAP is on, so AC is checked afresh, and interrupts are only taken between blocks, so `cli` changes nothing for the rest of the block. `sti` still ends one (its shadow). `push imm8/imm32` (four per syscall entry), `swapgs`, `clac`, `stac` and `cli` are lowered inline on aarch64 and x86_64 at CPL 0, with the interpreter as the out-of-line fallback that raises the fault elsewhere; `push imm` is also lowered on WebAssembly.
- **`rep stos` of 2, 4 or 8 bytes filled element by element**, and musl's `memset` is `rep stosq`. A fill of identical bytes (memset's widened byte) is now one host `memset`; any other pattern is written once and doubled with `memcpy`.
- **A bulk `rep` slice counts 32K instructions, so the devices were ticked every 32 KiB of copying** (and every 4096 instructions otherwise), about a tenth of the time in the memory benchmarks. On the realtime clock `service_events` now ticks at most once per `MIN_DEVICE_TICK_NS` (20 us), and a machine with one vCPU runs up to `MAX_EVENT_INTERVAL` (32K) instructions between looks at the clock (`Cpu::instructions_until_tick`); the virtual clock is unchanged, so `--verify` and time-sharing determinism are not affected.
- **virtio-blk zeroed a fresh buffer for every read and copied every write, header included, into a new one.** It keeps one scratch buffer and reads write data past the header (`Chain::read_from`).

## Round 2: virtio-net offloads (2026-10-31)

Bulk TCP was the guest kernel checksumming and walking its stack once per 1500-byte frame in both directions. The NIC now offers checksum and TCP segmentation offloads, but only to a host side that says it can take them (`NetHandle::set_offloads`, `NetOffloads`):

- **Guest to host** (`takes_guest_segments`): `CSUM` + `HOST_TSO4`. The guest hands over TCP segments of up to 64 KiB with the checksum left as the pseudo-header sum. usernet terminates TCP and never checks a checksum, so it takes them as they are. The device validates the header against what was negotiated (`NetHeader::transmit_allowed`): NEEDS_CSUM inside the frame, gso type NONE or TCPV4 only with HOST_TSO4, a non-zero `gso_size`, NEEDS_CSUM on every segment. Anything else is dropped, and the chain is still completed. With nothing negotiated the header is ignored, as before. `MAX_FRAME_LEN` grew to cover a VLAN-tagged maximal IPv4 packet; the old 65536 would have dropped one (Linux keeps its TSO segments below that with header room, so this was not seen).
- **Host to guest** (`sends_large_segments`): `GUEST_CSUM` + `GUEST_TSO4` + `MRG_RXBUF`. usernet reads up to the guest's window (at most 65495 bytes) per segment and queues it with `NetHandle::send_tcp_segment`, checksum field seeded with the pseudo-header sum. The device marks it NEEDS_CSUM (`csum_start` at the TCP header, `csum_offset` 16) and, when it is longer than the MSS, `GSO_TCPV4` with `gso_size` = the flow's MSS. A guest that did not take GUEST_CSUM gets the checksum finished by the device; one without GUEST_TSO4, or without MRG_RXBUF (a driver may post only MTU-sized buffers, and a dropped segment would hang the flow), never gets a long segment (usernet checks `guest_takes_tcp_segments` before each poll, and the device drops a long one queued before a renegotiation; the flow then stalls, which only happens across a driver reset that lost the connection anyway). Merged receive buffers: the device takes as many posted chains as the frame needs, or none (`Queue::rewind_to`) and keeps the frame queued in order, and publishes all used entries behind one `idx` update (`Queue::push_used_all`) so another vCPU never sees the first buffer of a group without the rest.
- **The UDP link and the loop gateway declare nothing** and keep plain, checksummed, MTU-sized frames. The far end of a UDP link is another machine that expects real Ethernet. Segmenting and checksumming in the device instead would move the same per-frame work from the guest to the thread that runs the devices (the vCPU itself with one CPU), and a UDP link pays one datagram per frame regardless.
- **usernet acknowledged a full window with a zero one.** The ACK for guest data advertised `65535 - to_host.len()` before anything was written to the host socket, and nothing announced the window once `poll` drained it. One TSO segment fills the whole 64 KiB window, so the guest would have waited for its persist timer. `tcp_in` now writes to the host before building the ACK, and `poll` sends a pure window update when the window opened by min(MSS, 32 KiB) since the last segment (RFC 1122 4.2.3.3). On its own this changed nothing measurable: with MTU frames the ACKs of later frames carried the reopened window.

`ab.py all.txt 3`, one vCPU, medians. `window` is the usernet fix alone, `new` adds the offloads. Inside the guest `/sys/bus/virtio/devices/*/features` for the NIC reads bits 0, 1, 5, 7, 11, 15 and 16. The host was quieter than in round 1, so the base column is higher than round 1's "after".

| benchmark | base | window | new | |
|---|---:|---:|---:|---:|
| net rx (host->guest), MB/s | 123 | 126 | 652 | 5.3x |
| net tx (guest->host), MB/s | 97.5 | 94.4 | 748 | 7.7x |
| net TCP request/response, trans/s | 8935 | 8617 | 9855 | 1.10x |
| syscalls, memory, disk seq | | | | 0.94-1.02x |
| disk rand read / write 4K, IOPS | 36.5K / 32.5K | 36.1K / 31.7K | 44.3K / 38.5K | 1.2x |

Nothing in this round touches the disk path. The 4K random disk lines moved by 20% in `new` only, which is twice the noise seen in round 1; treat it as unexplained, not as a gain.

## Round 3: usernet drives the library's gateway (2026-11-05)

usernet's protocol code (ARP, DHCP, ICMP, UDP and TCP NAT) moved into the library as `Gateway` (`crates/uemulator/src/gateway/`, plan 27) and `usernet.rs` is now only the host-socket driver. Per wake it feeds the guest's frames to the gateway, opens and closes sockets as asked, writes each stream's `to_remote` and reads at most `room` bytes, then calls `Gateway::poll`. The ACK for guest data now goes out from `poll`, after the write, instead of from inside `tcp_in`. One remote-to-guest copy fewer per segment: socket read, `from_remote`, frame (before: read, segment, packet, frame).

Measured differently from rounds 1 and 2, because the installed Alpine machine at hand stops at a password login, which `drive.py` cannot pass. The guest is Alpine's netboot live system instead: the machine's cached `vmlinuz-virt` and `initramfs-virt` with the installer's command line, through `advanced boot` with 1 vCPU, 2048 MiB, a user-mode NIC and a serial console, logging in as root without a password. It has no disk, so only `ubench net` ran, three times per boot. These used copies of `ab.py` and `drive.py` patched for that boot. 8 interleaved rounds, so 24 runs per binary; medians:

| benchmark | before | after | |
|---|---:|---:|---:|
| net rx (host->guest), MB/s | 903 | 945 | 1.05x |
| net tx (guest->host), MB/s | 1012 | 997 | 0.99x |
| net TCP request/response, trans/s | 12917 | 12924 | 1.00x |

Two runs before this one, on a busier host (two other processes at 100% CPU), gave 596 / 669 MB/s rx and 696 / 613 MB/s tx (5 rounds, one run each), then 711 / 629 and 738 / 632 (6 rounds of three). There every boot landed in one of two bands, about 900 and about 550 MB/s, for either binary, and the median followed how many boots of each binary fell in the slow band. Inside one band the two binaries agree within 5%. The before binary runs round 2's usernet unchanged, so the gap to round 2's 652 / 748 MB/s is the different guest (1 vCPU netboot instead of the installed `perf-test`) and host load, not usernet.

`sample` during repeated `ubench net` runs: the usernet worker waits in `poll(2)` 79% of the time before and 81% after. The rest is `sendto` and `recvfrom`; the gateway's own code (`poll`, `remote_data`, frame building) is about 2% of the worker's samples.

## Round 4: scaled windows (2026-12-21)

`hack/perf/guest/net.py` boots a diskless guest (plan 45's kernel and initramfs, virtio-net, 1 vCPU, 1024 MiB) that runs `ubench net` and powers off, so an A/B needs no installed machine or login. It also prints the emulator's CPU time and the guest's segment counts per boot, which a busy host disturbs less than the rates. The host was very busy throughout (load 17 to 130), so read ratios and ranges, not absolute rates.

1. **Window scaling** in the gateway, up to 1 MiB each way (`27-wisp.md` has the design). On its own it made 16 parallel receives four times slower (1565 to 395 MB/s) and left connections waiting out timeouts: Linux drops data inside the window it advertised when the receive buffer fills (`TCPRcvQDrop`, `PruneCalled`), usually a window's tail, which produces no duplicate ACK.
2. **Retransmission and a congestion limit** brought that back: the data in flight starts at 64 KiB, grows with the ACKs and halves on a loss, and the timeout is 20 ms. The guest still drops 10 to 40 times in a boot of receive benchmarks; without retransmission each would hang a connection.
3. **usernet reads only sockets `poll(2)` reported.** It tried a read on every open connection at every wake, and gateway frames were copied once more on their way into `NetHandle`; now they are handed over (`send_guest_frame`).

Medians [ranges], before and after 1 and 2, at the lowest load of the session (5 rounds of two runs):

| benchmark | before | after | |
|---|---:|---:|---:|
| net rx, MB/s | 1063 [654-1207] | 2271 [1312-2774] | 2.1x |
| net tx, MB/s | 953 [593-1044] | 1669 [1083-2019] | 1.8x |
| net rx, 16 connections, MB/s | 1423 [748-1603] | 1319 [885-1765] | 0.93x |
| net tx, 16 connections, MB/s | 1404 [781-1612] | 1789 [756-1904] | 1.3x |
| net TCP request/response, trans/s | 11240 [8600-12379] | 10380 [7978-14374] | 0.92x |
| connect, one exchange, close, conn/s | 2385 [1373-3093] | 2713 [838-3004] | 1.1x |

Step 3 against 1 and 2 alone, a fixed amount of work (`--ubench netrr`, 40,000 exchanges, 6 rounds): host system time per boot 4.6 to 3.1 s, and request/response beside 100 idle connections 1399 [968-2918] to 1981 [1722-5058] per second.

Request/response measured 0.89x to 0.93x in the first runs. It is not extra traffic: the guest sends 40.4K segments and receives 80.1K before against 80.3K after for the same 40,000 exchanges, and in that run the old binary under two names gave 6518 and 5037 trans/s against 7194 for the new one. Worth one more look on a quiet host.

## Round 5: the kernel's entry and exit instructions

2026-12-21, M5 Max, one vCPU. In a `getppid` loop only two instructions per system call were still interpreted, `syscall` and `sysret`, and the interpreter was the small part of their cost: each of them, and `sti`, ended its block and went back to the run loop, about 1000 host instructions a trip and three trips a call. Now they go on to the next block through the chain stub unless something is waiting (`Cpu::may_chain`, `06-jit.md`), as do `iretq`, `mov` to cr3, `invlpg`, `invlpgb` and `tlbsync`; reads of cr0, cr2, cr3, cr4 and cr8 are compiled on the native backends. SVM guests, lockstep verification, a debugger, TF and breakpoints, a mode change (`sysretl`) and anything deliverable still go through the run loop.

Host instructions and cycles per operation from the emulator process's counters, medians of 2 interleaved rounds (5 for the last row). The host was heavily loaded, so times are left out; the instruction counts moved by at most 5% between rounds of one binary:

| operation | instructions before | after | | cycles |
|---|---:|---:|---:|---:|
| `getppid` | 6264 | 4305 | 0.69x | 0.65x |
| 1-byte `read` + `write` | 7956 | 6010 | 0.76x | 0.72x |
| first touch of a page | 52755 | 50749 | 0.96x | 0.95x |
| pipe round trip between two processes | 175.7K | 162.6K | 0.93x | 0.91x |
| `fork` + `wait` | 1.58M | 1.45M | 0.92x | 0.79x |
| shell `fork` + `exec` | 11.2M | 10.9M | 0.97x | 0.98x |
| `rdfsbase` + `wrfsbase` | 878 | 916 | 1.04x | 1.01x |
| `shell-fork-exec` of plan 45, whole row | 17.2G | 16.3G | 0.95x | 0.91x |

About 84% of the shell's time is generated code, which bounds what this path can give it. Tried and dropped: filling the exec TLB for the target in `may_chain`, which cost about 200 host instructions a system call and saved none. What still ends in the run loop there: the event deadline every 4096 instructions, blocks that straddle a page, and exec TLB misses at the chain stub.

## Round 6: disk I/O with several vCPUs (2026-12-21)

Round 1 left "random 4K disk I/O with four vCPUs is less than half the one-vCPU rate" open. The guest is plan 45's Linux with a static benchmark in its initramfs: O_DIRECT 4 KiB reads and writes of a 1 GiB raw disk without a file system, `/proc/interrupts` before and after.

**Where the round trip went.** virtio-blk had one queue, so one MSI-X vector, which Linux gives to one vCPU. That vCPU took the completion and passed it to the submitter with a function-call IPI: 30,833 disk interrupts on CPU 3 and 29,101 call IPIs on CPU 2 for one reader. Two wake-ups of halted vCPU threads per request, of which halt polling catches some.

What changed:

- **A request queue per vCPU** (`VIRTIO_BLK_F_MQ`, at most 64). The doorbell is served on the vCPU that rings it and the interrupt goes to that vCPU, which is awake: no thread is woken. This is most of the gain. A snapshot from before holds one queue; its driver goes on with that one (`Transport::restored`).
- **A disk doorbell no longer wakes the device thread.** It had nothing to do, and its tick held the device lock.
- **Threads are unparked after the device lock is released**, and an MMIO access takes that lock once instead of twice.
- **A flush runs on a worker thread** (`dev/disk_port.rs`, "Disk flushes" in plan 22). It held the device lock for the whole `F_FULLFSYNC`, so one guest process calling fsync in a loop stopped all the other vCPUs. What a flush promises is unchanged.

Four vCPUs, base c61ec9d against the finished change, interleaved boots, 5 rounds, medians and ranges in operations per second. The host was shared and busy (load average 40 to 60), which costs `base` more: it needs three host threads scheduled per request where `new` needs one.

| | base | new | |
|---|---:|---:|---:|
| random read, one job | 8,672 [6,672-21,440] | 48,160 [17,568-64,528] | 5.6x |
| random read, four jobs | 16,512 [5,504-30,496] | 51,008 [19,120-83,728] | 3.1x |
| random write, one job | 6,832 [4,768-15,840] | 40,192 [27,584-60,592] | 5.9x |
| three jobs of syscalls beside an fsync loop | 1,478 [1,213-2,529] | 6,100 [4,254-7,819] | 4.1x |
| three jobs of `fork` beside an fsync loop | 163 [122-416] | 2,613 [2,254-3,268] | 16x |
| the same `fork` jobs alone | 1,992 [984-5,491] | 2,256 [1,679-2,754] | within noise |
| the fsync loop | 217 [172-232] | 218 [167-229] | same |

On a quieter host, before the flush worker was added, 3 rounds gave 41,248 against 95,232 (one job, 2.3x; the queue per vCPU alone gave 85,936) and 79,600 against 191,248 (four jobs, 2.4x). With a udisk image, 2 rounds: random write with four jobs 18,768 against 52,280, random read with one job 10,424 against 50,136. One vCPU does the same work per second of host CPU as before (7 rounds: reads 31,780 against 33,052, writes 24,417 against 24,395); its wall-clock medians were 13 to 24% lower in 9 rounds whose ranges span a factor of six or more. An idle four-vCPU guest burns 0.22 s of host CPU in 10 s, 0.23 s before.

Re-timed with every branch of the round merged (main 8a82ccd against 2efb7d0, a quiet M5 Max, 5 rounds, medians in operations per second):

| | 1 vCPU, main | new | | 4 vCPUs, main | new | |
|---|---:|---:|---:|---:|---:|---:|
| random read, one job | 130,656 | 142,736 | 1.09x | 70,432 | 121,472 | 1.72x |
| random read, four jobs | 98,960 | 105,792 | 1.07x | 154,640 | 282,464 | 1.83x |
| random write, one job | 114,768 | 123,504 | 1.08x | 64,480 | 110,960 | 1.72x |
| three jobs of `fork` | 12,022 | 14,303 | 1.19x | 22,939 | 26,011 | 1.13x |
| the same beside an fsync loop | 409 | 438 | 1.07x | 1,979 | 25,452 | 12.9x |
| the fsync loop | 207 | 209 | 1.01x | 302 | 245 | 0.81x |

So the busy host overstated the gain with four vCPUs (three threads per request suffer more from load than one), and the loss with one vCPU was noise. With four, the fsync loop itself is slower beside jobs that now run. The network on the same builds: receive 1,549 to 4,162 MB/s, send 1,779 to 2,593, request/response 1.05x, and 1.85x with 100 idle connections open.

Looked at and left:

- With four readers about half of the vCPU threads' time goes to yielding for the device lock (`sample`: 48% in `swtch_pri`, 5 to 7% in `pread`). The lock is held across the `pread`; round 7 runs reads outside it.
- `fault`, `fork` and `exec` in parallel scale badly, and their yields come from the guest's `pause`: it contends for its own kernel locks (lruvec, zone, run queue). Parallel `exec` also shows 5 to 8% parked in the JIT cache's mutex, which `Jit::lookup` takes at every jump-cache miss.
- Misaligned accesses that cross 16 bytes cost about 3.4 times as much per thread with several vCPUs as with one, because ordered memory sends them through the slow path (aarch64).
- NVMe disks got the same flush worker and quiet doorbell, checked by unit tests only: the benchmark guest has no NVMe driver (round 7's has).

## Round 7: NVMe, SATA, udisk images, the serial console and idle guests (2026-12-23)

`hack/perf/guest/disk.py` boots a small Alpine kernel with the modules of all three controllers and runs `ubench blockdev` on the bare device, per bus and image format, interleaving binaries. It also reads the host's side of each run from the kernel (`hack/perf/hostcounters.py`): CPU time, instructions and wake-ups. `--idle SECONDS` and `--serial KIB` measure a sleeping guest and one that writes to its serial console.

What changed:

- **One host read or write per contiguous run.** A udisk image served every 64 KiB cluster with a `pread` or `pwrite` of its own, and copied what it wrote into a zeroed buffer first. Clusters that lie side by side in the file, as those of a disk written front to back do, are now one call (`Run` in `disk/udisk.rs`), straight from the request's buffer. The map learns of new sub-blocks after all of a request's data is stored.
- **One drive flush per guest flush.** A flush with new map pages flushed the drive twice, once to put the data before the map and once for the map. Only the order matters in the middle, so it is a write barrier now (`ImageStorage::write_barrier`, `F_BARRIERFSYNC` on macOS; a full sync elsewhere), and the one flush at the end makes both durable before the guest hears of it. A flush of a file that has not been written since its last successful sync does nothing.
- **SATA** moved 64 KiB at a time through a buffer allocated per command: up to 1 MiB now, through a kept one. Its flush runs on the disk's worker like the others', and its registers do not wake the device thread.
- **NVMe** read PRP lists an entry at a time, copied each 4 KiB page on its own and zeroed its buffer when requests grew: a page of entries per read, adjacent pages joined, no zeroing.
- **The CLI wrote the serial console a byte at a time**, a `write(2)` per character on the vCPU under the device lock. A thread writes it now (`console_writer.rs`), gathering for 1 ms after each write; a terminal that is too slow holds the guest back once 1 MiB waits.
- **An idle guest woke the host 500 (one vCPU) or 1000 times a second** to look for console input and the stop flag. Both wake the sleeper now ("The device thread" in plan 22), which looks up every 10 ms.
- **The boot framebuffer's scan** compares rows in place instead of copying each out first.

- **Reads and writes leave the device lock** while they are slow (virtio and NVMe): the vCPU that rang the doorbell runs them between two holds of it (`dev/disk_port.rs`, and plan 22). The numbers are under "The device lock across a read" below.

Timed on a quiet machine, medians of three rounds, before the last item (`disk.py`, one vCPU):

| | base | new | |
|---|---:|---:|---:|
| udisk, first write 1 MiB, MB/s: virtio / NVMe / SATA | 3530 / 3577 / 4068 | 5841 / 5930 / 5636 | 1.65x / 1.66x / 1.39x |
| udisk, overwrite 1 MiB | 4503 / 4458 / 5009 | 7320 / 7380 / 6814 | 1.63x / 1.66x / 1.36x |
| udisk, writing zeros 1 MiB | 2520 / 2506 / 2583 | 11570 / 11401 / 10644 | 4.6x / 4.5x / 4.1x |
| udisk, fsync after a new block, per second | 144 / 145 / 144 | 249 / 248 / 248 | 1.7x |
| udisk, random read 4 KiB, IOPS | 109065 / 113693 / 84298 | 110290 / 115406 / 94293 | 1.01x / 1.02x / 1.12x |
| udisk, host CPU of the whole run, ms | 1301 / 1276 / 1490 | 1129 / 1097 / 1249 | 0.87x / 0.86x / 0.84x |
| raw, SATA: first write / random read / host CPU | 5037 / 84766 / 1407 | 6008 / 93992 / 1293 | 1.19x / 1.11x / 0.92x |
| 1 MiB to the serial console: wall ms, CPU ms | 780, 753 | 288, 288 | 0.37x, 0.38x |
| 10 s idle, one vCPU: CPU ms, wake-ups | 93, 4198 | 75, 1520 | 0.81x, 0.36x |
| 10 s idle, four vCPUs | 162, 9786 | 145, 3581 | 0.90x, 0.37x |

Raw images on virtio and NVMe, sequential reads and fsync after an overwrite are within 6% either way.

### The device lock across a read

`disk.py --shared 4096 -- --cpus 4` has two vCPUs read random 4 KiB blocks and two compute. A build that timed `DevHandle::lock` (not kept) gave each vCPU's share of time spent waiting for the lock, on a machine busy with other work, so the times are rough; the difference is not. "Uncached" is the disk file opened with `F_NOCACHE`: each read goes to the SSD, about 80 us.

| | cached: before | after | uncached: before | after |
|---|---:|---:|---:|---:|
| virtio, a computing vCPU waits | 7.9% | 0.3% | 17% | 0.06% |
| virtio, a reading vCPU waits | 33% | 3.9% | 47% | 0.01% |
| NVMe, a computing vCPU waits | 21% | 0.3% | 82% | 0.06% |
| NVMe, a reading vCPU waits | 45% | 3.9% | 49% | 0.01% |

A computing vCPU takes the lock about 5000 times a second for its timer. The lock is not fair, so one that waited behind an uncached read often lost the next race too: NVMe's mean wait was 1.1 ms, a dozen reads. Reads of one disk still go one at a time (its mutex), so uncached reads per second did not rise.

Those counts are of the first version, which took every read and write out of the lock. On a quiet machine it did nothing for a disk the host has cached, and cost a little (medians of three rounds):

| cached, raw | in place | off the lock | |
|---|---:|---:|---:|
| two vCPUs reading beside two computing, IOPS: virtio / NVMe | 254714 / 274939 | 257623 / 270551 | 1.01x / 0.98x |
| the computing ones, million loops per second | 2015 / 2016 | 2022 / 2017 | 1.00x / 1.00x |
| `blockdev`, four vCPUs, random read 4 KiB | 206821 / 244267 | 208090 / 229740 | 1.01x / 0.94x |
| the same, random write 4 KiB | 164777 / 176898 | 158586 / 170478 | 0.96x / 0.96x |
| `blockdev`, one vCPU | | | 0.99-1.03x |

So a request leaves the lock only while the disk's recent ones were slow (`SLOW_REQUEST`, 10 us).

On a quiet machine (medians, raw images; "every request" is the first version, "while slow" the one kept). `disk.py --shared` also has the computing vCPUs time a 1 ms timer, "lateness" below:

| uncached, two vCPUs reading beside two computing, three rounds | in place | every request | while slow | kept against in place |
|---|---:|---:|---:|---:|
| virtio: 4 KiB reads per second | 13427 | 14463 | 14471 | 1.08x |
| virtio: computing, million loops per second | 1704 | 2008 | 2010 | 1.18x |
| virtio: a timer's lateness, mean us / max us | 108.5 / 1266 | 6.8 / 795 | 5.7 / 775 | |
| virtio: host CPU, ms | 18369 | 13528 | 13536 | 0.74x |
| NVMe: 4 KiB reads per second | 13536 | 14678 | 14625 | 1.08x |
| NVMe: computing, million loops per second | 1691 | 2016 | 2016 | 1.19x |
| NVMe: a timer's lateness, mean us / max us | 103.3 / 1242 | 5.9 / 908 | 5.3 / 803 | |
| NVMe: host CPU, ms | 18293 | 13449 | 13449 | 0.74x |

| cached, `blockdev`, four vCPUs, four rounds | in place | every request | while slow | kept against in place |
|---|---:|---:|---:|---:|
| virtio: random 4 KiB reads per second | 208821 | 204171 | 210899 | 1.01x |
| virtio: random 4 KiB writes per second | 159565 | 155403 | 157866 | 0.99x |
| NVMe: random 4 KiB reads per second | 234674 | 219770 | 234464 | 1.00x |
| NVMe: random 4 KiB writes per second | 172520 | 167359 | 169210 | 0.98x |

The cached rows' ranges overlap between "in place" and "while slow"; sequential transfers were 0.97-1.16x with ranges wider than that.

What leaving the lock changes for the guest, all of it allowed: a flush does not wait for a write that has not completed yet, because it covers those that had when it was submitted (virtio 1.2, 5.2.6.2, and NVMe's Flush; QEMU does the same), and two disks on one raw file, which the CLI refuses (`ImageFile::claim`) but `Disk::open` does not, now reach it at the same time. A disk error, or a panic in an embedder's disk, is the status of that one request.

Looked at and left: NVMe on a raw image already cost what virtio does (the PRP change does not show in its count). SATA has INTx only and no NCQ, so it stays a little behind. IDE flushes in place.

## What bounds the rest, and what is left

- **Random 4K disk I/O is guest CPU.** In `randread` the vCPU thread spends about 94% in guest code (block layer, ext4, interrupt path) and about 6% in the host `pread`. Device-side changes cannot move it; general JIT speed (plan 20's register pinning, built for aarch64 in its round 8b; this benchmark was not rerun) would.
- **Sequential writes end in the guest's FLUSH, which `sync_data` turns into `F_FULLFSYNC` on macOS** (about an eighth of the emulator thread's samples in the disk run). Durable across host power loss, and the reason write throughput is about half of read. A per-disk opt-out (like QEMU's `cache=unsafe`) would be the user's call; not done.
- **Network request/response is two thread wakeups each way**: the vCPU wakes the worker's `poll(2)`, the worker wakes the vCPU. Letting the worker spin for 50 us before it waits was tried in round 4 and dropped: no gain that showed above the noise, for a host CPU kept busy.
- **A connection moves at most 1 MiB per round trip** (`RECEIVE_WINDOW_MAX`, `SEND_WINDOW_MAX`). Past that the guest's own receive buffer drops data (round 4), so a larger window is not the next step.
- The emulator does not raise its file descriptor limit (256 by default on macOS), and each guest connection is a host socket: past that a guest's connects are refused. The gateway itself allows 1024.
- Supervisor accesses to user pages under SMAP used to walk the page tables every time. They are cached since plan 44: `Cpu::translate` keeps such a translation while EFLAGS.AC is set and records its slot (`Cpu::tlb_needs_ac`), and whatever clears AC empties those slots (`Cpu::forget_ac_translations`).
- The syscall path itself: `rdtsc`, `swapgs` and `popf` are compiled, and round 5 above took the run loop out of `syscall`, `sysret`, `iretq` and `sti`. `rdtsc` still costs a `clock_gettime` per read.
- `--verify` used to diverge with a NIC: the twin's NIC had an empty `NetHandle`, which declared no offloads (a divergence at the driver's feature read with usernet) and never got a frame (one at the first receive interrupt). The twin's handle now comes from `NetHandle::verify_twin`: the same offloads, and a copy of every frame the main device takes, made when it takes it (the main CPU services its devices first in lockstep). Unit-tested on the handles (`the_twin_nic_offers_the_main_ones_offloads_and_gets_each_frame_it_takes`); not yet checked on a real kernel with the network up. Typed input still reaches only the main CPU's console.
