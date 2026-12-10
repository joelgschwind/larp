//! The instrumentation with a profiler connected: the test is one, as far as
//! Tracy's handshake and then reading whatever comes.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// Tracy's `ProtocolVersion` (`TracyProtocol.hpp`) of the client the
/// manifest pins.
const PROTOCOL: u32 = 82;
/// Sizes of its `WelcomeMessage`, sent after the status byte.
const WELCOME: usize = 8 * 8 + 1 + 1 + 12 + 4 + 64 + 1024;

/// A connection to this process's client, and the frames it says there were
/// before it.
fn connect() -> (TcpStream, u64) {
    let deadline = Instant::now() + Duration::from_secs(20);
    // The client takes the first free port from 8086 on, and lists itself as
    // connected only to its own profiler.
    for port in (8086..8106).cycle() {
        assert!(Instant::now() < deadline, "no client answered");
        assert!(!larp_tracy::connected(), "another profiler is connected");
        let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
            std::thread::sleep(Duration::from_millis(5));
            continue;
        };
        stream.set_read_timeout(Some(Duration::from_secs(5))).expect("a timeout");
        stream.write_all(b"TracyPrf").expect("the greeting");
        stream.write_all(&PROTOCOL.to_le_bytes()).expect("the version");
        let mut status = [0];
        if stream.read_exact(&mut status).is_err() || !larp_tracy::connected() {
            continue;
        }
        assert_eq!(status, [1], "welcome; 2 is another protocol version");
        // Then the welcome and the count of frames.
        let mut answer = [0; WELCOME + 16];
        stream.read_exact(&mut answer).expect("the welcome");
        let frames = answer[WELCOME..][..8].try_into().expect("eight bytes");
        return (stream, u64::from_le_bytes(frames));
    }
    unreachable!("the ports are tried for ever")
}

fn until(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(Instant::now() < deadline, "{what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Reads until `wanted` has come. The stream is packed by LZ4, which leaves
/// text it has not seen before as it is.
fn read_until(stream: &mut TcpStream, wanted: &[&str]) {
    let mut seen = Vec::new();
    let mut part = [0; 4096];
    let has = |seen: &[u8], text: &str| seen.windows(text.len()).any(|w| w == text.as_bytes());
    while !wanted.iter().all(|text| has(&seen, text)) {
        let read = stream.read(&mut part).expect("what was recorded, before the timeout");
        assert_ne!(read, 0, "the client left");
        seen.extend_from_slice(&part[..read]);
    }
}

/// One test: a process has one client, and that one connection at a time.
#[test]
fn what_is_recorded_reaches_a_profiler_and_its_end_turns_zones_off() {
    for _ in 0..3 {
        larp_tracy::frame_mark();
    }
    let row = larp_tracy::CardRow::new("QUEUE-before", 0, 1.0).expect("a row ahead of a profiler");
    let before = larp_tracy::zone!("begun before the connection");

    let (mut stream, frames) = connect();
    assert_eq!(frames, 3, "frames are counted before a profiler connects");
    assert!(!before.on());

    let zone = larp_tracy::zone!("with a text", "text-{}", 4711);
    assert!(zone.on());
    let named = larp_tracy::Zone::named("NAME-made-here");
    assert!(named.on());
    assert!(!larp_tracy::zone_fine!("fine").on(), "only with LARP_TRACY_FINE=1");
    larp_tracy::plot!("a plot", 1u8);
    larp_tracy::frame_mark_named!("rounds");
    row.begin("WORK-on-the-card", 10);
    row.end(20);
    drop(named);
    read_until(&mut stream, &["QUEUE-before", "text-4711", "NAME-made-here", "WORK-on-the-card"]);

    // A zone still open when its profiler goes ends in no other's connection.
    drop(stream);
    until("the client saw its profiler go", || {
        drop(larp_tracy::zone!("something to send"));
        !larp_tracy::connected()
    });
    assert!(!larp_tracy::zone!("after the connection").on());
    let (mut stream, _) = connect();
    drop(zone);
    drop(larp_tracy::Zone::named("NAME-second"));
    read_until(&mut stream, &["QUEUE-before", "NAME-second"]);
}
