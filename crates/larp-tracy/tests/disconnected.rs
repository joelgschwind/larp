//! Every form of the instrumentation with no profiler connected, in a build
//! with the `tracy` feature and one without: nothing is recorded, and no
//! argument evaluated.

use larp_tracy::{CardRow, ON, Zone};

fn evaluated() -> u32 {
    panic!("an argument was evaluated with nothing to record it")
}

#[test]
fn arguments_are_not_evaluated() {
    let zones = [
        larp_tracy::zone!("plain"),
        larp_tracy::zone!("with a text", "{}", evaluated()),
        larp_tracy::zone!("with a named text", "{n}", n = evaluated()),
        larp_tracy::zone_fine!("fine"),
        larp_tracy::zone_fine!("fine with a text", "{} {:?}", evaluated(), evaluated()),
        Zone::at(larp_tracy::location!("picked")),
        Zone::named("made"),
        Zone::off(),
    ];
    assert!(zones.iter().all(|zone| !zone.on()));
    zones[0].text(format_args!("not kept"));
    larp_tracy::plot!("a plot", evaluated());
}

#[test]
fn the_rest_does_nothing() {
    assert!(!larp_tracy::connected() && !larp_tracy::fine());
    larp_tracy::plot!("a plot of a u64", 1u64);
    larp_tracy::frame_mark();
    larp_tracy::frame_mark_named!("rounds");
    larp_tracy::thread_name("a test's thread");
    larp_tracy::title_thread_name("not asked twice");
    larp_tracy::title_thread_name("not asked twice");
    let row = CardRow::new("a queue", 0, 1.0);
    assert_eq!(row.is_some(), ON, "a row is made ahead of a profiler");
    if let Some(row) = row {
        row.sync(1);
        row.begin("work", 1);
        row.end(2);
    }
}
