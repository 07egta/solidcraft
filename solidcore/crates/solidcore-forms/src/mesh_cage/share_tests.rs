use std::cell::Cell;

use super::*;

/// The squares of the numbers below 5000 come back in their order, whatever thread made them.
#[test]
fn blocks_come_back_in_order() {
    let made = blocks(5000, &|| Ok(()), |r| r.map(|i| i * i).collect()).unwrap();
    assert_eq!(made, (0..5000).map(|i| i * i).collect::<Vec<_>>());
    assert!(blocks(0, &|| Ok(()), |r| r.collect()).unwrap().is_empty());
}

/// Work that is told to stop ends with what told it to.
#[test]
fn a_stop_ends_both_kinds_of_work() {
    let asked = Cell::new(0);
    let ask = || {
        asked.set(asked.get() + 1);
        if asked.get() > 2 {
            Err(bad("enough"))
        } else {
            Ok(())
        }
    };
    let slow = |r: Range<usize>| {
        std::thread::sleep(std::time::Duration::from_millis(5));
        r.collect::<Vec<_>>()
    };
    let error = blocks(1 << 20, &ask, slow).unwrap_err();
    assert!(error.to_string().contains("enough"), "{error}");

    // each goes on until it is told to stop
    asked.set(0);
    let endless = |_, going: Ask<'_>| -> Result<()> {
        loop {
            going()?;
            std::thread::yield_now();
        }
    };
    let error = each(4, &ask, endless).unwrap_err();
    assert!(error.to_string().contains("enough"), "{error}");
}

/// Four pieces of work come back in their order, and one that fails fails them all.
#[test]
fn pieces_come_back_in_order_or_not_at_all() {
    let go = || Ok(());
    assert_eq!(each(4, &go, |i, _| Ok(2 * i)).unwrap(), [0, 2, 4, 6]);
    let third = |i, _: Ask<'_>| if i == 2 { Err(bad("third")) } else { Ok(i) };
    let error = each(4, &go, third).unwrap_err();
    assert!(error.to_string().contains("third"), "{error}");
}
