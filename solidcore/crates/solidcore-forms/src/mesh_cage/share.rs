//! Work on a mesh shared out over the machine's cores.
//!
//! What comes back does not depend on how many there are: the work is cut the same way for any
//! number, and where no thread can be had (in a browser) the caller does all of it.
//!
//! Upstream: none.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{Builder, Scope, ScopedJoinHandle};

use solidcore_kernel::{Result, SolidError};

use super::{bad, Ask};

/// The most threads one piece of work is shared out over.
const MOST_THREADS: usize = 8;

/// How many numbers one call of the work has.
const BLOCK: usize = 512;

fn lost() -> SolidError {
    bad("a part of the work was lost")
}

/// A thread of `scope` that does `work`, where one can be had.
fn started<'scope, T: Send + 'scope>(
    scope: &'scope Scope<'scope, '_>,
    work: impl FnOnce() -> T + Send + 'scope,
) -> Option<ScopedJoinHandle<'scope, T>> {
    Builder::new().spawn_scoped(scope, work).ok()
}

/// What `work` makes of the numbers below `count`, a block of them at a time, in their order.
///
/// # Errors
/// `ask`'s, which is asked between blocks.
pub(super) fn blocks<T: Send>(
    count: usize,
    ask: Ask<'_>,
    work: impl Fn(Range<usize>) -> Vec<T> + Sync,
) -> Result<Vec<T>> {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let threads = cores.min(MOST_THREADS).min(count.div_ceil(BLOCK));
    let next = AtomicUsize::new(0);
    let take = || {
        let from = next.fetch_add(1, Ordering::Relaxed).saturating_mul(BLOCK);
        (from < count).then(|| (from, work(from..count.min(from + BLOCK))))
    };
    let mut parts = std::thread::scope(|scope| {
        let others: Vec<_> = (1..threads)
            .filter_map(|_| started(scope, || std::iter::from_fn(take).collect::<Vec<_>>()))
            .collect();
        let mut parts = Vec::new();
        let mut stopped = Ok(());
        loop {
            stopped = stopped.and_then(|()| ask());
            if stopped.is_err() {
                // the others find nothing left to take
                next.store(count, Ordering::Relaxed);
                break;
            }
            let Some(part) = take() else {
                break;
            };
            parts.push(part);
        }
        for other in others {
            parts.extend(other.join().map_err(|_| lost())?);
        }
        stopped.map(|()| parts)
    })?;
    parts.sort_unstable_by_key(|&(from, _)| from);
    Ok(parts.into_iter().flat_map(|(_, part)| part).collect())
}

/// What `work` makes of each number below `count`, in their order. It is given what to ask whether
/// to go on.
///
/// # Errors
/// `ask`'s, and those of the work: one ends all of it.
pub(super) fn each<T: Send>(
    count: usize,
    ask: Ask<'_>,
    work: impl Fn(usize, Ask<'_>) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let threads = cores.min(MOST_THREADS).min(count);
    let next = AtomicUsize::new(0);
    let take = |ask: Ask<'_>| {
        let i = next.fetch_add(1, Ordering::Relaxed);
        (i < count).then(|| {
            let made = work(i, ask);
            if made.is_err() {
                next.store(count, Ordering::Relaxed);
            }
            (i, made)
        })
    };
    let stop = AtomicBool::new(false);
    let going = || {
        if stop.load(Ordering::Relaxed) {
            Err(bad("stopped"))
        } else {
            Ok(())
        }
    };
    let mut parts = std::thread::scope(|scope| {
        let others: Vec<_> = (1..threads)
            .filter_map(|_| {
                started(scope, || {
                    std::iter::from_fn(|| take(&going)).collect::<Vec<_>>()
                })
            })
            .collect();
        let mut parts = Vec::new();
        let mut asked = ask();
        while let Some((i, made)) = asked.is_ok().then(|| take(ask)).flatten() {
            asked = made.map(|made| parts.push((i, Ok(made))));
        }
        // (while the others are waited for, whether to go on is still asked)
        while asked.is_ok() && others.iter().any(|other| !other.is_finished()) {
            std::thread::sleep(std::time::Duration::from_millis(2));
            asked = ask();
        }
        if asked.is_err() {
            next.store(count, Ordering::Relaxed);
            stop.store(true, Ordering::Relaxed);
        }
        for other in others {
            parts.extend(other.join().map_err(|_| lost())?);
        }
        asked.map(|()| parts)
    })?;
    parts.sort_unstable_by_key(|&(i, _)| i);
    parts.into_iter().map(|(_, part)| part).collect()
}

#[cfg(test)]
#[path = "share_tests.rs"]
mod tests;
