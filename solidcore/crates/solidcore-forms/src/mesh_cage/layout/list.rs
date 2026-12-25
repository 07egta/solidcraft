//! Lists read and written by indices that the lists' own tables hand out: past the end is the
//! default value and no write, never a panic.
//!
//! Upstream: none.

/// The value at `i`.
#[inline]
pub(super) fn at<T: Copy + Default>(values: &[T], i: usize) -> T {
    values.get(i).copied().unwrap_or_default()
}

/// Puts `value` at `i`.
#[inline]
pub(super) fn put<T>(values: &mut [T], i: usize, value: T) {
    if let Some(slot) = values.get_mut(i) {
        *slot = value;
    }
}
