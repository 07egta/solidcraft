//! `FeatureKind::SurfaceMatch` (Match Surface) gains an optional `align`: the face is not built
//! again, its own control points beside the seam move onto the target. It saves `side` (a point on
//! the edge that moves; left out: the one nearest the target's edges), `rows` (how many rows of
//! control points move; left out: as many as the order needs), `span` (`"beside"`, or
//! `{"part": [from, to]}`; left out: the whole of the target's edges) and `both` (the target's face
//! moves too). `target` can then be `body` itself, and `order` can be `"g0"`.
//!
//! A design saved before has no `align` and is matched as it was. The last release reads a match
//! without knowing `align`: it warns about the newer format number, opens the design and builds
//! the face again instead, and keeps the field on save.
//!
//! A design's saved model keeps what each such match did with the state after it (`aligns`: each
//! moved face's net and its seam, before and after); one without the key has none in it.
