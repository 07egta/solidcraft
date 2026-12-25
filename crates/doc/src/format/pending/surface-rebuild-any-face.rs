//! Rebuild Surface saves a rebuild whose spans the kernel chooses: `spans` is left out, and the
//! feature takes the fewest it finds within `tolerance` each time the design is evaluated. Its
//! `faces` can be on any surface (a plane, a cylinder, a rational spline) and trimmed, where they
//! were untrimmed polynomial splines only. A design saved before always has `spans` and is
//! rebuilt as it was. The last release warns about the newer format number, opens what it can
//! read and keeps the rest.
