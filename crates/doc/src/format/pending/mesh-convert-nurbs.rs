//! Convert Mesh saves its NURBS method: `"method": "nurbs"`, with `"faces"` (about how many
//! patches) and `"crease_angle"` (an expression) when they were given. Without them the method
//! makes as few patches as reach the tolerance and keeps edges of more than 30° sharp. A design
//! saved before has neither field nor this method, and its conversions are what they were. The
//! last release warns about the newer format number, opens what it can read and keeps the rest.
