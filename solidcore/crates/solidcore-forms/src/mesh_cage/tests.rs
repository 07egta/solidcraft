use super::*;

const fn go() -> impl Fn() -> Result<()> {
    || Ok(())
}

#[test]
fn a_mesh_with_an_edge_of_three_triangles_is_refused() {
    let positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ];
    let options = Options {
        faces: None,
        crease_angle: 0.5,
        tolerance: 0.1,
    };
    let made = cage_of_mesh(
        &positions,
        &[[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        &options,
        &go(),
    );
    assert!(matches!(made, Err(SolidError::InvalidInput { .. })));
}
