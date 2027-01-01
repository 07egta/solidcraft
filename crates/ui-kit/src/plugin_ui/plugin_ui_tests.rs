use serde_json::{Value, json};

use super::*;
use crate::test_support::{context, frame, pointer, raster, textures_update};

const ENTRIES: &[&str] = &["post", "set-peck", "set-depth"];

fn declared(name: &str) -> bool {
    ENTRIES.contains(&name)
}

fn panel() -> Value {
    json!({"control": "column", "id": "drill", "children": [
        {"control": "label", "id": "title", "text": "Peck drilling", "role": "heading"},
        {"control": "checkbox", "id": "peck", "label": "Peck", "value": {"bind": "/peck"}, "on_change": "set-peck"},
        {"control": "slider", "id": "depth", "label": "Peck depth", "min": 0.5, "max": 10, "step": 0.5,
         "value": {"bind": "/depth"}, "on_change": "set-depth"},
        {"control": "line", "id": "actions", "children": [
            {"control": "button", "id": "post", "label": "Post", "tone": "primary", "on_press": "post"}
        ]}
    ]})
}

fn data(path: &str) -> Option<Value> {
    match path {
        "/peck" => Some(json!(false)),
        "/depth" => Some(json!(2.0)),
        _ => None,
    }
}

/// `SOLIDCRAFT_WRITE_PLUGIN_UI=1` (what `cargo xtask plugin-ui` sets) rewrites the files.
#[test]
fn generated_plugin_ui_files_are_current() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("plugin-ui");
    let write = std::env::var_os("SOLIDCRAFT_WRITE_PLUGIN_UI").is_some();
    if write {
        std::fs::create_dir_all(&dir).unwrap();
    }
    let mut stale = Vec::new();
    for (name, contents) in generate::files() {
        let path = dir.join(&name);
        if write {
            std::fs::write(&path, &contents).unwrap();
        } else if std::fs::read_to_string(&path).ok().as_deref() != Some(contents.as_str()) {
            stale.push(name);
        }
    }
    assert!(stale.is_empty(), "stale plugin UI files {stale:?}: run `cargo xtask plugin-ui`");
}

#[test]
fn a_tree_outside_the_vocabulary_is_refused_by_name() {
    assert_eq!(check(&panel(), &declared), Ok(()));
    let refused = |tree: Value| check(&tree, &declared).unwrap_err();
    assert_eq!(refused(json!({"control": "webview", "id": "a"})), Refusal::UnknownControl { control: "webview".into() });
    assert_eq!(
        refused(json!({"control": "button", "id": "a", "label": "Go", "color": "red"})),
        Refusal::UnknownProp { control: "button".into(), prop: "color".into() }
    );
    assert_eq!(
        refused(json!({"control": "button", "id": "a", "label": "Go", "tone": "danger"})),
        Refusal::UnknownValue { control: "button".into(), prop: "tone".into(), value: "danger".into() }
    );
    assert_eq!(refused(json!({"control": "button", "id": "a"})), Refusal::MissingProp { id: "a".into(), prop: "label".into() });
    assert!(matches!(refused(json!({"control": "button", "id": "a", "label": 3})), Refusal::BadValue { .. }));
    // A fixed prop shapes the control, so it can't come from data.
    assert!(matches!(refused(json!({"control": "button", "id": "a", "label": "Go", "tone": {"bind": "/tone"}})), Refusal::BadValue { .. }));
    assert_eq!(
        refused(json!({"control": "button", "id": "a", "label": "Go", "on_press": "format_disk"})),
        Refusal::UnknownEntry { id: "a".into(), entry: "on_press=format_disk".into() }
    );
    assert_eq!(refused(json!({"control": "button", "id": "a", "label": "Go", "children": []})), Refusal::NoChildren { control: "button".into() });
    assert_eq!(refused(json!({"control": "line", "id": "a", "children": [{"control": "line", "id": "a"}]})), Refusal::DuplicateId { id: "a".into() });
    let mut deep = json!({"control": "label", "id": "leaf", "text": "x"});
    for level in 0..MAX_DEPTH {
        deep = json!({"control": "column", "id": format!("c{level}"), "children": [deep]});
    }
    assert_eq!(refused(deep), Refusal::TooDeep);
    let many: Vec<Value> = (0..MAX_NODES).map(|index| json!({"control": "label", "id": format!("l{index}"), "text": "x"})).collect();
    assert_eq!(refused(json!({"control": "column", "id": "all", "children": many})), Refusal::TooMany);
}

#[test]
fn a_drawn_tree_sends_presses_and_changes_by_node_id() {
    let ctx = context();
    let tree = panel();
    let host = Host { prefix: "plugin-panel:drill:main", data: &data };
    let mut fired = Vec::new();
    let mut step = |events: Vec<egui::Event>| {
        frame(&ctx, events, |ui| fired.extend(draw(ui, &tree, &host, &declared).unwrap()));
    };
    step(Vec::new());
    for id in ["title", "peck", "depth", "post"] {
        assert!(solidcraft_ui_registry::rect_of(&format!("plugin-panel:drill:main:{id}")).is_some(), "{id} publishes its handle");
    }
    let post = solidcraft_ui_registry::rect_of("plugin-panel:drill:main:post").unwrap().center();
    step(pointer(post, true));
    step(pointer(post, false));
    step(Vec::new());
    let peck = solidcraft_ui_registry::rect_of("plugin-panel:drill:main:peck").unwrap().left_center() + egui::vec2(6.0, 0.0);
    step(pointer(peck, true));
    step(pointer(peck, false));
    assert_eq!(
        fired,
        vec![
            Fired { id: "post".into(), kind: EventKind::Press, entry: "post".into(), value: None },
            Fired { id: "peck".into(), kind: EventKind::Change, entry: "set-peck".into(), value: Some(json!(true)) },
        ]
    );
}

#[test]
fn a_refused_tree_draws_nothing_and_sends_nothing() {
    let ctx = context();
    let tree = json!({"control": "column", "id": "a", "children": [{"control": "iframe", "id": "b"}]});
    let host = Host { prefix: "plugin-panel:x:y", data: &data };
    let mut result = None;
    frame(&ctx, Vec::new(), |ui| result = Some(draw(ui, &tree, &host, &declared)));
    assert_eq!(result, Some(Err(Refusal::UnknownControl { control: "iframe".into() })));
    assert!(solidcraft_ui_registry::rect_of("plugin-panel:x:y:a").is_none());
}

#[test]
fn toolbar_flags_resolve_with_disabled_missing_data() {
    let data = |path: &str| match path {
        "/yes" => Some(serde_json::json!(true)),
        "/no" => Some(serde_json::json!(false)),
        "/text" => Some(serde_json::json!("true")),
        _ => None,
    };
    for (value, expected) in [
        (serde_json::json!({"bind": "/yes"}), true),
        (serde_json::json!({"bind": "/no"}), false),
        (serde_json::json!({"bind": "/missing"}), false),
        (serde_json::json!({"bind": "/text"}), false),
        (serde_json::json!({"bind": "bad"}), false),
        (serde_json::json!(false), false),
        (serde_json::json!(true), true),
    ] {
        assert_eq!(super::resolve_flag(Some(&value), &data, true, false), expected, "{value}");
    }
    assert!(super::resolve_flag(None, &data, true, false));
}

/// Two cards, the first wired into the second, in a `graph`.
fn graph_data(path: &str) -> Option<Value> {
    let graph = json!({
        "nodes": [
            {"id": "1", "title": "Number", "x": 0, "y": 60, "role": "accent", "note": "12",
             "inputs": [{"key": "value", "label": "Value", "value": 12.0, "min": 0, "max": 100, "step": 1}],
             "outputs": [{"key": "out", "label": "Number"}]},
            {"id": "2", "title": "Box", "x": 300, "y": 60, "role": "ok", "note": "Built",
             "inputs": [{"key": "width", "label": "Width"}, {"key": "depth", "label": "Depth", "value": 20.0, "min": 0, "max": 100, "step": 1}],
             "outputs": [{"key": "out", "label": "Body"}]}
        ],
        "wires": [{"from": ["1", "out"], "to": ["2", "width"]}]
    });
    match path {
        "/graph" => Some(Value::String(graph.to_string())),
        "/palette" => Some(Value::String(json!([{"id": "box", "label": "Box", "words": "cuboid"}, {"id": "ball", "label": "Ball"}]).to_string())),
        _ => None,
    }
}

/// One frame of the sample graph in a window wide enough to draw it at its own size.
fn graph_frame(ctx: &egui::Context, events: Vec<egui::Event>, edits: &mut Vec<Value>) -> egui::FullOutput {
    let tree = json!({"control": "graph", "id": "graph", "graph": {"bind": "/graph"}, "palette": {"bind": "/palette"},
        "search_hint": "Search nodes", "on_change": "post"});
    let host = Host { prefix: "plugin-panel:nodes:main", data: &graph_data };
    let screen_rect = Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(900.0, 420.0)));
    ctx.run_ui(egui::RawInput { screen_rect, events, focused: true, ..Default::default() }, |ui| {
        solidcraft_ui_registry::clear_handles();
        for fired in draw(ui, &tree, &host, &declared).unwrap() {
            assert_eq!((fired.id.as_str(), fired.kind, fired.entry.as_str()), ("graph", EventKind::Change, "post"));
            edits.push(serde_json::from_str(fired.value.unwrap().as_str().unwrap()).unwrap());
        }
    })
}

/// Draws the sample graph for each step's events and returns the edits it sent.
fn graph_edits(ctx: &egui::Context, steps: impl IntoIterator<Item = Vec<egui::Event>>) -> Vec<Value> {
    let mut edits = Vec::new();
    for events in steps {
        graph_frame(ctx, events, &mut edits).textures_delta.clear();
    }
    edits
}

fn graph_rect(name: &str) -> egui::Rect {
    solidcraft_ui_registry::rect_of(&format!("plugin-panel:nodes:main:{name}")).unwrap_or_else(|| panic!("{name} is drawn"))
}

fn drag(from: egui::Pos2, to: egui::Pos2) -> Vec<Vec<egui::Event>> {
    let middle = from + (to - from) * 0.5;
    vec![pointer(from, true), vec![egui::Event::PointerMoved(middle)], vec![egui::Event::PointerMoved(to)], pointer(to, false), Vec::new()]
}

#[test]
fn a_node_graph_sends_one_edit_for_each_thing_the_user_does() {
    let ctx = context();
    assert_eq!(graph_edits(&ctx, [Vec::new(), Vec::new()]), Vec::<Value>::new(), "drawing sends nothing");
    let cuboid = graph_rect("graph:card:2");
    let output = graph_rect("graph:out:1:out").center();
    let depth = graph_rect("graph:in:2:depth").center();
    assert_eq!(graph_edits(&ctx, drag(output, depth)), [json!({"connect": {"from": ["1", "out"], "to": ["2", "depth"]}})]);

    // Pulling a wired input off and letting go over nothing only takes the wire off.
    let width = graph_rect("graph:in:2:width").center();
    let nothing = graph_rect("graph").center_bottom() - egui::vec2(0.0, 12.0);
    assert_eq!(graph_edits(&ctx, drag(width, nothing)), [json!({"disconnect": {"to": ["2", "width"]}})]);

    let title = cuboid.center_top() + egui::vec2(0.0, 14.0);
    let edits = graph_edits(&ctx, drag(title, title + egui::vec2(40.0, 20.0)));
    assert_eq!(edits, [json!({"move": {"id": "2", "x": 340.0, "y": 80.0}})]);

    let delete = graph_rect("graph:card:2").right_top() + egui::vec2(-16.0, 15.0);
    assert_eq!(graph_edits(&ctx, [pointer(delete, true), pointer(delete, false), Vec::new()]), [json!({"delete": "2"})]);
}

#[test]
fn a_node_graph_finds_and_adds_from_its_palette() {
    let ctx = context();
    graph_edits(&ctx, [Vec::new()]);
    let search = graph_rect("graph:search").center();
    graph_edits(&ctx, [pointer(search, true), pointer(search, false), vec![egui::Event::Text("cuboid".into())], Vec::new()]);
    let edits = graph_edits(
        &ctx,
        [
            vec![egui::Event::Key { key: egui::Key::Enter, physical_key: None, pressed: true, repeat: false, modifiers: egui::Modifiers::NONE }],
            Vec::new(),
        ],
    );
    assert_eq!(edits.len(), 1, "{edits:?}");
    assert_eq!(edits[0]["add"]["kind"], "box");
}

#[test]
fn a_node_graph_keeps_its_view_when_a_card_moves_and_fit_brings_it_back() {
    let ctx = context();
    graph_edits(&ctx, [Vec::new()]);
    let (card, other) = (graph_rect("graph:card:2"), graph_rect("graph:card:1"));
    let title = card.center_top() + egui::vec2(0.0, 14.0);
    graph_edits(&ctx, drag(title, title + egui::vec2(200.0, 40.0)));
    assert!((graph_rect("graph:card:2").left() - card.left() - 200.0).abs() < 1.5);
    assert!((graph_rect("graph:card:1").left() - other.left()).abs() < 0.5, "only the dragged card moves");
    let fit = graph_rect("graph").right_top() + egui::vec2(-22.0, 22.0);
    graph_edits(&ctx, [pointer(fit, true), pointer(fit, false), Vec::new(), Vec::new()]);
    let middle = graph_rect("graph:card:1").union(graph_rect("graph:card:2")).center();
    assert!((middle.x - graph_rect("graph").center().x).abs() < 1.5);
}

#[test]
fn a_node_graph_survives_any_text() {
    let ctx = context();
    for text in [
        "",
        "{",
        "[]",
        "{\"nodes\": 3}",
        "{\"nodes\": [{\"x\": 1e999, \"inputs\": [{\"value\": 1, \"min\": 9, \"max\": 0}]}, {}], \"wires\": [{\"from\": [\"\", \"\"]}]}",
    ] {
        let tree = json!({"control": "graph", "id": "graph", "graph": text, "on_change": "post"});
        let host = Host { prefix: "plugin-panel:nodes:odd", data: &|_| None };
        for _ in 0..2 {
            frame(&ctx, Vec::new(), |ui| assert_eq!(draw(ui, &tree, &host, &declared), Ok(Vec::new()), "{text}"));
        }
    }
}

/// Writes the sample graph to the PNG named by `SOLIDCRAFT_NODE_GRAPH_PNG`, to look at.
#[test]
#[ignore = "writes a picture; run it by name with SOLIDCRAFT_NODE_GRAPH_PNG set"]
fn node_graph_picture() {
    let path = std::env::var_os("SOLIDCRAFT_NODE_GRAPH_PNG").expect("SOLIDCRAFT_NODE_GRAPH_PNG is set");
    let ctx = context();
    let mut textures = std::collections::HashMap::new();
    let mut edits = Vec::new();
    let header = egui::pos2(600.0, 155.0);
    for events in [Vec::new(), pointer(header, true), pointer(header, false)] {
        let mut output = graph_frame(&ctx, events, &mut edits);
        textures_update(&mut textures, &output.textures_delta);
        output.textures_delta.clear();
        raster(&ctx, std::mem::take(&mut output.shapes), 2.0, graph_rect("graph"), &textures).save(&path).unwrap();
    }
}
