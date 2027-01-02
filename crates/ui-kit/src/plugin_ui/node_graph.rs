//! The `graph` control: cards joined by wires on a canvas that pans and zooms.
//!
//! The plugin owns the graph. It gives the cards, wires and palette as JSON and gets one JSON edit
//! back for each thing the user does; the picture follows when the plugin sends its new graph.
//! Until then a moved card stays where the user left it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use egui::{Color32, Pos2, Rect, Response, Sense, Shape, Stroke, Ui, UiBuilder, pos2, vec2};
use serde::Deserialize;
use serde_json::{Value, json};
use solidcraft_theme::Tokens;

use super::{Node, Out};
use crate::{bare_icon_button_at, compact_number_field, search_field, text};

/// What a graph may hold; a larger one draws its first cards and wires only.
pub const MAX_CARDS: usize = 2_000;
pub const MAX_WIRES: usize = 10_000;
pub const MAX_PORTS: usize = 64;
/// The palette rows shown for one search.
const MATCHES: usize = 12;
/// How long a move or value the plugin didn't take stays on screen.
const HELD_SECONDS: f64 = 3.0;

const CARD: f32 = 210.0;
const HEADER: f32 = 30.0;
const ROW: f32 = 26.0;
const PORT: f32 = 5.0;
const REACH: f32 = 14.0;
/// The height the search box takes at the top of the canvas.
const SEARCH: f32 = 50.0;

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
struct Graph {
    nodes: Vec<Card>,
    wires: Vec<Wire>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
struct Card {
    id: String,
    title: String,
    x: f32,
    y: f32,
    /// The line under the ports: a result or a problem.
    note: String,
    role: Role,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
}

/// A colour by meaning; the theme picks the colour.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "kebab-case")]
enum Role {
    #[default]
    Dim,
    Accent,
    Ok,
    Warn,
    Danger,
}

impl Role {
    fn ink(self, t: &Tokens) -> Color32 {
        match self {
            Self::Dim => t.text_dim,
            Self::Accent => t.accent,
            Self::Ok => t.form_success,
            Self::Warn => t.warning,
            Self::Danger => t.error,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
struct Port {
    key: String,
    label: String,
    /// An unwired input's own number, edited on the card.
    value: Option<f64>,
    min: Option<f64>,
    max: Option<f64>,
    step: Option<f64>,
}

/// `[card, port]` at each end.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
struct Wire {
    from: [String; 2],
    to: [String; 2],
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
struct Kind {
    id: String,
    label: String,
    /// More words the search finds it by.
    words: String,
}

/// A parsed document and the text it came from, so a frame parses only what changed.
struct Parsed<T>(Arc<(String, T)>);

impl<T> Clone for Parsed<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

fn parsed<T: Default + for<'de> Deserialize<'de> + Send + Sync + 'static>(ui: &Ui, key: &str, source: String) -> (Arc<(String, T)>, bool) {
    let id = ui.scope_id().with(key);
    if let Some(Parsed(old)) = ui.ctx().data(|data| data.get_temp::<Parsed<T>>(id))
        && old.0 == source
    {
        return (old, false);
    }
    let value = serde_json::from_str(&source).unwrap_or_default();
    let new = Arc::new((source, value));
    ui.ctx().data_mut(|data| data.insert_temp(id, Parsed(new.clone())));
    (new, true)
}

#[derive(Clone, Default)]
struct View {
    /// What the canvas shows, and the size of the panel showing it.
    scene: Option<Rect>,
    size: egui::Vec2,
    /// The user moved the view or edited the graph: show the same part until they press Fit.
    pinned: bool,
    /// The cards of the last graph, by id and title.
    known: BTreeSet<(String, String)>,
    selected: Option<String>,
    query: String,
    /// Edits shown before the plugin's graph has them, with the time they were made.
    moved: BTreeMap<String, (Pos2, f64)>,
    typed: BTreeMap<(String, String), (f64, f64)>,
    /// The fixed end of the wire being drawn, and whether that end is an output.
    wire: Option<([String; 2], bool)>,
}

fn finite(value: f32) -> f32 {
    if value.is_finite() { value.clamp(-1.0e6, 1.0e6) } else { 0.0 }
}

fn card_height(card: &Card) -> f32 {
    let rows = card.inputs.len().min(MAX_PORTS) + card.outputs.len().min(MAX_PORTS) + usize::from(!card.note.is_empty());
    HEADER + rows as f32 * ROW + 6.0
}

fn bounds(rects: impl Iterator<Item = Rect>) -> Option<Rect> {
    rects.reduce(Rect::union)
}

fn wire_shape(from: Pos2, to: Pos2, stroke: Stroke) -> Shape {
    let reach = (Rect::from_two_pos(from, to).width() * 0.5).clamp(30.0, 160.0);
    let points = [from, from + vec2(reach, 0.0), to - vec2(reach, 0.0), to];
    egui::epaint::CubicBezierShape::from_points_stroke(points, false, Color32::TRANSPARENT, stroke).into()
}

pub(super) fn draw(ui: &mut Ui, node: &Node<'_>, out: &mut Out<'_>) {
    let (graph, fresh) = parsed::<Graph>(ui, "graph", node.document("graph", out));
    let (palette, _) = parsed::<Vec<Kind>>(ui, "palette", node.document("palette", out));
    let handle = out.handle(node);
    let id = ui.scope_id().with("view");
    let now = ui.input(|input| input.time);
    let mut view = ui.ctx().data(|data| data.get_temp::<View>(id)).unwrap_or_default();
    if fresh {
        view.moved.clear();
        view.typed.clear();
        let cards: BTreeSet<_> = graph.1.nodes.iter().take(MAX_CARDS).map(|card| (card.id.clone(), card.title.clone())).collect();
        // Another graph altogether, not an edit of the last one.
        view.pinned &= cards.intersection(&view.known).count() * 2 > cards.len();
        view.known = cards;
    }
    view.moved.retain(|_, (_, at)| now - *at < HELD_SECONDS);
    view.typed.retain(|_, (_, at)| now - *at < HELD_SECONDS);

    let mut edits: Vec<Value> = Vec::new();
    let height = ui.available_height();
    let height = if height.is_finite() { height.max(220.0) } else { 420.0 };
    let (outer, _) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    let t = Tokens::get();
    ui.painter().rect(outer, t.radius_md, t.timeline, Stroke::new(1.0, t.border), egui::StrokeKind::Inside);

    let fit = bounds(graph.1.nodes.iter().take(MAX_CARDS).map(|card| card_rect(card, &view)));
    let whole = fit.unwrap_or(Rect::from_min_size(Pos2::ZERO, outer.size())).expand(40.0);
    // Cards show at their own size; only a graph larger than the panel is scaled down. The search
    // box lies over the top left, so the cards start below it.
    let top = if palette.1.is_empty() { 0.0 } else { SEARCH };
    let scale = (outer.width() / whole.width()).min((outer.height() - top) / whole.height()).clamp(0.2, 1.0);
    let whole = Rect::from_center_size(whole.center() - vec2(0.0, top * 0.5 / scale), outer.size() / scale);
    let mut scene = match view.scene {
        Some(scene) if view.pinned => Rect::from_center_size(scene.center(), scene.size() * outer.size() / view.size.max(vec2(1.0, 1.0))),
        _ => whole,
    };
    view.size = outer.size();
    ui.scope_builder(UiBuilder::new().max_rect(outer), |ui| {
        ui.set_clip_rect(ui.clip_rect().intersect(outer));
        let canvas = egui::Scene::new().zoom_range(0.2..=1.5).max_inner_size(vec2(1.0e5, 1.0e5)).scroll_zooms(true);
        let response = canvas.show(ui, &mut scene, |ui| cards(ui, &graph.1, &mut view, &handle, &mut edits)).response;
        if response.clicked() {
            view.selected = None;
        }
        view.pinned |= response.changed();
    });
    view.scene = Some(scene);
    if graph.1.nodes.is_empty() {
        let hint = node.text("empty", out);
        let mut ui = above(ui, outer.shrink2(vec2(0.0, outer.height() * 0.4)));
        ui.disable();
        text::paint_anchored(ui.painter(), outer.center(), egui::Align2::CENTER_CENTER, hint, egui::FontId::proportional(t.font_label), t.text_dim);
    }

    overlay(ui, outer, node, out, &palette.1, &handle, &mut view, &mut edits);
    view.pinned |= !edits.is_empty();
    solidcraft_ui_registry::publish_rect(&handle, outer);
    if !view.moved.is_empty() || !view.typed.is_empty() {
        ui.ctx().request_repaint_after(std::time::Duration::from_secs_f64(HELD_SECONDS));
    }
    ui.ctx().data_mut(|data| data.insert_temp(id, view));
    for edit in edits {
        out.change(node, Value::String(edit.to_string()));
    }
}

fn card_rect(card: &Card, view: &View) -> Rect {
    let at = view.moved.get(&card.id).map_or(pos2(finite(card.x), finite(card.y)), |(at, _)| *at);
    Rect::from_min_size(at, vec2(CARD, card_height(card)))
}

/// A `Ui` over the canvas. The canvas is a layer over its parent, so what lies on the canvas needs
/// one over that; it covers `rect` only, as a layer takes every press inside its own rectangle.
fn above(ui: &mut Ui, rect: Rect) -> Ui {
    let layer = egui::LayerId::new(ui.layer_id().order, ui.scope_id().with("above"));
    ui.ctx().set_sublayer(ui.layer_id(), layer);
    let clip = ui.clip_rect().intersect(rect);
    let mut child = ui.new_child(UiBuilder::new().max_rect(rect).layer_id(layer));
    child.set_clip_rect(clip);
    child
}

/// The search box, what it found, and Fit, over the canvas.
#[expect(clippy::too_many_arguments)]
fn overlay(ui: &mut Ui, outer: Rect, node: &Node<'_>, out: &Out<'_>, palette: &[Kind], handle: &str, view: &mut View, edits: &mut Vec<Value>) {
    let t = Tokens::get();
    let fit = Rect::from_min_size(outer.right_top() + vec2(-36.0, 8.0), vec2(28.0, 28.0));
    if bare_icon_button_at(&mut above(ui, fit), fit, "fit", "Fit").clicked() {
        view.pinned = false;
        ui.ctx().request_repaint();
    }
    if palette.is_empty() {
        return;
    }
    let width = (outer.width() - 60.0).clamp(80.0, 260.0);
    let words: Vec<String> = view.query.to_lowercase().split_whitespace().map(str::to_owned).collect();
    let matches = |kind: &&Kind| {
        let text = format!("{} {} {}", kind.label, kind.words, kind.id).to_lowercase();
        words.iter().all(|word| text.contains(word.as_str()))
    };
    let found: Vec<&Kind> = if words.is_empty() { Vec::new() } else { palette.iter().filter(matches).take(MATCHES).collect() };
    let row = crate::row_height() + ui.spacing().item_spacing.y;
    let size = vec2(width + 12.0, 42.0 + found.len() as f32 * row);
    let place = Rect::from_min_size(outer.min + vec2(8.0, 8.0), size.min(outer.size() - vec2(16.0, 16.0)));
    let mut ui = above(ui, place);
    ui.painter().rect(place, t.radius_md, t.panel, Stroke::new(1.0, t.border), egui::StrokeKind::Inside);
    let ui = &mut ui.new_child(UiBuilder::new().max_rect(place.shrink(6.0)));
    let hint = node.text("search_hint", out);
    let search = search_field(ui, ui.scope_id().with("search"), &mut view.query, &hint);
    solidcraft_ui_registry::publish_target(&format!("{handle}:search"), search.rect);
    let first = search.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
    for (index, kind) in found.iter().enumerate() {
        // A right text, even an empty one, keeps the label at the left.
        let row = egui::Button::selectable(false, kind.label.as_str()).right_text("").truncate();
        let row = ui.add(row.min_size(vec2(ui.available_width(), crate::row_height())));
        solidcraft_ui_registry::publish_target(&format!("{handle}:add:{}", kind.id), row.rect);
        let pressed = row.clicked();
        if pressed || (first && index == 0) {
            let at = view.scene.unwrap_or(Rect::ZERO).center() - vec2(CARD * 0.5, HEADER);
            edits.push(json!({"add": {"kind": kind.id, "x": at.x.round(), "y": at.y.round()}}));
            view.query.clear();
            break;
        }
    }
}

fn cards(ui: &mut Ui, graph: &Graph, view: &mut View, handle: &str, edits: &mut Vec<Value>) {
    let t = Tokens::get();
    let cards: Vec<(&Card, Rect)> = graph.nodes.iter().take(MAX_CARDS).map(|card| (card, card_rect(card, view))).collect();
    let mut inputs: BTreeMap<[String; 2], Pos2> = BTreeMap::new();
    let mut outputs: BTreeMap<[String; 2], Pos2> = BTreeMap::new();
    for (card, rect) in &cards {
        let mut y = rect.top() + HEADER + ROW * 0.5;
        for port in card.inputs.iter().take(MAX_PORTS) {
            inputs.insert([card.id.clone(), port.key.clone()], pos2(rect.left(), y));
            y += ROW;
        }
        for port in card.outputs.iter().take(MAX_PORTS) {
            outputs.insert([card.id.clone(), port.key.clone()], pos2(rect.right(), y));
            y += ROW;
        }
    }
    let wires: Vec<&Wire> = graph.wires.iter().take(MAX_WIRES).collect();
    for wire in &wires {
        if let (Some(from), Some(to)) = (outputs.get(&wire.from), inputs.get(&wire.to)) {
            let lit = view.selected.as_ref().is_some_and(|id| *id == wire.from[0] || *id == wire.to[0]);
            let stroke = if lit { Stroke::new(2.5, t.accent) } else { Stroke::new(2.0, t.text_dim) };
            ui.painter().add(wire_shape(*from, *to, stroke));
        }
    }
    let clip = ui.clip_rect();
    for (card, rect) in &cards {
        if rect.expand(REACH).intersects(clip) {
            ui.push_id(&card.id, |ui| draw_card(ui, card, *rect, &wires, view, handle, edits));
        }
    }
    let pointer = ui.input(|input| input.pointer.latest_pos()).and_then(|at| ui.ctx().layer_transform_from_global(ui.layer_id()).map(|t| t * at));
    if let (Some((fixed, output)), Some(pointer)) = (view.wire.clone(), pointer) {
        let (from, others) = if output { (outputs.get(&fixed), &inputs) } else { (inputs.get(&fixed), &outputs) };
        let near = others
            .iter()
            .filter(|(port, _)| port[0] != fixed[0])
            .map(|(port, at)| (port, *at, Rect::from_pos(*at).distance_to_pos(pointer)))
            .filter(|(_, _, away)| *away <= REACH * 1.6)
            .min_by(|a, b| a.2.total_cmp(&b.2));
        let end = near.map_or(pointer, |(_, at, _)| at);
        if let Some(from) = from {
            let (a, b) = if output { (*from, end) } else { (end, *from) };
            ui.painter().add(wire_shape(a, b, Stroke::new(2.5, t.accent)));
        }
        if !ui.input(|input| input.pointer.primary_down()) {
            view.wire = None;
            if let Some((other, ..)) = near {
                let (from, to) = if output { (&fixed, other) } else { (other, &fixed) };
                edits.push(json!({"connect": {"from": from, "to": to}}));
            }
        }
    }
}

fn draw_card(ui: &mut Ui, card: &Card, rect: Rect, wires: &[&Wire], view: &mut View, handle: &str, edits: &mut Vec<Value>) {
    let t = Tokens::get();
    let chosen = view.selected.as_deref() == Some(card.id.as_str());
    let header = Rect::from_min_size(rect.min, vec2(rect.width(), HEADER));
    let body = ui.interact(rect, ui.scope_id().with("body"), Sense::click_and_drag());
    let edge = if chosen { Stroke::new(2.0, t.accent) } else { Stroke::new(1.0, t.border) };
    ui.painter().rect(rect, t.radius_lg, t.panel, edge, egui::StrokeKind::Inside);
    ui.painter().rect_filled(header.shrink(1.0), t.radius_lg, if chosen { t.accent_soft } else { t.panel_header });
    ui.painter().circle_filled(header.left_center() + vec2(13.0, 0.0), 4.0, card.role.ink(&t));
    let title = Rect::from_min_max(header.min + vec2(24.0, 0.0), header.max - vec2(if chosen { 30.0 } else { 8.0 }, 0.0));
    text::paint_text(ui, title, &card.title, egui::FontId::proportional(t.font_label), t.text, false);
    publish(ui, &format!("{handle}:card:{}", card.id), rect);
    if (body.clicked() || body.drag_started()) && !chosen {
        view.selected = Some(card.id.clone());
    }
    drag_card(ui, card, rect, &body, view, edits);
    if chosen {
        let delete = Rect::from_center_size(header.right_center() - vec2(16.0, 0.0), vec2(22.0, 22.0));
        if bare_icon_button_at(ui, delete, "delete", "Delete").clicked() {
            view.selected = None;
            edits.push(json!({"delete": card.id}));
        }
    }
    let mut y = header.bottom();
    for port in card.inputs.iter().take(MAX_PORTS) {
        let row = Rect::from_min_size(pos2(rect.left(), y), vec2(rect.width(), ROW));
        ui.push_id(("in", &port.key), |ui| input(ui, card, port, row, wires, view, handle, edits));
        y += ROW;
    }
    for port in card.outputs.iter().take(MAX_PORTS) {
        let row = Rect::from_min_size(pos2(rect.left(), y), vec2(rect.width(), ROW));
        text::paint_anchored(
            ui.painter(),
            row.right_center() - vec2(14.0, 0.0),
            egui::Align2::RIGHT_CENTER,
            &port.label,
            egui::FontId::proportional(t.font_small),
            t.text_dim,
        );
        let key = [card.id.clone(), port.key.clone()];
        let wired = wires.iter().any(|wire| wire.from == key);
        let dot = ui.push_id(("out", &port.key), |ui| port_dot(ui, row.right_center(), wired)).inner;
        publish(ui, &format!("{handle}:out:{}:{}", card.id, port.key), dot.rect);
        if dot.drag_started() {
            view.wire = Some((key, true));
        }
        y += ROW;
    }
    if !card.note.is_empty() {
        let row = Rect::from_min_size(pos2(rect.left() + 12.0, y), vec2(rect.width() - 24.0, ROW));
        text::paint_text(ui, row, &card.note, egui::FontId::proportional(t.font_small), card.role.ink(&t), false);
    }
}

/// Publishes a part of the canvas where it is on the screen.
fn publish(ui: &Ui, name: &str, rect: Rect) {
    let on_screen = ui.ctx().layer_transform_to_global(ui.layer_id()).map_or(rect, |to_global| to_global * rect);
    solidcraft_ui_registry::publish_target(name, on_screen);
}

fn drag_card(ui: &Ui, card: &Card, rect: Rect, body: &Response, view: &mut View, edits: &mut Vec<Value>) {
    let now = ui.input(|input| input.time);
    if body.dragged_by(egui::PointerButton::Primary) {
        view.pinned = true;
        view.moved.insert(card.id.clone(), (rect.min + body.drag_delta(), now));
    }
    if body.drag_stopped()
        && let Some((at, since)) = view.moved.get_mut(&card.id)
    {
        *at = pos2(at.x.round(), at.y.round());
        *since = now;
        edits.push(json!({"move": {"id": card.id, "x": at.x, "y": at.y}}));
    }
}

#[expect(clippy::too_many_arguments)]
fn input(ui: &mut Ui, card: &Card, port: &Port, row: Rect, wires: &[&Wire], view: &mut View, handle: &str, edits: &mut Vec<Value>) {
    let t = Tokens::get();
    let key = [card.id.clone(), port.key.clone()];
    let wire = wires.iter().find(|wire| wire.to == key);
    let field = Rect::from_min_max(pos2(row.right() - 84.0, row.top() + 2.0), row.max - vec2(8.0, 2.0));
    let editable = port.value.filter(|value| wire.is_none() && value.is_finite());
    let right = if editable.is_some() { field.left() - 4.0 } else { row.right() - 8.0 };
    let label = Rect::from_min_max(row.min + vec2(14.0, 0.0), pos2(right, row.bottom()));
    text::paint_text(ui, label, &port.label, egui::FontId::proportional(t.font_small), t.text, false);
    let dot = port_dot(ui, row.left_center(), wire.is_some());
    publish(ui, &format!("{handle}:in:{}:{}", card.id, port.key), dot.rect);
    if dot.drag_started() {
        // Pulling a wired input takes its wire off; let go on another port to join it there.
        view.wire = match wire {
            Some(wire) => {
                edits.push(json!({"disconnect": {"to": key}}));
                Some((wire.from.clone(), true))
            }
            None => Some((key.clone(), false)),
        };
    }
    let Some(source) = editable else { return };
    let typed = (key[0].clone(), key[1].clone());
    let mut value = view.typed.get(&typed).map_or(source, |(value, _)| *value);
    let before = value;
    let (min, max) = (port.min.unwrap_or(f64::MIN), port.max.unwrap_or(f64::MAX));
    let range = if min <= max { min..=max } else { f64::MIN..=f64::MAX };
    let speed = port.step.filter(|step| *step > 0.0).unwrap_or(0.1);
    let response = ui
        .scope_builder(UiBuilder::new().max_rect(field).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
            compact_number_field(ui, &mut value, range, speed, "")
        })
        .inner;
    if value != before {
        let now = ui.input(|input| input.time);
        view.typed.insert(typed, (value, now));
    }
    // One edit when the drag or the typing ends, never one a frame.
    let finished = response.drag_stopped() || response.lost_focus() || (response.changed() && !response.dragged() && !response.has_focus());
    if finished && value != source {
        edits.push(json!({"set": {"id": card.id, "key": port.key, "value": value}}));
    }
}

fn port_dot(ui: &Ui, at: Pos2, wired: bool) -> Response {
    let t = Tokens::get();
    let response = ui.interact(Rect::from_center_size(at, vec2(REACH * 2.0, ROW - 4.0)), ui.scope_id().with("port"), Sense::drag());
    let ink = if response.hovered() || response.dragged() { t.accent } else { t.text_dim };
    ui.painter().circle(at, PORT, if wired { ink } else { t.panel }, Stroke::new(1.5, ink));
    response
}
