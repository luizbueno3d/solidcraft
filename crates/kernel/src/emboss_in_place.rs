//! Emboss built in place, without a boolean: where every profile lands on faces of the body that
//! meet smoothly (one face, or the pieces of a spline's extrusion, a ball's patches), the raised
//! or sunk part's faces are made directly and stitched into the body's shell by shared edges.
//!
//! - The faces are cut along each profile's outline (projected along the sketch normal onto
//!   them): an edge between two of them is cut where the outline crosses it, and each face keeps
//!   what lies outside the profiles (the island in a profile's hole too).
//! - The top (raised) or the floor (sunk) is the faces' surface moved by the depth, fitted over
//!   the profiles, bounded by the outlines projected onto it.
//! - The walls stand on the outlines along the sketch normal (planes, cylinders or extrusions of
//!   the sketch curves), between the faces and the top or floor.
//!
//! Two faces share each edge, run opposite ways, so the shell closes as it is. Anything that
//! cannot be built so (an outline off the faces, something of the body in a sunk part's way, a
//! result that does not close) is refused, and the emboss goes the usual way, by booleans.

use std::collections::HashMap;

use mt::{BoundedCurve, ParametricCurve, ParametricSurface, ParametricSurface3D, SearchNearestParameter};
use solidcraft_geom::{Plane, Region2, Vec2, Vec3};
use truck_modeling::{self as mt, builder};

use crate::body::{Body, Solid, from_p3, p3, v3};
use crate::{KernelError, Result, guard};

fn fail(s: &str) -> KernelError {
    KernelError::Invalid(format!("emboss in place: {s}"))
}

/// What the caller knows of the body round the faces, from its mesh.
pub(crate) struct Ground<'a> {
    /// The body's surface under a sketch point, seen along the sketch normal: a point on it,
    /// the outward normal there and the face.
    pub under: &'a dyn Fn(Vec2) -> Option<(Vec3, Vec3, usize)>,
    /// The first face a ray from a point along a direction meets, and how far along it.
    pub ray: &'a dyn Fn(Vec3, Vec3) -> Option<(f64, usize)>,
    /// How far the mesh may stray from the surfaces (mm).
    pub near: f64,
}

fn vec3(v: mt::Vector3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// The point of `s` over the sketch point `q` (seen along the sketch normal), searched from
/// the parameters `hint` by Newton's method on the sketch coordinates.
fn over<S: ParametricSurface<Point = mt::Point3, Vector = mt::Vector3>>(
    s: &S,
    plane: &Plane,
    q: Vec2,
    hint: (f64, f64),
    tol: f64,
) -> Option<((f64, f64), Vec3)> {
    let (mut u, mut v) = hint;
    for _ in 0..60 {
        let p = from_p3(s.subs(u, v));
        let miss = plane.to_local(p) - q;
        if !(miss.is_finite() && u.is_finite() && v.is_finite()) {
            return None;
        }
        if miss.len() <= tol {
            return Some(((u, v), p));
        }
        let (su, sv) = (vec3(s.uder(u, v)), vec3(s.vder(u, v)));
        let (a, b, c, d) = (su.dot(plane.x), sv.dot(plane.x), su.dot(plane.y), sv.dot(plane.y));
        let det = a * d - b * c;
        if det.abs() < 1e-18 {
            return None;
        }
        u -= (d * miss.x - b * miss.y) / det;
        v -= (a * miss.y - c * miss.x) / det;
    }
    None
}

/// A stretch of a profile loop: a sketch curve (in 3D, on the sketch plane) between two of its
/// parameters, and the wall surface it stands on.
#[derive(Clone)]
struct Piece {
    curve: mt::Curve,
    t0: f64,
    t1: f64,
    wall: usize,
}

impl Piece {
    /// The sketch point a fraction `s` of the way along.
    fn at(&self, plane: &Plane, s: f64) -> Vec2 {
        plane.to_local(from_p3(self.curve.subs(self.t0 + (self.t1 - self.t0) * s)))
    }
    fn reversed(&self) -> Piece {
        Piece { t0: self.t1, t1: self.t0, ..self.clone() }
    }
}

/// Twice the signed area of a closed chain of points (positive counter-clockwise).
fn area(pts: &[Vec2]) -> f64 {
    pts.iter().zip(pts.iter().cycle().skip(1)).map(|(a, b)| a.cross(*b)).sum()
}

/// Whether `p` is inside the closed chain `pts` (even-odd).
fn within(pts: &[Vec2], p: Vec2) -> bool {
    let mut inside = false;
    for (a, b) in pts.iter().zip(pts.iter().cycle().skip(1)) {
        if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (b.x - a.x) * (p.y - a.y) / (b.y - a.y) {
            inside = !inside;
        }
    }
    inside
}

/// A face over `surface` bounded by `wires`, which run counter-clockwise about the face's
/// outward normal; `along`: that normal is the surface's own (else the face is turned over).
fn face_of(wires: Vec<mt::Wire>, surface: mt::Surface, along: bool) -> mt::Face {
    if along {
        mt::Face::new_unchecked(wires, surface)
    } else {
        let mut f = mt::Face::new_unchecked(wires.iter().map(|w| w.inverse()).collect(), surface);
        f.invert();
        f
    }
}

/// Points along an edge, in its direction.
fn edge_points(e: &mt::Edge, count: usize) -> Vec<Vec3> {
    let c = e.oriented_curve();
    let (t0, t1) = c.range_tuple();
    (0..count).map(|k| from_p3(c.subs(t0 + (t1 - t0) * k as f64 / count as f64))).collect()
}

/// A place along a profile loop where a wall ends: a corner between two of its curves, or where
/// the outline crosses from one face to the next (over a point of the edge between them).
struct Stop {
    q: Vec2,
    bottom: Vec3,
    /// The crossing: the edge crossed (as the body has it) and its parameter there.
    crossing: Option<(mt::Edge, f64)>,
}

/// One wall's stretch of a loop, from a stop to the next, over one face.
struct Run {
    face: usize,
    wall: usize,
    qs: Vec<Vec2>,
    bottoms: Vec<Vec3>,
    tops: Vec<Vec3>,
}

/// `body` with `regions` of a sketch on `plane` raised (`depth > 0`) or sunk by `depth` on the
/// faces `faces` (in the body's face order), which meet smoothly and which every profile lands
/// on, seen along the sketch normal. `top`: their surface moved by the depth, fitted over the
/// rectangle `lo`…`hi` of the sketch (its parameters run 0…1 across it).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emboss_in_place(
    body: &Body,
    plane: &Plane,
    regions: &[Region2],
    depth: f64,
    faces: &[usize],
    top: &mt::BSplineSurface<mt::Point3>,
    lo: Vec2,
    hi: Vec2,
    ground: &Ground,
) -> Result<Body> {
    let all_faces: Vec<mt::Face> = body.solid.face_iter().cloned().collect();
    let surfaces: HashMap<usize, mt::Surface> = faces.iter().filter_map(|f| all_faces.get(*f).map(|face| (*f, face.surface()))).collect();
    if surfaces.len() != faces.len() || faces.is_empty() {
        return Err(fail("no such face"));
    }
    let n = plane.normal();
    let size = body.size().max(1e-6);
    let tol = (size * 1e-10).max(1e-10);
    // Points along the outlines this far apart at most (mm), so that the curves through them
    // stay on both surfaces they lie on.
    let step = (size * 2e-3).clamp(0.02, 0.2);
    let span = Vec2::new(hi.x - lo.x, hi.y - lo.y);
    if !(span.x > 0.0 && span.y > 0.0 && depth.is_finite() && depth != 0.0) {
        return Err(fail("nothing to emboss"));
    }
    // Profiles inside another's hole stand on that hole's island, which is not built here.
    for (i, a) in regions.iter().enumerate() {
        for (j, b) in regions.iter().enumerate() {
            if i != j && a.holes.iter().any(|h| h.contains(b.interior_point())) {
                return Err(fail("a profile lies inside another's hole"));
            }
        }
    }
    let inside_any = |q: Vec2| regions.iter().any(|r| r.contains(q));
    // The point of the faces over a sketch point and its face, searched from where the last
    // lookup on that face ended (else from the mesh).
    let hints: std::cell::RefCell<HashMap<usize, (f64, f64)>> = Default::default();
    let on_faces = |q: Vec2| -> Option<(usize, Vec3)> {
        let (hit, _, f) = (ground.under)(q)?;
        let surface = surfaces.get(&f)?;
        let from_mesh = || surface.search_nearest_parameter(p3(hit), None, 100);
        let hint = hints.borrow().get(&f).copied();
        let (uv, p) = hint.and_then(|h| over(surface, plane, q, h, tol)).or_else(|| over(surface, plane, q, from_mesh()?, tol))?;
        if (plane.height(p) - plane.height(hit)).abs() > ground.near {
            return None;
        }
        hints.borrow_mut().insert(f, uv);
        Some((f, p))
    };
    let on_top = |q: Vec2| over(top, plane, q, ((q.x - lo.x) / span.x, (q.y - lo.y) / span.y), tol).map(|(_, p)| p);
    // Each point of the top or floor lies on the right side of the faces, the depth off them at
    // most a little more than the depth over the steepest slope there could make it.
    let sides_ok = |b: Vec3, t: Vec3| {
        let rise = plane.height(t) - plane.height(b);
        rise * depth.signum() > depth.abs() * 0.5 && rise.abs() < depth.abs() * 50.0 + 1.0
    };
    // The edge between two faces nearest a point, and where the outline over the piece crosses
    // it: the piece's parameter (as a fraction) and the edge's.
    let crossing = |a: usize, b: usize, piece: &Piece, s0: f64, s1: f64, near: Vec3| -> Option<(mt::Edge, f64, f64)> {
        let (fa, fb) = (all_faces.get(a)?, all_faces.get(b)?);
        let theirs: Vec<mt::EdgeID> = fb.boundaries().iter().flat_map(|w| w.edge_iter().map(|e| e.id())).collect();
        let shared: Vec<mt::Edge> =
            fa.boundaries().iter().flat_map(|w| w.edge_iter().cloned().collect::<Vec<_>>()).filter(|e| theirs.contains(&e.id())).collect();
        let edge = shared.into_iter().min_by(|x, y| {
            let d = |e: &mt::Edge| edge_points(e, 32).iter().map(|p| p.dist(near)).fold(f64::INFINITY, f64::min);
            d(x).total_cmp(&d(y))
        })?;
        let c = edge.curve();
        let (e0, e1) = c.range_tuple();
        let mut t = (0..=32)
            .map(|k| e0 + (e1 - e0) * k as f64 / 32.0)
            .min_by(|x, y| from_p3(c.subs(*x)).dist(near).total_cmp(&from_p3(c.subs(*y)).dist(near)))?;
        let mut s = 0.5 * (s0 + s1);
        let h = 1e-7;
        for _ in 0..60 {
            let miss = plane.to_local(from_p3(c.subs(t))) - piece.at(plane, s);
            if miss.len() <= tol {
                let margin = (e1 - e0).abs() * 1e-6;
                let inner = t > e0.min(e1) + margin && t < e0.max(e1) - margin;
                let spread = (s1 - s0).abs();
                return (inner && s >= s0.min(s1) - spread && s <= s0.max(s1) + spread).then_some((edge, s, t));
            }
            let dq = (piece.at(plane, s + h) - piece.at(plane, s - h)) * (0.5 / h);
            let de = plane.to_local(from_p3(c.subs(t)) + vec3(c.der(t))) - plane.to_local(from_p3(c.subs(t)));
            // miss(s, t) = E(t) - q(s): its derivatives are -dq along s and de along t.
            let det = de.x * dq.y - dq.x * de.y;
            if det.abs() < 1e-18 {
                return None;
            }
            let ds = (de.y * miss.x - de.x * miss.y) / det;
            let dt = (dq.y * miss.x - dq.x * miss.y) / det;
            s -= ds;
            t -= dt;
            if !(s.is_finite() && t.is_finite()) {
                return None;
            }
        }
        None
    };
    // The walls run from well under the body to well over the top.
    let (h0, h1) = (-(2.0 * size + 2.0 * depth.abs() + 1.0), 2.0 * depth.abs() + 1.0);
    let mut walls: Vec<mt::Surface> = Vec::new();
    // Each region's loops: the outer one first, every one with the region on its left.
    let mut all: Vec<Vec<Vec<Piece>>> = Vec::new();
    for region in regions {
        let mut loops: Vec<Vec<Piece>> = Vec::new();
        for edges in crate::build::region_loop_edges(plane, region)? {
            let mut pieces = Vec::new();
            for e in &edges {
                let wall = guard("emboss wall", || Ok(builder::tsweep(&builder::translated(e, v3(n * h0)), v3(n * (h1 - h0)))))?;
                walls.push(wall.surface());
                let curve = e.oriented_curve();
                let (t0, t1) = curve.range_tuple();
                pieces.push(Piece { curve, t0, t1, wall: walls.len() - 1 });
            }
            // A loop of one curve (a closed spline) gets two stretches, so that its ends are
            // two vertices.
            if pieces.len() == 1
                && let Some(p) = pieces.pop()
            {
                let mid = 0.5 * (p.t0 + p.t1);
                pieces = vec![Piece { t1: mid, ..p.clone() }, Piece { t0: mid, ..p }];
            }
            if pieces.len() < 2 {
                return Err(fail("a profile loop has no curves"));
            }
            loops.push(pieces);
        }
        let signed: Vec<f64> =
            loops.iter().map(|l| area(&l.iter().flat_map(|p| (0..8).map(|k| p.at(plane, k as f64 / 8.0))).collect::<Vec<_>>())).collect();
        let Some(outer) =
            (0..loops.len()).max_by(|a, b| signed.get(*a).map(|x| x.abs()).unwrap_or(0.0).total_cmp(&signed.get(*b).map(|x| x.abs()).unwrap_or(0.0)))
        else {
            return Err(fail("a profile has no loops"));
        };
        let flip = signed.get(outer).copied().unwrap_or(0.0) < 0.0;
        let mut ordered: Vec<Vec<Piece>> = Vec::with_capacity(loops.len());
        for (k, lp) in loops.into_iter().enumerate() {
            let lp = if flip { lp.iter().rev().map(Piece::reversed).collect() } else { lp };
            let sign = signed.get(k).copied().unwrap_or(0.0) * if flip { -1.0 } else { 1.0 };
            if (k == outer) != (sign > 0.0) {
                return Err(fail("a profile's holes do not run against its outline"));
            }
            if k == outer { ordered.insert(0, lp) } else { ordered.push(lp) }
        }
        all.push(ordered);
    }
    // Every loop as its stops and the runs between them: a run from each stop to the next.
    let mut loops_built: Vec<(Vec<Stop>, Vec<Run>)> = Vec::new();
    // Each loop's region, and whether it is that region's outline.
    let mut loop_of: Vec<usize> = Vec::new();
    for (r, loops) in all.iter().enumerate() {
        for pieces in loops {
            let (mut stops, mut runs): (Vec<Stop>, Vec<Run>) = (Vec::new(), Vec::new());
            for p in pieces {
                let length: f64 = (0..16).map(|k| p.at(plane, k as f64 / 16.0).dist(p.at(plane, (k + 1) as f64 / 16.0))).sum();
                let count = ((length / step).ceil() as usize).clamp(4, 4000);
                let samples: Vec<(f64, Vec2, usize, Vec3)> = (0..=count)
                    .map(|k| {
                        let s = k as f64 / count as f64;
                        let q = p.at(plane, s);
                        on_faces(q).map(|(f, b)| (s, q, f, b)).ok_or_else(|| fail("the outline runs off the faces"))
                    })
                    .collect::<Result<_>>()?;
                let Some(&(_, q0, f0, b0)) = samples.first() else { return Err(fail("a profile curve has no points")) };
                stops.push(Stop { q: q0, bottom: b0, crossing: None });
                let mut run = Run { face: f0, wall: p.wall, qs: vec![q0], bottoms: vec![b0], tops: Vec::new() };
                for pair in samples.windows(2) {
                    let [(sa, _, fa, ba), (sb, qb, fb, bb)] = pair else { continue };
                    if fa != fb {
                        let (edge, s, t) = crossing(*fa, *fb, p, *sa, *sb, (*ba + *bb) * 0.5)
                            .ok_or_else(|| fail("the outline's crossing between faces cannot be found"))?;
                        let x = from_p3(edge.curve().subs(t));
                        let qx = p.at(plane, s);
                        run.qs.push(qx);
                        run.bottoms.push(x);
                        runs.push(std::mem::replace(&mut run, Run { face: *fb, wall: p.wall, qs: vec![qx], bottoms: vec![x], tops: Vec::new() }));
                        stops.push(Stop { q: qx, bottom: x, crossing: Some((edge, t)) });
                    }
                    run.qs.push(*qb);
                    run.bottoms.push(*bb);
                }
                runs.push(run);
            }
            // Each run ends where the next starts: the same point, so the same vertex.
            let m = runs.len();
            if m != stops.len() || m < 2 {
                return Err(fail("a profile loop cannot be followed"));
            }
            for k in 0..m {
                let next = stops.get((k + 1) % m).map(|s| (s.q, s.bottom));
                if let (Some((q, b)), Some(run)) = (next, runs.get_mut(k)) {
                    if let Some(last) = run.qs.last_mut() {
                        *last = q;
                    }
                    if let Some(last) = run.bottoms.last_mut() {
                        *last = b;
                    }
                }
            }
            for run in &mut runs {
                run.tops =
                    run.qs.iter().map(|q| on_top(*q).ok_or_else(|| fail("the top cannot be found over the outline"))).collect::<Result<_>>()?;
                if !run.bottoms.iter().zip(&run.tops).all(|(b, t)| sides_ok(*b, *t)) {
                    return Err(fail("the moved surface folds over"));
                }
            }
            loops_built.push((stops, runs));
            loop_of.push(r);
        }
    }
    // Inside the profiles the top or floor stays on its side of the faces, and a sunk part's
    // room is clear of the rest of the body: from the floor straight up the faces are met first.
    let (mut lo_q, mut hi_q) = (Vec2::new(f64::INFINITY, f64::INFINITY), Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY));
    for (_, runs) in &loops_built {
        for q in runs.iter().flat_map(|r| &r.qs) {
            lo_q = Vec2::new(lo_q.x.min(q.x), lo_q.y.min(q.y));
            hi_q = Vec2::new(hi_q.x.max(q.x), hi_q.y.max(q.y));
        }
    }
    const GRID: usize = 24;
    let mut probes: Vec<Vec2> = loops_built.iter().flat_map(|(_, runs)| runs.iter().filter_map(|r| r.qs.get(r.qs.len() / 2).copied())).collect();
    for i in 0..=GRID {
        for j in 0..=GRID {
            let q = Vec2::new(lo_q.x + (hi_q.x - lo_q.x) * i as f64 / GRID as f64, lo_q.y + (hi_q.y - lo_q.y) * j as f64 / GRID as f64);
            if inside_any(q) {
                probes.push(q);
            }
        }
    }
    for q in probes {
        let (_, b) = on_faces(q).ok_or_else(|| fail("a profile runs off the faces"))?;
        let t = on_top(q).ok_or_else(|| fail("the top cannot be found inside a profile"))?;
        if !sides_ok(b, t) {
            return Err(fail("the moved surface folds over"));
        }
        if depth < 0.0 {
            let room = plane.height(b) - plane.height(t);
            // Three rays a hair apart: one cast exactly along an edge between two faces'
            // facets can slip between them.
            let hair = (size * 1e-7).max(1e-9);
            let clear = [Vec2::new(0.0, 0.0), Vec2::new(hair, hair * 0.37), Vec2::new(hair * -0.53, -hair)].iter().any(|d| {
                matches!((ground.ray)(t + plane.dir_to_world(*d), n), Some((reach, f)) if surfaces.contains_key(&f) && reach >= room - ground.near * 4.0 - 1e-6)
            });
            if !clear {
                return Err(fail("something of the body lies where the sunk part would be"));
            }
        }
    }
    // The vertices and edges: at each stop a vertex on the faces (on the edge crossed, for a
    // crossing) and one on the top, and the wall's side between them; along each run an edge on
    // the face and one on the top.
    let fit_edge = |a: &mt::Vertex, b: &mt::Vertex, pts: &[Vec3]| -> Result<mt::Edge> {
        let pts: Vec<mt::Point3> = pts.iter().map(|p| p3(*p)).collect();
        let curve = crate::splitface::fit(&pts, size)?;
        mt::Edge::try_new(a, b, curve).map_err(|e| fail(&format!("an edge cannot be made ({e})")))
    };
    // Edge ids crossed → (parameter, vertex) of each crossing, to cut those edges at.
    let mut cuts: HashMap<mt::EdgeID, (mt::Edge, Vec<(f64, mt::Vertex)>)> = HashMap::new();
    // Each run's edge on its face, and the face it is on.
    let mut on_base: Vec<(usize, mt::Edge)> = Vec::new();
    let mut walls_made: Vec<mt::Face> = Vec::new();
    // Each region's loops of top edges.
    let mut tops: Vec<Vec<Vec<mt::Edge>>> = vec![Vec::new(); regions.len()];
    for ((stops, runs), r) in loops_built.iter().zip(&loop_of) {
        let m = stops.len();
        let vb: Vec<mt::Vertex> = stops.iter().map(|s| mt::Vertex::new(p3(s.bottom))).collect();
        let vt: Vec<mt::Vertex> = runs.iter().filter_map(|run| run.tops.first().map(|p| mt::Vertex::new(p3(*p)))).collect();
        if vt.len() != m {
            return Err(fail("a profile loop has no points"));
        }
        for (stop, v) in stops.iter().zip(&vb) {
            if let Some((edge, t)) = &stop.crossing {
                cuts.entry(edge.id()).or_insert_with(|| (edge.clone(), Vec::new())).1.push((*t, v.clone()));
            }
        }
        let mut up = Vec::with_capacity(m);
        for (a, b) in vb.iter().zip(&vt) {
            up.push(
                mt::Edge::try_new(a, b, mt::Curve::Line(mt::Line(a.point(), b.point())))
                    .map_err(|e| fail(&format!("a wall's side cannot be made ({e})")))?,
            );
        }
        let mut loop_tops = Vec::with_capacity(m);
        for (k, run) in runs.iter().enumerate() {
            let (Some(b0), Some(b1), Some(t0), Some(t1), Some(rise0), Some(rise1)) =
                (vb.get(k), vb.get((k + 1) % m), vt.get(k), vt.get((k + 1) % m), up.get(k), up.get((k + 1) % m))
            else {
                return Err(fail("a wall cannot be made"));
            };
            let lower = fit_edge(b0, b1, &run.bottoms)?;
            let upper = fit_edge(t0, t1, &run.tops)?;
            // The wall's outward normal: off the region for a raised part, into it (the pit)
            // for a sunk one. The region lies on the loop's left.
            let mid = run.qs.len() / 2;
            let (Some(qa), Some(qb), Some(bm), Some(tm)) =
                (run.qs.get(mid.saturating_sub(1)), run.qs.get((mid + 1).min(run.qs.len() - 1)), run.bottoms.get(mid), run.tops.get(mid))
            else {
                return Err(fail("a wall cannot be made"));
            };
            let along = *qb - *qa;
            let right = Vec2::new(along.y, -along.x);
            let outward = plane.dir_to_world(if depth > 0.0 { right } else { right * -1.0 });
            let wall = walls.get(run.wall).cloned().ok_or_else(|| fail("a wall is missing"))?;
            let probe = (*bm + *tm) * 0.5;
            let (u, v) = wall.search_nearest_parameter(p3(probe), None, 100).ok_or_else(|| fail("a wall's surface cannot be found"))?;
            let natural = vec3(wall.normal(u, v));
            let wire: mt::Wire = vec![lower.clone(), rise1.clone(), upper.inverse(), rise0.inverse()].into();
            walls_made.push(face_of(vec![wire], wall, natural.dot(outward) > 0.0));
            on_base.push((run.face, lower));
            loop_tops.push(upper);
        }
        tops.get_mut(*r).ok_or_else(|| fail("a profile is missing"))?.push(loop_tops);
    }
    let mut made: Vec<mt::Face> = walls_made;
    for (region, loops) in regions.iter().zip(&tops) {
        let wires: Vec<mt::Wire> = loops.iter().map(|lp| lp.clone().into()).collect();
        let q = region.interior_point();
        let natural = vec3(top.normal((q.x - lo.x) / span.x, (q.y - lo.y) / span.y));
        made.push(face_of(wires, mt::Surface::BSplineSurface(top.clone()), natural.dot(n) > 0.0));
    }
    // The edges crossed, cut at the crossings: their pieces in each edge's own direction.
    let mut pieces: HashMap<mt::EdgeID, Vec<mt::Edge>> = HashMap::new();
    for (id, (edge, mut at)) in cuts {
        let abs = if edge.orientation() { edge.clone() } else { edge.inverse() };
        let c = abs.curve();
        let (e0, e1) = c.range_tuple();
        // `t` is the parameter of the edge's curve as the body has it: along the absolute edge.
        let rising = e1 > e0;
        at.sort_by(|a, b| if rising { a.0.total_cmp(&b.0) } else { b.0.total_cmp(&a.0) });
        let mut rest = abs;
        let mut out = Vec::with_capacity(at.len() + 1);
        for (t, v) in at {
            // A cut piece may be numbered afresh (a line's runs 0…1 again): the crossing is
            // found on it by its point.
            let rc = rest.curve();
            let t = if from_p3(rc.subs(t)).dist(from_p3(v.point())) <= tol * 10.0 {
                t
            } else {
                rc.search_nearest_parameter(v.point(), None, 100).unwrap_or(t)
            };
            let (a, b) = rest.cut_with_parameter(&v, t).ok_or_else(|| fail("an edge cannot be cut where the outline crosses it"))?;
            out.push(a);
            rest = b;
        }
        out.push(rest);
        pieces.insert(id, out);
    }
    // Each face cut along the outlines keeps what lies outside the profiles: its own edges (the
    // crossed ones in pieces) outside them, and the outline's edges on it run backwards.
    let mut rec = crate::record::Rebuild::default();
    let mut replaced: HashMap<mt::FaceID, Vec<mt::Face>> = HashMap::new();
    for f in faces {
        let Some(face) = all_faces.get(*f) else { continue };
        let own_runs: Vec<&mt::Edge> = on_base.iter().filter(|(g, _)| g == f).map(|(_, e)| e).collect();
        let touched = !own_runs.is_empty() || face.boundaries().iter().flat_map(|w| w.edge_iter()).any(|e| pieces.contains_key(&e.id()));
        let mut kept: Vec<mt::Edge> = Vec::new();
        for e in face.boundaries().iter().flat_map(|w| w.edge_iter().cloned().collect::<Vec<_>>()) {
            let parts: Vec<mt::Edge> = match pieces.get(&e.id()) {
                Some(p) if e.orientation() => p.clone(),
                Some(p) => p.iter().rev().map(|x| x.inverse()).collect(),
                None => vec![e.clone()],
            };
            for part in parts {
                let mid = edge_points(&part, 2).get(1).copied().unwrap_or_else(|| from_p3(part.front().point()));
                if !inside_any(plane.to_local(mid)) {
                    kept.push(part);
                }
            }
        }
        if !touched {
            if kept.is_empty() {
                // Wholly under a profile: gone.
                replaced.insert(face.id(), Vec::new());
            }
            continue;
        }
        kept.extend(own_runs.iter().map(|e| e.inverse()));
        // Chained into loops, end to start.
        let mut pool = kept;
        let mut loops: Vec<Vec<mt::Edge>> = Vec::new();
        while let Some(first) = pool.pop() {
            let start = first.front().id();
            let mut at = first.back().id();
            let mut lp = vec![first];
            while at != start {
                let found: Vec<usize> = pool.iter().enumerate().filter(|(_, e)| e.front().id() == at).map(|(i, _)| i).collect();
                let [k] = found.as_slice() else { return Err(fail("a cut face's edges do not chain into loops")) };
                let e = pool.remove(*k);
                at = e.back().id();
                lp.push(e);
                if lp.len() > 100_000 {
                    return Err(fail("a cut face's loop does not close"));
                }
            }
            loops.push(lp);
        }
        // Seen from the sketch: loops round counter-clockwise bound pieces of the face, the
        // others are holes in the piece that holds them.
        let shapes: Vec<Vec<Vec2>> = loops.iter().map(|lp| lp.iter().flat_map(|e| edge_points(e, 8)).map(|p| plane.to_local(p)).collect()).collect();
        let (mut outers, mut holes): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        for (k, s) in shapes.iter().enumerate() {
            if area(s) > 0.0 { outers.push(k) } else { holes.push(k) }
        }
        let mut new_faces = Vec::with_capacity(outers.len());
        let mut placed = vec![false; holes.len()];
        for o in &outers {
            let Some(outline) = shapes.get(*o) else { continue };
            let mut wires: Vec<mt::Wire> = loops.get(*o).map(|l| vec![l.clone().into()]).unwrap_or_default();
            for (h, slot) in holes.iter().zip(placed.iter_mut()) {
                let Some(first) = shapes.get(*h).and_then(|s| s.first()) else { continue };
                if !*slot && within(outline, *first) {
                    *slot = true;
                    wires.extend(loops.get(*h).map(|l| -> mt::Wire { l.clone().into() }));
                }
            }
            let abs: Vec<mt::Wire> = if face.orientation() { wires } else { wires.iter().map(|w| w.inverse()).collect() };
            let mut nf = mt::Face::new_unchecked(abs, face.surface());
            if !face.orientation() {
                nf.invert();
            }
            rec.face(&nf, face);
            new_faces.push(nf);
        }
        if placed.iter().any(|p| !p) {
            return Err(fail("a hole of a cut face lies in none of its pieces"));
        }
        replaced.insert(face.id(), new_faces);
    }
    for f in &made {
        rec.made(f, Vec::new());
    }
    let mut shells = Vec::new();
    let mut added = false;
    for sh in body.solid.boundaries() {
        let mut out: Vec<mt::Face> = Vec::with_capacity(sh.face_iter().count() + made.len());
        let mut here = false;
        for f in sh.face_iter() {
            match replaced.get(&f.id()) {
                Some(new) => {
                    out.extend(new.iter().cloned());
                    here = true;
                }
                None => out.push(f.clone()),
            }
        }
        if here && !added {
            out.extend(made.iter().cloned());
            added = true;
        }
        let shell = mt::Shell::from(out);
        if shell.shell_condition() != mt::ShellCondition::Closed {
            return Err(fail("the faces do not close"));
        }
        shells.push(shell);
    }
    if !added {
        return Err(fail("the faces are in no shell"));
    }
    let out = crate::record::rebuilt(Solid::new_unchecked(shells), &[&body.solid], &rec)?;
    // Sound as a solid ([`Body::validity`]'s checks, its volume measured once for both checks
    // below: measuring is most of the time an emboss in place takes).
    let mut problems: Vec<String> = out
        .solid
        .boundaries()
        .iter()
        .enumerate()
        .filter_map(|(i, sh)| {
            let c = sh.shell_condition();
            (c != truck_topology::shell::ShellCondition::Closed).then(|| format!("shell {i} is {c:?}, not closed"))
        })
        .collect();
    let missing = out.unmeshed_faces();
    if missing > 0 {
        problems.push(format!("{missing} face(s) don't mesh"));
    }
    if !problems.is_empty() {
        return Err(fail(&problems.join("; ")));
    }
    let after = crate::measure_mass(&out)?.volume;
    if !(after.is_finite() && after > 0.0) {
        return Err(fail(&format!("volume {after}")));
    }
    // The volume changes the right way, by about the profiles' area times the depth (more on a
    // slope, where the part is deeper along the sketch normal than across the faces).
    let before = crate::measure_mass(body)?.volume;
    let plain: f64 = regions.iter().map(|r| r.area().abs()).sum::<f64>() * depth.abs();
    let change = (after - before) * depth.signum();
    if !(change > plain * 0.8 && change < plain * 60.0 + 1e-6) {
        return Err(fail(&format!("the volume changes by {change:.4} instead of about {plain:.4}")));
    }
    Ok(out)
}
