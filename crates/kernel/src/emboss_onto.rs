//! Emboss on any face: profiles are projected straight along the sketch normal onto the side of
//! the body that faces the sketch, then raised or sunk by an even depth along that surface's
//! normals. The walls of the raised or sunk part run along the sketch normal.
//!
//! The part is cut from a layer of the faces under the profiles: the faces offset a little the
//! other way (so the layer overlaps the body's surface instead of lying on it) and thickened
//! past the depth, then trimmed to each profile's prism and joined to, or cut from, the body.
//! Where such a layer cannot be cut (a ring, a cone, a free-form face), the part comes from one
//! surface fitted over the profiles instead ([`emboss_fitted`]).
use crate::body::Body;
use crate::ops::{BoolOp, boolean};
use crate::{KernelError, Result};
use solidcraft_geom::{Plane, Region2, Vec2};

fn fail(s: &str) -> KernelError {
    KernelError::Invalid(format!("emboss: {s}"))
}

/// How far a fitted offset face may stray from the true offset (mm).
const FIT: f64 = 0.005;
/// Most profile points looked at.
const SAMPLES: usize = 200_000;

/// The faces of `body` under the profiles as seen along the sketch normal, and the lowest and
/// highest heights (over the sketch plane) at which the profiles land on the body.
fn landing(body: &Body, plane: &Plane, regions: &[Region2], all: bool) -> Result<(Vec<usize>, f64, f64)> {
    let size = body.size();
    let mesh = body.tessellate((size * 2e-4).clamp(1e-4, 0.05))?;
    let n = plane.normal();
    let top = mesh.positions.iter().map(|p| plane.height(*p)).fold(0.0_f64, f64::max) + size + 1.0;
    let tol = (size * 1e-3).clamp(1e-3, 0.1);
    let mut faces: Vec<usize> = Vec::new();
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut seen = 0usize;
    let mut look = |p: Vec2| -> Result<()> {
        seen += 1;
        if seen > SAMPLES {
            return Err(fail("the profiles are too detailed"));
        }
        let from = plane.to_world(p) + n * top;
        let Some((t, tri)) = mesh.raycast(from, n * -1.0) else {
            return if all { Err(fail("the profile must lie over the body, seen square to the sketch")) } else { Ok(()) };
        };
        let face = *mesh.tri_face.get(tri).ok_or_else(|| fail("the body's mesh has no face there"))? as usize;
        if !faces.contains(&face) {
            faces.push(face);
        }
        let h = top - t;
        low = low.min(h);
        high = high.max(h);
        Ok(())
    };
    for region in regions {
        let outline = region.outer.polyline(tol);
        let (mut lo, mut hi) = (Vec2::new(f64::INFINITY, f64::INFINITY), Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY));
        for p in outline.iter() {
            lo = Vec2::new(lo.x.min(p.x), lo.y.min(p.y));
            hi = Vec2::new(hi.x.max(p.x), hi.y.max(p.y));
            look(*p)?;
        }
        for hole in &region.holes {
            for p in hole.polyline(tol).iter() {
                look(*p)?;
            }
        }
        // Inside too: a face wholly within the profile has none of the outline over it.
        const GRID: usize = 24;
        for i in 0..GRID {
            for j in 0..GRID {
                let p = Vec2::new(lo.x + (hi.x - lo.x) * (i as f64 + 0.5) / GRID as f64, lo.y + (hi.y - lo.y) * (j as f64 + 0.5) / GRID as f64);
                if region.contains(p) {
                    look(p)?;
                }
            }
        }
    }
    if faces.is_empty() || !low.is_finite() {
        return Err(fail("the profile is not over the body"));
    }
    Ok((faces, low, high))
}

/// How far under the sketch's plane the body's side facing the sketch lies at its deepest under
/// the profiles (0 where it reaches the plane or passes it). `None` when no part of the
/// profiles is over the body.
pub fn depth_under(body: &Body, plane: &Plane, regions: &[Region2]) -> Result<Option<f64>> {
    if regions.is_empty() || body.is_mesh() {
        return Ok(None);
    }
    Ok(landing(body, plane, regions, false).ok().map(|(_, low, _)| (-low).max(0.0)))
}

/// `regions` of a sketch on `plane` projected along the plane's normal onto the side of `body`
/// facing it, and raised (`depth > 0`) or sunk (`depth < 0`) by `depth` along the surface's
/// normals. The faces under the profiles must meet smoothly where the profiles cross from one
/// to the next.
pub fn emboss_projected(body: &Body, plane: &Plane, regions: &[Region2], depth: f64) -> Result<Body> {
    body.require_brep("emboss")?;
    if !(depth.is_finite() && depth.abs() > 1e-6 && depth.abs() < 1e6) {
        return Err(fail("the depth must not be zero"));
    }
    if regions.is_empty() {
        return Err(fail("there is no profile"));
    }
    let (faces, low, high) = landing(body, plane, regions, true)?;
    // Flat, cylinder and ball faces take the exact layer; a ring's, a cone's or a free-form
    // face's layer closes on itself or cannot be cut reliably, so those go by the fitted
    // surface first. Either way the other is tried before giving up.
    let exact = faces.iter().all(|f| {
        matches!(
            crate::face_surface(body, *f),
            Some(crate::FaceSurface::Plane { .. } | crate::FaceSurface::Cylinder { .. } | crate::FaceSurface::Sphere { .. })
        )
    });
    let layered = || crate::guard("emboss", || emboss_layered(body, plane, regions, depth, &faces, low, high));
    let fitted = || crate::guard("emboss", || emboss_fitted(body, plane, regions, depth, low, high));
    if exact { layered().or_else(|e| fitted().map_err(|_| e)) } else { fitted().or_else(|e| layered().map_err(|_| e)) }
}

/// The part cut from a layer of the faces under the profiles (see the module's notes).
fn emboss_layered(body: &Body, plane: &Plane, regions: &[Region2], depth: f64, faces: &[usize], low: f64, high: f64) -> Result<Body> {
    let d = depth.abs();
    // The layer starts this far on the other side of the surface.
    let lap = (d * 0.1).clamp(0.02, 0.5);
    let start = if depth > 0.0 { -lap } else { lap };
    let sheet = crate::offset_surface(body, faces, start, FIT).map_err(|e| fail(&format!("the faces under the profile cannot be offset by this depth ({e})")))?;
    let layer = crate::thicken(&sheet, if depth > 0.0 { d + lap } else { -(d + lap) }, false)
        .map_err(|e| fail(&format!("the faces under the profile cannot be offset by this depth ({e})")))?;
    let margin = d + 2.0 * lap + body.size() * 0.01 + 0.1;
    let mut prisms = crate::extrude(plane, regions, low - margin, high + margin)?;
    // Profiles clear of each other (the letters of a word) go as one tool of many pieces: the
    // layer is trimmed, and the body changed, once instead of once a profile.
    if let Some(one) = crate::union_apart(&prisms)? {
        prisms = vec![one];
    }
    let mut result = body.clone();
    for prism in &prisms {
        let piece = boolean(&layer, prism, BoolOp::Intersect)?.ok_or_else(|| fail("the profile does not meet the body"))?;
        result = boolean(&result, &piece, if depth > 0.0 { BoolOp::Union } else { BoolOp::Cut })?
            .ok_or_else(|| fail("nothing of the body would be left"))?;
    }
    Ok(result)
}

/// The same part from one fitted surface instead of a layer of whole faces (a ring's or a
/// free-form face's layer closes on itself and cannot be cut reliably): the height of the
/// body's surface moved by the depth along its normals is sampled over the rectangle round the
/// profiles, as seen along the sketch normal, and one smooth surface is fitted through the
/// samples. A block from under the body's surface up to it (a raised part), or from it to over
/// the body's surface (a sunk one), is cut to the profiles by their prisms and joined to, or cut
/// from, the body.
fn emboss_fitted(body: &Body, plane: &Plane, regions: &[Region2], depth: f64, low: f64, high: f64) -> Result<Body> {
    use crate::body::{from_p3, p3, v3};
    use mt::{ParametricSurface3D, SearchNearestParameter};
    use solidcraft_geom::Vec3;
    use mt::ParametricSurface;
    use truck_modeling as mt;
    let d = depth.abs();
    let lap = (d * 0.1).clamp(0.02, 0.5);
    let n = plane.normal();
    let size = body.size();
    let facets = (size * 2e-4).clamp(1e-4, 0.05);
    let mesh = body.tessellate(facets)?;
    let index = solidcraft_geom::MeshIndex::new(&mesh);
    let top = mesh.positions.iter().map(|p| plane.height(*p)).fold(0.0_f64, f64::max) + size + 1.0;
    let faces: Vec<mt::Face> = body.solid.face_iter().cloned().collect();
    // Where each face's surface was last looked up: the next lookup starts from there.
    let last: std::cell::RefCell<std::collections::HashMap<usize, (f64, f64)>> = Default::default();
    // The body's surface under the sketch point `q`, and its outward normal there. Three rays a
    // hair apart: one cast exactly along a face's seam can slip between its facets.
    let hair = (size * 1e-7).max(1e-9);
    let under = |q: Vec2| -> Option<(Vec3, Vec3)> {
        let mut best: Option<(f64, usize, Vec3)> = None;
        for shift in [Vec2::new(0.0, 0.0), Vec2::new(hair, hair * 0.37), Vec2::new(hair * -0.53, -hair)] {
            let from = plane.to_world(q + shift) + n * top;
            if let Some((t, tri)) = index.raycast(&mesh, from, n * -1.0)
                && best.is_none_or(|(nearest, _, _)| t < nearest)
            {
                best = Some((t, tri, from - n * t));
            }
        }
        let (_, tri, hit) = best?;
        let corners = mesh.triangles.get(tri)?;
        let [a, b, c] = mesh.tri(corners)?;
        let flat = (b - a).cross(c - a).normalized()?;
        // The face's own surface there; its facets when the surface cannot be asked.
        let index = *mesh.tri_face.get(tri)? as usize;
        if let Some(face) = faces.get(index) {
            let surface = face.surface();
            let hint = last.borrow().get(&index).copied();
            let found = hint
                .and_then(|h| surface.search_nearest_parameter(p3(hit), Some(h), 100))
                .filter(|(u, v)| from_p3(surface.subs(*u, *v)).dist(hit) < size * 1e-3)
                .or_else(|| surface.search_nearest_parameter(p3(hit), None, 100));
            if let Some((u, v)) = found {
                let on = from_p3(surface.subs(u, v));
                let normal = from_p3(mt::Point3::new(0.0, 0.0, 0.0) + surface.normal(u, v)).normalized();
                if let Some(normal) = normal
                    && on.dist(hit) < size * 1e-3
                {
                    last.borrow_mut().insert(index, (u, v));
                    // Outward: the side the facet faces.
                    return Some((on, if normal.dot(flat) < 0.0 { normal * -1.0 } else { normal }));
                }
            }
        }
        let weights = [(b - hit).cross(c - hit).len(), (c - hit).cross(a - hit).len(), (a - hit).cross(b - hit).len()];
        let smooth = corners.iter().zip(weights).filter_map(|(i, w)| mesh.normals.get(*i as usize).map(|m| *m * w)).fold(Vec3::ZERO, |sum, m| sum + m);
        Some((hit, smooth.normalized().filter(|m| m.dot(flat) > 0.0).unwrap_or(flat)))
    };
    // The height over the sketch plane of the moved surface, over the sketch point `q`: the
    // point of the body whose moved copy lies over `q` is found by stepping back by the miss.
    let height = |q: Vec2| -> Option<f64> {
        let mut over = q;
        // The nearest try: stepping from facet to facet can circle a hair short of the point.
        let mut nearest: Option<(f64, f64)> = None;
        for _ in 0..16 {
            let (hit, normal) = under(over)?;
            let moved = hit + normal * depth;
            let miss = plane.to_local(moved) - q;
            if miss.len() < 1e-6 {
                return Some(plane.height(moved));
            }
            if nearest.is_none_or(|(least, _)| miss.len() < least) {
                nearest = Some((miss.len(), plane.height(moved)));
            }
            over -= miss;
        }
        nearest.filter(|(miss, _)| *miss < facets).map(|(_, h)| h)
    };
    let tol = (size * 1e-3).clamp(1e-3, 0.1);
    let (mut lo, mut hi) = (Vec2::new(f64::INFINITY, f64::INFINITY), Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY));
    for region in regions {
        for p in region.outer.polyline(tol).iter() {
            lo = Vec2::new(lo.x.min(p.x), lo.y.min(p.y));
            hi = Vec2::new(hi.x.max(p.x), hi.y.max(p.y));
        }
    }
    if !(lo.x.is_finite() && hi.x.is_finite()) {
        return Err(fail("there is no profile"));
    }
    // The block's own sides stay this clear of the profiles' walls.
    let clear = (size * 0.005).clamp(0.1, 0.5);
    let (lo, hi) = (Vec2::new(lo.x - clear, lo.y - clear), Vec2::new(hi.x + clear, hi.y + clear));
    let at = |a: f64, b: f64| Vec2::new(lo.x + (hi.x - lo.x) * a, lo.y + (hi.y - lo.y) * b);
    let (mut cells, mut fitted) = (8usize, None);
    while fitted.is_none() {
        // Sampled heights; where the rectangle hangs past the body there is none, and the
        // surface runs on from its neighbours (those parts are outside every profile).
        let mut h: Vec<Vec<Option<f64>>> =
            (0..=cells).map(|i| (0..=cells).map(|j| height(at(i as f64 / cells as f64, j as f64 / cells as f64))).collect()).collect();
        let known: Vec<f64> = h.iter().flatten().flatten().copied().collect();
        let (least, most) = (known.iter().copied().fold(f64::INFINITY, f64::min), known.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        if !least.is_finite() {
            return Err(fail("the profile is not over the body"));
        }
        let cell = |h: &Vec<Vec<Option<f64>>>, i: isize, j: isize| -> Option<f64> {
            if i < 0 || j < 0 { None } else { h.get(i as usize).and_then(|row| row.get(j as usize)).copied().flatten() }
        };
        while h.iter().flatten().any(Option::is_none) {
            let before = h.clone();
            for i in 0..=cells as isize {
                for j in 0..=cells as isize {
                    if cell(&before, i, j).is_some() {
                        continue;
                    }
                    let (mut sum, mut count) = (0.0, 0.0);
                    for (di, dj) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                        let Some(a) = cell(&before, i + di, j + dj) else { continue };
                        sum += cell(&before, i + 2 * di, j + 2 * dj).map_or(a, |b| 2.0 * a - b);
                        count += 1.0;
                    }
                    if count > 0.0
                        && let Some(slot) = h.get_mut(i as usize).and_then(|row| row.get_mut(j as usize))
                    {
                        *slot = Some((sum / count).clamp(least, most));
                    }
                }
            }
        }
        let grid = solidcraft_geom::Grid::from_fn([cells + 1, cells + 1], |i, j| {
            let q = at(i as f64 / cells as f64, j as f64 / cells as f64);
            plane.to_world(q) + n * h.get(i).and_then(|row| row.get(j)).copied().flatten().unwrap_or(least)
        })
        .ok_or_else(|| fail("the profiles are too large"))?;
        let fit = crate::build::interpolate_net(&grid).ok_or_else(|| fail("the surface under the profile cannot be fitted"))?;
        // Checked between the samples, where a fit strays most, and along the outlines: only
        // inside the profiles, which is all of the surface that is kept (round them it may
        // run past the body's outline, where no surface can follow).
        let mut worst = 0.0_f64;
        let mut check = |q: Vec2| {
            let (a, b) = ((q.x - lo.x) / (hi.x - lo.x), (q.y - lo.y) / (hi.y - lo.y));
            if let Some(true_height) = height(q) {
                worst = worst.max((plane.height(from_p3(fit.surface.subs(a, b))) - true_height).abs());
            }
        };
        for i in 0..cells {
            for j in 0..cells {
                let q = at((i as f64 + 0.5) / cells as f64, (j as f64 + 0.5) / cells as f64);
                if regions.iter().any(|r| r.contains(q)) {
                    check(q);
                }
            }
        }
        for region in regions {
            let outline = region.outer.polyline(tol);
            let step = (outline.len() / 200).max(1);
            outline.iter().step_by(step).for_each(|q| check(*q));
        }
        if worst <= FIT {
            fitted = Some((fit, least, most));
        } else if cells >= 64 {
            return Err(fail("the faces under the profile are too sharp to follow (they must meet smoothly)"));
        } else {
            cells *= 2;
        }
    }
    let Some((fit, least, most)) = fitted else { return Err(fail("the surface under the profile cannot be fitted")) };
    // Raised: the block runs from a little under the body's lowest point there up to the
    // surface. Sunk: from the surface up to a little over the body's highest point there.
    let length = if depth > 0.0 { most - (low - lap) } else { high + lap - least };
    if !(length.is_finite() && length > 1e-6) {
        return Err(fail("the profile does not meet the body"));
    }
    let block = crate::guard("emboss", || {
        let crate::build::NetFit { surface, u_ends: [u0, u1], v_ends: [v0, v1] } = fit;
        let corner = |a: f64, b: f64| mt::builder::vertex(surface.subs(a, b));
        let (c00, c10, c11, c01) = (corner(0.0, 0.0), corner(1.0, 0.0), corner(1.0, 1.0), corner(0.0, 1.0));
        let edge = |a: &mt::Vertex, b: &mt::Vertex, c: mt::BSplineCurve<mt::Point3>| {
            mt::Edge::try_new(a, b, mt::Curve::BSplineCurve(c)).map_err(|e| fail(&format!("the surface under the profile cannot be built ({e})")))
        };
        // Counter-clockwise in the surface's own (sketch x, sketch y) space.
        let wire: mt::Wire = vec![edge(&c00, &c10, v0)?, edge(&c10, &c11, u1)?, edge(&c01, &c11, v1)?.inverse(), edge(&c00, &c01, u0)?.inverse()].into();
        let face = mt::Face::try_new(vec![wire], mt::Surface::BSplineSurface(surface))
            .map_err(|e| fail(&format!("the surface under the profile cannot be built ({e})")))?;
        let from = if depth > 0.0 { mt::builder::translated(&face, v3(n * -length)) } else { face };
        Body::new(mt::builder::tsweep(&from, v3(n * length)))
    })?;
    let (from, to) = if depth > 0.0 { (least - length - 1.0, most + 1.0) } else { (least - 1.0, most + length + 1.0) };
    let mut prisms = crate::extrude(plane, regions, from, to)?;
    if let Some(one) = crate::union_apart(&prisms)? {
        prisms = vec![one];
    }
    let mut result = body.clone();
    for prism in &prisms {
        let piece = boolean(&block, prism, BoolOp::Intersect)?.ok_or_else(|| fail("the profile does not meet the body"))?;
        result = boolean(&result, &piece, if depth > 0.0 { BoolOp::Union } else { BoolOp::Cut })?.ok_or_else(|| fail("nothing of the body would be left"))?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use solidcraft_geom::{Loop2, Vec3};

    fn rect(x: f64, y: f64, w: f64, h: f64) -> Region2 {
        Region2 { outer: Loop2::polygon(&[Vec2::new(x, y), Vec2::new(x + w, y), Vec2::new(x + w, y + h), Vec2::new(x, y + h)]), holes: vec![] }
    }

    /// A rectangle drawn on the plane touching a ball's top lands on the ball and rises, or
    /// sinks, by the depth all over: the part follows the ball instead of ending flat.
    #[test]
    fn a_profile_over_a_ball_rises_and_sinks_following_it() {
        let ball = crate::sphere(Vec3::ZERO, 20.).unwrap();
        let plane = Plane { origin: Vec3::Z * 20., ..Plane::XY };
        let before = ball.tessellate_with(1e-3, true).unwrap().measure().volume;
        for (x, y) in [(-4., -3.), (3., 2.), (-12., 1.)] {
            let r = rect(x, y, 8., 6.);
            for depth in [1.5, -1.5] {
                let out = emboss_projected(&ball, &plane, std::slice::from_ref(&r), depth).unwrap_or_else(|e| panic!("at {x},{y} {depth}: {e}"));
                assert_eq!(out.shell_count(), 1, "at {x},{y} {depth}");
                assert!(out.validity().is_empty(), "at {x},{y} {depth}: {:?}", out.validity());
                let mesh = out.tessellate_with(1e-3, true).unwrap();
                let change = mesh.measure().volume - before;
                assert!(change * depth > 0.0 && (change.abs() - 48. * 1.5).abs() < 48. * 1.5 * 0.25, "at {x},{y} {depth}: {change}");
                // Under the profile's middle and near a corner: the surface is at radius 20 ± depth.
                for (px, py) in [(x + 4., y + 3.), (x + 2., y + 1.5), (x + 6., y + 4.5)] {
                    let on = Vec3::new(px, py, (400.0_f64 - px * px - py * py).sqrt());
                    let out_dir = on * (1.0 / 20.0);
                    assert!(mesh.contains(on + out_dir * (depth - 0.2)), "under the new surface at {px},{py} {depth}");
                    assert!(!mesh.contains(on + out_dir * (depth + 0.2)), "over the new surface at {px},{py} {depth}");
                    assert_eq!(mesh.contains(on + out_dir * (depth / 2.)), depth > 0., "between the old and new surface at {px},{py} {depth}");
                }
            }
        }
        // Past the ball's outline: refused.
        assert!(emboss_projected(&ball, &plane, &[rect(17., 0., 8., 6.)], 1.).is_err());
    }

    /// Faces whose layer cannot be cut (a ring's, a cone's, a free-form revolved face's) take
    /// a profile by the fitted surface: raised or sunk by the depth all over, also where the
    /// sketch sits on the seam the face closes along.
    #[test]
    fn a_profile_over_a_ring_a_cone_and_a_free_form_face_follows_them() {
        use solidcraft_geom::Seg2;
        let turned = |outer: Loop2| crate::revolve(&Plane::XZ, &[Region2 { outer, holes: vec![] }], Vec2::ZERO, Vec2::Y, std::f64::consts::TAU).unwrap().pop().unwrap();
        let vase = turned(Loop2 {
            segs: vec![
                Seg2::Line { a: Vec2::new(0., 0.), b: Vec2::new(15., 0.) },
                Seg2::Cubic { p0: Vec2::new(15., 0.), p1: Vec2::new(26., 8.), p2: Vec2::new(6., 20.), p3: Vec2::new(16., 30.) },
                Seg2::Line { a: Vec2::new(16., 30.), b: Vec2::new(0., 30.) },
                Seg2::Line { a: Vec2::new(0., 30.), b: Vec2::new(0., 0.) },
            ],
        });
        let cone = turned(Loop2::polygon(&[Vec2::new(0., 0.), Vec2::new(15., 0.), Vec2::new(0., -20.)]));
        let side = |x: f64, z: f64| Plane::from_normal(Vec3::new(x, 0., z), Vec3::X).unwrap();
        let shapes: Vec<(&str, Body, Plane)> = vec![
            ("ring side", crate::torus(Vec3::ZERO, 20., 6.).unwrap(), side(26., 0.)),
            ("ring top", crate::torus(Vec3::ZERO, 20., 6.).unwrap(), Plane { origin: Vec3::new(20., 0., 6.), ..Plane::XY }),
            ("cone", cone, Plane::from_normal(Vec3::new(7.5, 0., 10.), Vec3::new(0.8, 0., 0.6)).unwrap()),
            ("vase", vase, side(19., -8.)),
        ];
        for (name, body, plane) in &shapes {
            let before = body.tessellate_with(1e-3, true).unwrap().measure().volume;
            let r = rect(-3., -2., 6., 4.);
            for depth in [1.0, -1.0] {
                let out = emboss_projected(body, plane, std::slice::from_ref(&r), depth).unwrap_or_else(|e| panic!("{name} {depth}: {e}"));
                assert_eq!(out.shell_count(), 1, "{name} {depth}");
                assert!(out.validity().is_empty(), "{name} {depth}: {:?}", out.validity());
                let change = out.tessellate_with(1e-3, true).unwrap().measure().volume - before;
                assert!(change * depth > 0.0 && (change.abs() - 24.).abs() < 24. * 0.1, "{name} {depth}: {change}");
            }
        }
    }

    /// A long profile sunk into a ring's top: round the profile the sunk surface runs past
    /// the edge of the ring's tube, which must not stop the part under the profile itself.
    #[test]
    fn a_long_profile_sinks_into_a_ring_s_top() {
        let ring = crate::torus(Vec3::ZERO, 20., 6.).unwrap();
        let plane = Plane { origin: Vec3::new(20., 0., 6.), ..Plane::XY };
        let before = ring.tessellate_with(1e-3, true).unwrap().measure().volume;
        let out = emboss_projected(&ring, &plane, &[rect(-3., -7., 6., 14.)], -1.0).unwrap();
        assert_eq!(out.shell_count(), 1);
        assert!(out.validity().is_empty(), "{:?}", out.validity());
        let change = out.tessellate_with(1e-3, true).unwrap().measure().volume - before;
        assert!((-100.0..-70.0).contains(&change), "{change}");
    }
}
