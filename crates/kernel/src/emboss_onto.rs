//! Emboss on any face: profiles are projected straight along the sketch normal onto the side of
//! the body that faces the sketch, then raised or sunk by an even depth along that surface's
//! normals. The walls of the raised or sunk part run along the sketch normal.
//!
//! The part is cut from a layer of the faces under the profiles: the faces offset a little the
//! other way (so the layer overlaps the body's surface instead of lying on it) and thickened
//! past the depth, then trimmed to each profile's prism and joined to, or cut from, the body.
//! Where such a layer cannot be cut (a cone, a free-form face), the part comes from one
//! surface fitted over the profiles instead ([`emboss_fitted`]); across a sharp edge, from one
//! such surface for each side of it. A smooth closed body (a ball, a ring) is grown or shrunk
//! whole instead ([`whole_moved`]).
use crate::body::Body;
use crate::ops::{BoolOp, boolean};
use crate::{KernelError, Result};
use solidcraft_geom::{Plane, Region2, Vec2, Vec3};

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
    // Thousands of rays (a word's letters have hundreds of points each): through an index of
    // the facets, not past every one of them.
    let index = solidcraft_geom::MeshIndex::new(&mesh);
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
        // Three rays a hair apart, the nearest hit taken: one cast exactly along an edge
        // between two faces' facets can slip between them.
        let hair = (size * 1e-7).max(1e-9);
        let hit = [Vec2::new(0.0, 0.0), Vec2::new(hair, hair * 0.37), Vec2::new(hair * -0.53, -hair)]
            .iter()
            .filter_map(|d| index.raycast(&mesh, plane.to_world(p + *d) + n * top, n * -1.0))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let Some((t, tri)) = hit else {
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
/// normals. Where the profiles cross a sharp edge, the raised or sunk part follows the faces on
/// both sides and they meet in a sharp edge of its own; the edges crossed must all fold the
/// same way (all outside corners, or all inside ones).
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
    let groups = smooth_groups(body, &faces);
    // Over faces that meet smoothly the part is built in place, with no boolean: much the
    // quickest. Where it cannot be (an outline off them, a sunk part running into the rest of
    // the body), it goes the ways below.
    if groups.len() == 1
        && let Ok(done) = crate::guard("emboss", || emboss_fitted(body, plane, regions, depth, low, high, &groups, true))
    {
        return Ok(done);
    }
    // Profiles over different faces, each over one of them (the letters of a word on a ball's
    // patches): built in place a face at a time.
    if regions.len() > 1
        && let Some(done) = in_place_by_face(body, plane, regions, depth)
    {
        return Ok(done);
    }
    let whole = whole_moved(body, depth);
    let exact = exact || whole.is_some();
    let layered = || crate::guard("emboss", || emboss_layered(body, plane, regions, depth, &faces, low, high, whole.as_ref()));
    let fitted = || crate::guard("emboss", || emboss_fitted(body, plane, regions, depth, low, high, &groups, false));
    // Across a sharp edge only the fitted surfaces can follow: one for each side of it.
    if groups.len() > 1 {
        // The layer of faces that do not meet smoothly comes apart at their edges: only flat
        // faces' layers (two levels of a step) are worth the try.
        let flat = faces.iter().all(|f| matches!(crate::face_surface(body, *f), Some(crate::FaceSurface::Plane { .. })));
        fitted().or_else(|e| if flat { layered().map_err(|_| e) } else { Err(e) })
    } else if exact {
        layered().or_else(|e| fitted().map_err(|_| e))
    } else {
        fitted().or_else(|e| layered().map_err(|_| e))
    }
}

/// `regions` built in place ([`crate::emboss_in_place`]) the profiles over each face of `body`
/// at a time, when every profile lies over one face; `None` where any cannot be.
fn in_place_by_face(body: &Body, plane: &Plane, regions: &[Region2], depth: f64) -> Option<Body> {
    let mut by_face: Vec<(usize, Vec<Region2>)> = Vec::new();
    for region in regions {
        let (faces, _, _) = landing(body, plane, std::slice::from_ref(region), true).ok()?;
        let [face] = faces.as_slice() else { return None };
        match by_face.iter_mut().find(|(f, _)| f == face) {
            Some((_, group)) => group.push(region.clone()),
            None => by_face.push((*face, vec![region.clone()])),
        }
    }
    let mut current = body.clone();
    for (_, group) in &by_face {
        // Faces are numbered afresh in each result: the group's face is found again.
        let (faces, low, high) = landing(&current, plane, group, true).ok()?;
        if faces.len() != 1 {
            return None;
        }
        let groups = smooth_groups(&current, &faces);
        current = crate::guard("emboss", || emboss_fitted(&current, plane, group, depth, low, high, &groups, true)).ok()?;
    }
    Some(current)
}

/// `body` grown (`depth > 0`) or shrunk by `depth` all round, when it is one smooth closed
/// surface with no flat face: its faces' offsets still close up.
fn whole_moved(body: &Body, depth: f64) -> Option<Body> {
    use truck_modeling as mt;
    let count = body.solid.face_iter().count();
    if count == 0 || count > 16 || (0..count).any(|f| matches!(crate::face_surface(body, f), Some(crate::FaceSurface::Plane { .. }))) {
        return None;
    }
    // A ring's is a ring with a thicker or thinner tube, made as the ring itself is.
    let rings: Vec<(Vec3, Vec3, f64, f64)> = (0..count)
        .filter_map(|f| match crate::face_surface(body, f) {
            Some(crate::FaceSurface::Torus { center, axis, major, minor }) => Some((center, Vec3::from(axis), major, minor)),
            _ => None,
        })
        .collect();
    if let Some(&(center, axis, major, minor)) = rings.first()
        && rings.len() == count
    {
        let same = rings
            .iter()
            .all(|(c, a, ma, mi)| c.dist(center) < 1e-6 && a.dot(axis) > 1.0 - 1e-9 && (ma - major).abs() < 1e-6 && (mi - minor).abs() < 1e-6);
        let tube = minor + depth;
        if !(same && major > 0.0 && tube > 1e-3 && major - tube > 1e-3) {
            return None;
        }
        let across = [Vec3::X, Vec3::Y].into_iter().filter_map(|side| axis.cross(side).normalized()).find(|v| v.len() > 0.5)?;
        let plane = Plane { origin: center, x: across, y: axis };
        let section = Region2 { outer: solidcraft_geom::Loop2::circle(Vec2::new(major, 0.0), tube), holes: vec![] };
        return crate::revolve(&plane, &[section], Vec2::ZERO, Vec2::Y, std::f64::consts::TAU).ok()?.pop();
    }
    let all: Vec<usize> = (0..count).collect();
    let moved = crate::offset_surface(body, &all, depth, FIT).ok()?;
    let closed = moved.solid.boundaries().iter().all(|s| s.shell_condition() == mt::ShellCondition::Closed);
    (closed && moved.size() > 0.0).then_some(moved)
}

/// The part cut from a layer of the faces under the profiles (see the module's notes).
#[allow(clippy::too_many_arguments)]
fn emboss_layered(
    body: &Body,
    plane: &Plane,
    regions: &[Region2],
    depth: f64,
    faces: &[usize],
    low: f64,
    high: f64,
    whole: Option<&Body>,
) -> Result<Body> {
    let d = depth.abs();
    // The layer starts this far on the other side of the surface.
    let lap = (d * 0.1).clamp(0.02, 0.5);
    if let Some(moved) = whole {
        // A smooth closed body (a ball, a ring, an egg) moved by the depth is that body grown
        // or shrunk: the raised part is the profiles' prism inside the grown one, the sunk
        // part the prism outside the shrunk one. The prism stops short of the far side.
        let direct = || -> Result<Body> {
            let margin = d + 2.0 * lap + body.size() * 0.01 + 0.1;
            // Each profile's piece on its own (the letters of a word: one tool of them all is
            // slower to trim and can fail), then all of them joined to the body at once.
            let pieces: Vec<Body> = crate::extrude(plane, regions, low - margin, high + margin)?
                .iter()
                .map(|prism| {
                    boolean(prism, moved, if depth > 0.0 { BoolOp::Intersect } else { BoolOp::Cut })?
                        .ok_or_else(|| fail("the profile does not meet the body"))
                })
                .collect::<Result<_>>()?;
            let join = |to: &Body, piece: &Body| {
                boolean(to, piece, if depth > 0.0 { BoolOp::Union } else { BoolOp::Cut })?.ok_or_else(|| fail("nothing of the body would be left"))
            };
            if let Some(all) = crate::union_apart(&pieces)?
                && let Ok(result) = join(body, &all)
            {
                return Ok(result);
            }
            pieces.iter().try_fold(body.clone(), |so_far, piece| join(&so_far, piece))
        };
        // The layer of the faces under the profiles when that cannot be cut.
        if let Ok(result) = direct() {
            return Ok(result);
        }
    }
    let start = if depth > 0.0 { -lap } else { lap };
    let sheet = crate::offset_surface(body, faces, start, FIT)
        .map_err(|e| fail(&format!("the faces under the profile cannot be offset by this depth ({e})")))?;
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

/// The faces in `faces` gathered into sets that meet smoothly: two faces sharing an edge along
/// which their normals agree are in one set. Across a sharp edge the sets differ.
fn smooth_groups(body: &Body, faces: &[usize]) -> Vec<Vec<usize>> {
    use crate::body::from_p3;
    use mt::{BoundedCurve, ParametricCurve, ParametricSurface3D, SearchNearestParameter};
    use truck_modeling as mt;
    let all: Vec<mt::Face> = body.solid.face_iter().cloned().collect();
    let normal_at = |f: &mt::Face, p: mt::Point3| -> Option<Vec3> {
        let surface = f.oriented_surface();
        let (u, v) = surface.search_nearest_parameter(p, None, 100)?;
        from_p3(mt::Point3::new(0.0, 0.0, 0.0) + surface.normal(u, v)).normalized()
    };
    let edges = |f: &mt::Face| -> Vec<mt::Edge> { f.boundaries().iter().flat_map(|w| w.edge_iter().cloned().collect::<Vec<_>>()).collect() };
    // Each face's set: the least index of the faces joined to it so far.
    let mut set: Vec<usize> = (0..faces.len()).collect();
    for i in 0..faces.len() {
        for j in i + 1..faces.len() {
            let (Some(fa), Some(fb)) = (faces.get(i).and_then(|f| all.get(*f)), faces.get(j).and_then(|f| all.get(*f))) else { continue };
            let theirs = edges(fb);
            let smooth = edges(fa).iter().filter(|e| theirs.iter().any(|o| o.id() == e.id())).any(|e| {
                let c = e.curve();
                let (t0, t1) = c.range_tuple();
                let mid = c.subs(0.5 * (t0 + t1));
                // Within about a degree.
                matches!((normal_at(fa, mid), normal_at(fb, mid)), (Some(a), Some(b)) if a.dot(b) > 0.9998)
            });
            if smooth {
                let (Some(&a), Some(&b)) = (set.get(i), set.get(j)) else { continue };
                let (keep, drop) = (a.min(b), a.max(b));
                set.iter_mut().filter(|s| **s == drop).for_each(|s| *s = keep);
            }
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for root in 0..faces.len() {
        let members: Vec<usize> = faces.iter().zip(&set).filter(|(_, s)| **s == root).map(|(f, _)| *f).collect();
        if !members.is_empty() {
            groups.push(members);
        }
    }
    groups
}

/// The same part from fitted surfaces instead of a layer of whole faces (a ring's or a
/// free-form face's layer closes on itself and cannot be cut reliably): the height of the
/// body's surface moved by the depth along its normals is sampled over the rectangle round the
/// profiles, as seen along the sketch normal, and one smooth surface is fitted through the
/// samples. A block from under the body's surface up to it (a raised part), or from it to over
/// the body's surface (a sunk one), is cut to the profiles by their prisms and joined to, or cut
/// from, the body.
///
/// `groups`: the faces under the profiles in sets that meet smoothly. With more than one (the
/// profiles cross a sharp edge) each set gets its own surface, run on past the edge, and its
/// own block; the blocks are joined or intersected as the edge folds, so the moved faces meet
/// in a sharp edge of their own, as the body's faces do.
///
/// `in_place`: only the part built in place on the one face under the profiles
/// ([`crate::emboss_in_place`]), with no boolean; an error where it cannot be built so.
#[allow(clippy::too_many_arguments)]
fn emboss_fitted(
    body: &Body,
    plane: &Plane,
    regions: &[Region2],
    depth: f64,
    low: f64,
    high: f64,
    groups: &[Vec<usize>],
    in_place: bool,
) -> Result<Body> {
    use crate::body::{from_p3, p3, v3};
    use crate::build::NetFit;
    use mt::ParametricSurface;
    use mt::{ParametricSurface3D, SearchNearestParameter};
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
    let group_of: std::collections::HashMap<usize, usize> = groups.iter().enumerate().flat_map(|(k, g)| g.iter().map(move |f| (*f, k))).collect();
    // Where each face's surface was last looked up: the next lookup starts from there.
    let last: std::cell::RefCell<std::collections::HashMap<usize, (f64, f64)>> = Default::default();
    // The body's surface under the sketch point `q`, its outward normal there and its face.
    // Three rays a hair apart: one cast exactly along a face's seam can slip between its facets.
    let hair = (size * 1e-7).max(1e-9);
    let under = |q: Vec2| -> Option<(Vec3, Vec3, usize)> {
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
                    return Some((on, if normal.dot(flat) < 0.0 { normal * -1.0 } else { normal }, index));
                }
            }
        }
        let weights = [(b - hit).cross(c - hit).len(), (c - hit).cross(a - hit).len(), (a - hit).cross(b - hit).len()];
        let smooth =
            corners.iter().zip(weights).filter_map(|(i, w)| mesh.normals.get(*i as usize).map(|m| *m * w)).fold(Vec3::ZERO, |sum, m| sum + m);
        Some((hit, smooth.normalized().filter(|m| m.dot(flat) > 0.0).unwrap_or(flat), index))
    };
    // The height over the sketch plane of the moved surface, over the sketch point `q`: the
    // point of the body whose moved copy lies over `q` is found by stepping back by the miss.
    // With `only`, of that set of faces alone: nothing where the point is on another face.
    let height = |q: Vec2, only: Option<usize>| -> Option<f64> {
        let mut over = q;
        // The nearest try: stepping from facet to facet can circle a hair short of the point.
        let mut nearest: Option<(f64, f64)> = None;
        for _ in 0..16 {
            let (hit, normal, face) = under(over)?;
            if only.is_some_and(|k| group_of.get(&face) != Some(&k)) {
                return None;
            }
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
    // One surface through the moved heights of the set `only` (of every face without one) over
    // the rectangle `lo`…`hi`, with the least and greatest heights it was fitted through. Past
    // the faces the heights run on straight, kept within `bounds` (within the sampled heights
    // without one). `None`: the set has no moved surface over the rectangle.
    let fit_one = |only: Option<usize>, lo: Vec2, hi: Vec2, bounds: Option<(f64, f64)>| -> Result<Option<(NetFit, f64, f64)>> {
        let at = |a: f64, b: f64| Vec2::new(lo.x + (hi.x - lo.x) * a, lo.y + (hi.y - lo.y) * b);
        // A set of flat faces is one plane, and so is its moved surface, however far it runs.
        let flat = only.and_then(|k| groups.get(k)).and_then(|g| {
            let planes: Vec<(Vec3, Vec3)> = g
                .iter()
                .filter_map(|f| match crate::face_surface(body, *f) {
                    Some(crate::FaceSurface::Plane { normal, point }) => Some((point, Vec3::from(normal))),
                    _ => None,
                })
                .collect();
            planes.first().copied().filter(|(_, normal)| planes.len() == g.len() && normal.dot(n) > 1e-3)
        });
        if let Some((point, normal)) = flat {
            const CELLS: usize = 3;
            let h = |i: usize, j: usize| {
                let q = plane.to_world(at(i as f64 / CELLS as f64, j as f64 / CELLS as f64));
                (point + normal * depth - q).dot(normal) / normal.dot(n)
            };
            let grid = solidcraft_geom::Grid::from_fn([CELLS + 1, CELLS + 1], |i, j| {
                plane.to_world(at(i as f64 / CELLS as f64, j as f64 / CELLS as f64)) + n * h(i, j)
            })
            .ok_or_else(|| fail("the profiles are too large"))?;
            let fit = crate::build::interpolate_net(&grid).ok_or_else(|| fail("the surface under the profile cannot be fitted"))?;
            let ends = [h(0, 0), h(CELLS, 0), h(0, CELLS), h(CELLS, CELLS)];
            return Ok(Some((fit, ends.iter().copied().fold(f64::INFINITY, f64::min), ends.iter().copied().fold(f64::NEG_INFINITY, f64::max))));
        }
        // A set of faces of one ball: its moved surface is a ball too, and runs on past the
        // faces' own edges as that. Its centre, its axis (none for a ball) and its moved radius.
        let round = only.and_then(|k| groups.get(k)).and_then(|g| {
            let rounds: Vec<(Vec3, Option<Vec3>, f64)> = g
                .iter()
                .filter_map(|f| match crate::face_surface(body, *f) {
                    Some(crate::FaceSurface::Sphere { center, radius }) => Some((center, None, radius)),
                    _ => None,
                })
                .collect();
            let (centre, axis, radius) = rounds.first().copied().filter(|_| rounds.len() == g.len())?;
            // From a point of the axis to the surface, across the axis.
            let across = |p: Vec3| axis.map_or(p - centre, |a| (p - centre) - a * (p - centre).dot(a));
            let same = rounds.iter().all(|(c, a, r)| {
                (r - radius).abs() < 1e-6 && across(*c).len() < 1e-6 && a.zip(axis).is_none_or(|(a, b)| a.dot(b).abs() > 1.0 - 1e-9)
            });
            // Bulging towards the sketch (a ball, a shaft) or hollow (a bowl, a bore): by a
            // point of the set and its outward normal.
            let (hit, normal) = (0..=8)
                .flat_map(|i| (0..=8).map(move |j| (i, j)))
                .filter_map(|(i, j)| under(at(i as f64 / 8.0, j as f64 / 8.0)))
                .find(|(_, _, f)| group_of.get(f).copied() == only)
                .map(|(p, m, _)| (p, m))?;
            let bulging = across(hit).dot(normal) > 0.0;
            let moved = if bulging { radius + depth } else { radius - depth };
            (same && moved > 1e-6).then_some((centre, axis, moved, bulging))
        });
        // The height of that ball or wall over the sketch point `q`: the nearer crossing of a
        // bulging one, the further of a hollow one.
        let round_height = |q: Vec2| -> Option<f64> {
            let (centre, axis, radius, bulging) = round?;
            let (from, along) = (plane.to_world(q) - centre, n);
            let (from, along) = axis.map_or((from, along), |a| (from - a * from.dot(a), along - a * along.dot(a)));
            let (a, b, c) = (along.dot(along), from.dot(along), from.dot(from) - radius * radius);
            let inside = b * b - a * c;
            // Not where it turns away from the sketch: there it runs on straight instead.
            (a > 1e-9 && inside > 0.0 && (inside / a).sqrt() > 0.3 * radius).then(|| (-b + if bulging { inside.sqrt() } else { -inside.sqrt() }) / a)
        };
        let sampled = |q: Vec2| if round.is_some() { round_height(q) } else { height(q, only) };
        let mut cells = 8usize;
        loop {
            // Sampled heights; where the rectangle hangs past the faces there is none, and the
            // surface runs on from its neighbours.
            let mut h: Vec<Vec<Option<f64>>> =
                (0..=cells).map(|i| (0..=cells).map(|j| sampled(at(i as f64 / cells as f64, j as f64 / cells as f64))).collect()).collect();
            let known: Vec<f64> = h.iter().flatten().flatten().copied().collect();
            let (least, most) = (known.iter().copied().fold(f64::INFINITY, f64::min), known.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            if !least.is_finite() {
                if only.is_none() {
                    return Err(fail("the profile is not over the body"));
                }
                if cells >= 64 {
                    return Ok(None);
                }
                cells *= 2;
                continue;
            }
            let (floor, ceiling) = bounds.map_or((least, most), |(a, b)| (a.min(least), b.max(most)));
            let cell = |h: &Vec<Vec<Option<f64>>>, i: isize, j: isize| -> Option<f64> {
                if i < 0 || j < 0 { None } else { h.get(i as usize).and_then(|row| row.get(j as usize)).copied().flatten() }
            };
            while h.iter().flatten().any(Option::is_none) {
                let before = h.clone();
                // Straight on from two samples in a row where any cell can; level with one
                // neighbour only when none can.
                for order in [2, 1] {
                    for i in 0..=cells as isize {
                        for j in 0..=cells as isize {
                            if cell(&before, i, j).is_some() {
                                continue;
                            }
                            let (mut sum, mut count) = (0.0, 0.0);
                            for (di, dj) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                                let Some(a) = cell(&before, i + di, j + dj) else { continue };
                                let value = match (order, cell(&before, i + 2 * di, j + 2 * dj)) {
                                    (2, Some(b)) => Some(2.0 * a - b),
                                    (1, _) => Some(a),
                                    _ => None,
                                };
                                if let Some(value) = value {
                                    sum += value;
                                    count += 1.0;
                                }
                            }
                            if count > 0.0
                                && let Some(slot) = h.get_mut(i as usize).and_then(|row| row.get_mut(j as usize))
                            {
                                *slot = Some((sum / count).clamp(floor, ceiling));
                            }
                        }
                    }
                    if h != before {
                        break;
                    }
                }
            }
            let all: Vec<f64> = h.iter().flatten().flatten().copied().collect();
            let (least, most) = (all.iter().copied().fold(f64::INFINITY, f64::min), all.iter().copied().fold(f64::NEG_INFINITY, f64::max));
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
                // Of a ball or a wall, only where its own faces are.
                if let Some(true_height) = height(q, only).and_then(|own| if round.is_some() { round_height(q) } else { Some(own) }) {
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
                return Ok(Some((fit, least, most)));
            } else if cells >= 64 {
                return Err(fail("the face under the profile turns too sharply to follow at this depth"));
            }
            cells *= 2;
        }
    };
    // The block under a fitted surface, or `over` it, `length` tall.
    let block_of = |fit: NetFit, length: f64, over: bool| -> Result<Body> {
        crate::guard("emboss", || {
            let NetFit { surface, u_ends: [u0, u1], v_ends: [v0, v1] } = fit;
            let corner = |a: f64, b: f64| mt::builder::vertex(surface.subs(a, b));
            let (c00, c10, c11, c01) = (corner(0.0, 0.0), corner(1.0, 0.0), corner(1.0, 1.0), corner(0.0, 1.0));
            let edge = |a: &mt::Vertex, b: &mt::Vertex, c: mt::BSplineCurve<mt::Point3>| {
                mt::Edge::try_new(a, b, mt::Curve::BSplineCurve(c)).map_err(|e| fail(&format!("the surface under the profile cannot be built ({e})")))
            };
            // Counter-clockwise in the surface's own (sketch x, sketch y) space.
            let wire: mt::Wire =
                vec![edge(&c00, &c10, v0)?, edge(&c10, &c11, u1)?, edge(&c01, &c11, v1)?.inverse(), edge(&c00, &c01, u0)?.inverse()].into();
            let face = mt::Face::try_new(vec![wire], mt::Surface::BSplineSurface(surface))
                .map_err(|e| fail(&format!("the surface under the profile cannot be built ({e})")))?;
            let from = if over { face } else { mt::builder::translated(&face, v3(n * -length)) };
            Body::new(mt::builder::tsweep(&from, v3(n * length)))
        })
    };
    // The profiles' prisms between two heights, as one tool where they stand clear of each other.
    let prisms_of = |from: f64, to: f64| -> Result<Vec<Body>> {
        let prisms = crate::extrude(plane, regions, from, to)?;
        Ok(match crate::union_apart(&prisms)? {
            Some(one) => vec![one],
            None => prisms,
        })
    };
    // The body with the part joined to it or cut from it: the part is the prisms inside the
    // block (`within`), or outside it.
    let part = |block: &Body, prisms: &[Body], within: bool| -> Result<Body> {
        let mut result = body.clone();
        for prism in prisms {
            let piece = if within { boolean(block, prism, BoolOp::Intersect)? } else { boolean(prism, block, BoolOp::Cut)? }
                .ok_or_else(|| fail("the profile does not meet the body"))?;
            result = boolean(&result, &piece, if depth > 0.0 { BoolOp::Union } else { BoolOp::Cut })?
                .ok_or_else(|| fail("nothing of the body would be left"))?;
        }
        Ok(result)
    };
    if in_place {
        // The face's own surface moved, run on past the face where the rectangle hangs over
        // it (exactly for a flat face or a ball), and the part made on the face itself.
        let [only] = groups else { return Err(fail("the profiles are not over faces that meet smoothly")) };
        let (lo, hi) = (Vec2::new(lo.x - clear, lo.y - clear), Vec2::new(hi.x + clear, hi.y + clear));
        let reach = 3.0 * d + 1.0 + size * 0.1;
        let (fit, _, _) = fit_one(Some(0), lo, hi, Some((low - reach, high + reach)))?.ok_or_else(|| fail("the profile is not over the body"))?;
        let ray = |from: Vec3, along: Vec3| index.raycast(&mesh, from, along).and_then(|(t, tri)| mesh.tri_face.get(tri).map(|f| (t, *f as usize)));
        let ground = crate::emboss_in_place::Ground { under: &under, ray: &ray, near: facets * 20.0 + 1e-6 };
        return crate::emboss_in_place::emboss_in_place(body, plane, regions, depth, only, &fit.surface, lo, hi, &ground);
    }
    let (block, prisms, within) = if groups.len() < 2 {
        let (lo, hi) = (Vec2::new(lo.x - clear, lo.y - clear), Vec2::new(hi.x + clear, hi.y + clear));
        let (fit, least, most) = fit_one(None, lo, hi, None)?.ok_or_else(|| fail("the profile is not over the body"))?;
        // Raised: the block runs from a little under the body's lowest point there up to the
        // surface. Sunk: from the surface up to a little over the body's highest point there.
        let length = if depth > 0.0 { most - (low - lap) } else { high + lap - least };
        if !(length.is_finite() && length > 1e-6) {
            return Err(fail("the profile does not meet the body"));
        }
        let (from, to) = if depth > 0.0 { (least - length - 1.0, most + 1.0) } else { (least - 1.0, most + length + 1.0) };
        (block_of(fit, length, depth < 0.0)?, prisms_of(from, to)?, true)
    } else {
        // Which way the sharp edges under the profiles fold: over an outside corner the normals
        // of two points on its two sides lean apart, in an inside corner they lean together.
        const LOOK: usize = 32;
        let spot = |i: usize, j: usize| {
            let q = Vec2::new(lo.x + (hi.x - lo.x) * i as f64 / LOOK as f64, lo.y + (hi.y - lo.y) * j as f64 / LOOK as f64);
            regions.iter().any(|r| r.contains(q)).then(|| under(q)).flatten().and_then(|(p, m, f)| group_of.get(&f).map(|g| (p, m, *g)))
        };
        let spots: Vec<Vec<Option<(Vec3, Vec3, usize)>>> = (0..=LOOK).map(|i| (0..=LOOK).map(|j| spot(i, j)).collect()).collect();
        let (mut outside, mut inside) = (0usize, 0usize);
        for i in 0..=LOOK {
            for j in 0..=LOOK {
                let Some((pa, na, ga)) = spots.get(i).and_then(|row| row.get(j)).copied().flatten() else { continue };
                for (k, l) in [(i + 1, j), (i, j + 1)] {
                    let Some((pb, nb, gb)) = spots.get(k).and_then(|row| row.get(l)).copied().flatten() else { continue };
                    if ga == gb {
                        continue;
                    }
                    let lean = (pb - pa).dot(nb - na);
                    let slack = (pb - pa).len() * 1e-3;
                    if lean > slack {
                        outside += 1;
                    } else if lean < -slack {
                        inside += 1;
                    }
                }
            }
        }
        // A stray pair or two the other way (at a seam, at a corner of the grid) does not count.
        if outside.min(inside) * 5 > outside.max(inside) {
            return Err(fail("the profile crosses both an outside and an inside corner; emboss each side on its own"));
        }
        if outside + inside == 0 {
            return Err(fail("the faces under the profile do not meet (a step); emboss each level on its own"));
        }
        // Over an outside corner the moved body is what lies under every set's moved surface;
        // in an inside corner, what lies under any of them. So with the blocks under the
        // surfaces, intersected over an outside corner and joined in an inside one, the raised
        // part is the prisms inside them and the sunk part the prisms outside them. With the
        // blocks over the surfaces it is the other way round: joined over an outside corner
        // and intersected in an inside one, the sunk part is the prisms inside them and the
        // raised part the prisms outside. Both ways give the same part; where the solids of
        // one cannot be combined, the other often can.
        let outside = outside > inside;
        let reach = 3.0 * d + 1.0 + size * 0.1;
        // The body's lowest point under the profiles lies a little under the lowest one looked
        // at; a sunk part's prisms run up clear of the whole body (nothing of it is over the
        // faces seen from the sketch).
        let seen = spots.iter().flatten().flatten().map(|(p, _, _)| plane.height(*p)).fold(low, f64::min);
        let under_all = seen - lap - (hi - lo).len() / LOOK as f64;
        let over_all = top - size;
        let by_blocks = |over: bool, clear: f64| -> Result<(Body, Vec<Body>, bool)> {
            let mut fits = Vec::new();
            for k in 0..groups.len() {
                // Each block's sides and far end clear of the others': no two faces coincide.
                let grow = clear * (1.0 + 0.5 * k as f64);
                let (lo, hi) = (Vec2::new(lo.x - grow, lo.y - grow), Vec2::new(hi.x + grow, hi.y + grow));
                if let Some(fit) = fit_one(Some(k), lo, hi, Some((low - reach, high + reach)))? {
                    fits.push(fit);
                }
            }
            let least = fits.iter().map(|(_, least, _)| *least).fold(f64::INFINITY, f64::min);
            let most = fits.iter().map(|(_, _, most)| *most).fold(f64::NEG_INFINITY, f64::max);
            let within = over == (depth < 0.0);
            // The prisms run from inside the body (a raised part) or from under the surfaces,
            // to over the surfaces or clear of the body (a sunk part). An end that is cut off
            // lies inside the blocks, whose far ends lie past it.
            let from = if depth > 0.0 {
                under_all
            } else if within {
                least - 1.0
            } else {
                least - lap
            };
            let to = if depth < 0.0 {
                over_all
            } else if within {
                most + 1.0
            } else {
                most + lap
            };
            let joining = if over == outside { BoolOp::Union } else { BoolOp::Intersect };
            let mut joined: Option<Body> = None;
            for (k, (fit, least, most)) in fits.into_iter().enumerate() {
                let step = lap * (1.0 + 0.5 * k as f64);
                let length = if over { to + step - least } else { most - (from - step) };
                if !(length.is_finite() && length > 1e-6) {
                    return Err(fail("the profile does not meet the body"));
                }
                let block = block_of(fit, length, over)?;
                joined = Some(match joined {
                    None => block,
                    Some(so_far) => {
                        boolean(&so_far, &block, joining)?.ok_or_else(|| fail("the faces under the profile cannot be followed across their edge"))?
                    }
                });
            }
            Ok((joined.ok_or_else(|| fail("the profile is not over the body"))?, prisms_of(from, to)?, within))
        };
        // First the way whose part is the prisms inside the blocks, but for a sunk part over
        // an outside corner; then the other; then both with the blocks reaching further round
        // the profiles (which of them the solids can be combined in is not known beforehand).
        // Each with a few tries only: a pair that cannot be combined is given up soon.
        let first = depth < 0.0 && !outside;
        let wide = clear.max(0.04 * (hi - lo).len());
        let mut failure = None;
        for (over, clear) in [(first, clear), (!first, clear), (first, wide), (!first, wide)] {
            let made = crate::with_attempt_budget(6, || by_blocks(over, clear).and_then(|(block, prisms, within)| part(&block, &prisms, within)));
            match made {
                Ok(result) => return Ok(result),
                Err(e) => failure = failure.or(Some(e)),
            }
        }
        return Err(failure.unwrap_or_else(|| fail("the faces under the profile cannot be followed across their edge")));
    };
    part(&block, &prisms, within)
}

#[cfg(test)]
mod tests {
    use super::*;
    use solidcraft_geom::Loop2;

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
        let turned = |outer: Loop2| {
            crate::revolve(&Plane::XZ, &[Region2 { outer, holes: vec![] }], Vec2::ZERO, Vec2::Y, std::f64::consts::TAU).unwrap().pop().unwrap()
        };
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
        // Out to the tube's edge, where the sunk surface turns square to the sketch: the ring
        // with a thinner tube is cut away from the profile's prism.
        let out = emboss_projected(&ring, &plane, &[rect(-5.2, -8., 9.9, 16.)], -1.0).unwrap();
        assert_eq!(out.shell_count(), 1);
        assert!(out.validity().is_empty(), "{:?}", out.validity());
        let mesh = out.tessellate_with(1e-3, true).unwrap();
        assert!(mesh.measure().volume < before - 100.0);
        assert!(!mesh.contains(Vec3::new(20., 0., 5.5)) && mesh.contains(Vec3::new(20., 0., 4.5)));
    }

    /// Across a sharp edge the raised or sunk part follows the faces on both sides and meets in
    /// a sharp edge of its own: over a block's edge and its corner, in an inside corner, and
    /// over a drum's rim.
    #[test]
    fn a_profile_across_a_sharp_edge_follows_both_faces() {
        let seen = |origin: Vec3, from: Vec3| Plane::from_normal(origin, from.normalized().unwrap()).unwrap();
        let block = crate::box_solid(Vec3::new(-10., -10., 0.), Vec3::new(10., 10., 10.)).unwrap();
        let low = crate::box_solid(Vec3::new(-10., -10., 0.), Vec3::new(10., 10., 5.)).unwrap();
        let tall = crate::box_solid(Vec3::new(0., -10., 0.), Vec3::new(10., 10., 15.)).unwrap();
        let angle = boolean(&low, &tall, BoolOp::Union).unwrap().unwrap();
        let drum = crate::cylinder(Vec3::ZERO, Vec3::Z, 10., 20.).unwrap();
        // The body, the sketch's plane, how much each face under the profile leans from it (the
        // cosine), a point in the raised part alone and one in the sunk part alone.
        let cases = [
            ("edge", &block, seen(Vec3::new(10., 0., 10.), Vec3::new(1., 0., 1.)), 0.5f64.sqrt(), Vec3::new(10.9, 0., 10.9), Vec3::new(9.5, 0., 9.5)),
            (
                "corner",
                &block,
                seen(Vec3::new(10., 10., 10.), Vec3::new(1., 1., 1.)),
                (1f64 / 3.).sqrt(),
                Vec3::new(10.9, 10.9, 10.9),
                Vec3::new(9.7, 9.7, 9.7),
            ),
            ("inside", &angle, seen(Vec3::new(0., 0., 5.), Vec3::new(-1., 0., 1.)), 0.5f64.sqrt(), Vec3::new(-0.9, 0., 6.5), Vec3::new(0.5, 0., 4.5)),
            ("rim", &drum, seen(Vec3::new(10., 0., 20.), Vec3::new(1., 0., 1.)), 0.5f64.sqrt(), Vec3::new(10.8, 0., 20.8), Vec3::new(9.6, 0., 19.6)),
        ];
        for (name, body, plane, lean, raised, sunk) in cases {
            let before = body.tessellate_with(1e-3, true).unwrap().measure().volume;
            for depth in [1.0, -1.0] {
                let out = emboss_projected(body, &plane, &[rect(-3., -2., 6., 4.)], depth).unwrap_or_else(|e| panic!("{name} {depth}: {e}"));
                assert_eq!(out.shell_count(), 1, "{name} {depth}");
                assert!(out.validity().is_empty(), "{name} {depth}: {:?}", out.validity());
                let mesh = out.tessellate_with(1e-3, true).unwrap();
                // Along the sketch's normal the part is the depth over the lean thick, all over
                // the profile's 24 mm²: the mitre at the edge neither adds nor takes.
                let change = mesh.measure().volume - before;
                assert!((change - 24. / lean * depth).abs() < if name == "rim" { 2.5 } else { 0.3 }, "{name} {depth}: {change}");
                assert_eq!(mesh.contains(raised), depth > 0., "{name} {depth}");
                assert_eq!(mesh.contains(sunk), depth > 0., "{name} {depth}");
            }
        }
        // Off a dome's side down onto the plate it stands on: the dome's moved surface runs
        // on past its foot as the ball it is, and meets the plate's in the inside corner.
        let plate = crate::box_solid(Vec3::new(0., 0., 0.), Vec3::new(60., 60., 5.)).unwrap();
        let domed = boolean(&plate, &crate::sphere(Vec3::new(30., 30., 5.), 15.).unwrap(), BoolOp::Union).unwrap().unwrap();
        let (c, sn) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let plane = seen(Vec3::new(30. + 15. * c, 30., 5. + 15. * sn), Vec3::new(c, 0., sn));
        for depth in [0.5, -0.5] {
            let out = emboss_projected(&domed, &plane, &[rect(-8.5, -8.5, 17., 17.)], depth).unwrap_or_else(|e| panic!("dome {depth}: {e}"));
            assert_eq!(out.shell_count(), 1, "dome {depth}");
            assert!(out.validity().is_empty(), "dome {depth}: {:?}", out.validity());
            let mesh = out.tessellate_with(1e-3, true).unwrap();
            // A quarter off the dome and a quarter over the plate by the dome's foot (raised),
            // a quarter under the plate there (sunk).
            assert_eq!(mesh.contains(Vec3::new(30. + 15.25 * c, 30., 5. + 15.25 * sn)), depth > 0., "dome {depth}");
            assert_eq!(mesh.contains(Vec3::new(45.6, 30., 5.25)), depth > 0., "dome {depth}");
            assert_eq!(mesh.contains(Vec3::new(45.6, 30., 4.75)), depth > 0., "dome {depth}");
            assert_eq!(mesh.contains(Vec3::new(30. + 14.75 * c, 30., 5. + 14.75 * sn)), depth > 0., "dome {depth}");
        }
        // Two levels with a wall between them, seen from straight over: each level's part is
        // raised from its own level.
        let over = Plane { origin: Vec3::new(0., 0., 15.), ..Plane::XY };
        let stepped = emboss_projected(&angle, &over, &[rect(-3., -2., 6., 4.)], 1.0).unwrap();
        assert_eq!(stepped.shell_count(), 1);
        let mesh = stepped.tessellate_with(1e-3, true).unwrap();
        let before = angle.tessellate_with(1e-3, true).unwrap().measure().volume;
        assert!((mesh.measure().volume - before - 24.).abs() < 0.3, "{}", mesh.measure().volume - before);
        assert!(mesh.contains(Vec3::new(-2., 0., 5.5)) && mesh.contains(Vec3::new(2., 0., 15.5)) && !mesh.contains(Vec3::new(-2., 0., 6.5)));
    }

    /// A block with a wave on top (a spline extruded), as a sketch drawn over it sees it.
    fn wave() -> Body {
        use solidcraft_geom::Seg2;
        let side = Plane { origin: Vec3::ZERO, x: Vec3::X, y: Vec3::Z };
        let outer = Loop2 {
            segs: vec![
                Seg2::Line { a: Vec2::new(0., 0.), b: Vec2::new(60., 0.) },
                Seg2::Line { a: Vec2::new(60., 0.), b: Vec2::new(60., 24.) },
                Seg2::Cubic { p0: Vec2::new(60., 24.), p1: Vec2::new(40., 34.), p2: Vec2::new(20., 10.), p3: Vec2::new(0., 20.) },
                Seg2::Line { a: Vec2::new(0., 20.), b: Vec2::new(0., 0.) },
            ],
        };
        crate::extrude(&side, &[Region2 { outer, holes: vec![] }], -40., 0.).unwrap().pop().unwrap()
    }

    /// A block whose wave is two spline pieces meeting smoothly at x = 30 (two faces), as a
    /// sketched spline through several points makes it.
    fn two_piece_wave() -> Body {
        use solidcraft_geom::Seg2;
        let side = Plane { origin: Vec3::ZERO, x: Vec3::X, y: Vec3::Z };
        // Tangent at the join: (-10, 0) from either side, so the faces meet smoothly.
        let outer = Loop2 {
            segs: vec![
                Seg2::Line { a: Vec2::new(0., 0.), b: Vec2::new(60., 0.) },
                Seg2::Line { a: Vec2::new(60., 0.), b: Vec2::new(60., 24.) },
                Seg2::Cubic { p0: Vec2::new(60., 24.), p1: Vec2::new(50., 30.), p2: Vec2::new(40., 22.), p3: Vec2::new(30., 22.) },
                Seg2::Cubic { p0: Vec2::new(30., 22.), p1: Vec2::new(20., 22.), p2: Vec2::new(10., 14.), p3: Vec2::new(0., 20.) },
                Seg2::Line { a: Vec2::new(0., 20.), b: Vec2::new(0., 0.) },
            ],
        };
        crate::extrude(&side, &[Region2 { outer, holes: vec![] }], -40., 0.).unwrap().pop().unwrap()
    }

    /// A profile across the smooth join of two faces (a wave of two spline pieces) is built in
    /// place too: both faces are cut along the outline where it crosses the edge between them.
    #[test]
    fn a_profile_across_two_smooth_faces_is_built_in_place() {
        let body = two_piece_wave();
        let before = body.tessellate_with(1e-3, true).unwrap().measure().volume;
        let over = Plane { origin: Vec3::new(0., 0., 40.), ..Plane::XY };
        let ring = Region2 { outer: Loop2::circle(Vec2::new(30., 20.), 6.), holes: vec![Loop2::circle(Vec2::new(30., 20.), 3.).reversed()] };
        let shapes = [
            ("circle", Region2 { outer: Loop2::circle(Vec2::new(30., 20.), 5.), holes: vec![] }),
            ("rectangle", rect(22., 14., 14., 10.)),
            ("ring", ring),
            (
                "hole across",
                Region2 { outer: Loop2::circle(Vec2::new(31., 20.), 6.), holes: vec![Loop2::circle(Vec2::new(30.5, 20.), 2.).reversed()] },
            ),
        ];
        for (name, region) in shapes {
            for depth in [1.0, -1.0] {
                let (faces, low, high) = landing(&body, &over, std::slice::from_ref(&region), true).unwrap();
                assert!(faces.len() >= 2, "{name}: across the join: {faces:?}");
                let groups = smooth_groups(&body, &faces);
                assert_eq!(groups.len(), 1, "{name}: {faces:?} {groups:?}");
                let started = std::time::Instant::now();
                let (quick, times) =
                    crate::profile::capture(|| emboss_fitted(&body, &over, std::slice::from_ref(&region), depth, low, high, &groups, true));
                let quick = quick.unwrap_or_else(|e| panic!("{name} {depth}: {e}"));
                let took = started.elapsed();
                eprintln!("in place across two faces, {name} {depth}: {took:?}, {} faces", quick.solid.face_iter().count());
                assert_eq!(times.boolean_ms, 0.0, "{name} {depth}: no boolean runs");
                assert_eq!(quick.shell_count(), 1, "{name} {depth}");
                assert!(quick.validity().is_empty(), "{name} {depth}: {:?}", quick.validity());
                let slow = emboss_fitted(&body, &over, std::slice::from_ref(&region), depth, low, high, &groups, false).unwrap();
                let (a, b) = (
                    quick.tessellate_with(1e-3, true).unwrap().measure().volume - before,
                    slow.tessellate_with(1e-3, true).unwrap().measure().volume - before,
                );
                assert!(a * depth > 0.0 && (a - b).abs() < 0.01 * b.abs() + 0.05, "{name} {depth}: in place {a}, by booleans {b}");
            }
        }
    }

    /// A profile over one free-form face is built on the face in place, with no boolean: in
    /// well under a second, the same part as the booleans make, raised or sunk, a circle, a
    /// rectangle and a ring (a profile with a hole) alike.
    #[test]
    fn a_profile_on_one_free_form_face_is_built_in_place() {
        let body = wave();
        let before = body.tessellate_with(1e-3, true).unwrap().measure().volume;
        let over = Plane { origin: Vec3::new(0., 0., 40.), ..Plane::XY };
        let ring = Region2 { outer: Loop2::circle(Vec2::new(30., 20.), 6.), holes: vec![Loop2::circle(Vec2::new(30., 20.), 3.).reversed()] };
        let shapes = [
            ("circle", Region2 { outer: Loop2::circle(Vec2::new(30., 20.), 5.), holes: vec![] }),
            ("rectangle", rect(22., 14., 14., 10.)),
            ("ring", ring),
        ];
        for (name, region) in shapes {
            for depth in [1.0, -1.0] {
                let (_, low, high) = landing(&body, &over, std::slice::from_ref(&region), true).unwrap();
                let groups = smooth_groups(&body, &landing(&body, &over, std::slice::from_ref(&region), true).unwrap().0);
                let started = std::time::Instant::now();
                let (quick, times) =
                    crate::profile::capture(|| emboss_fitted(&body, &over, std::slice::from_ref(&region), depth, low, high, &groups, true));
                let quick = quick.unwrap_or_else(|e| panic!("{name} {depth}: {e}"));
                let took = started.elapsed();
                eprintln!("in place, {name} {depth}: {took:?}, {} faces", quick.solid.face_iter().count());
                assert_eq!(times.boolean_ms, 0.0, "{name} {depth}: no boolean runs");
                assert_eq!(quick.shell_count(), 1, "{name} {depth}");
                assert!(quick.validity().is_empty(), "{name} {depth}: {:?}", quick.validity());
                let slow = emboss_fitted(&body, &over, std::slice::from_ref(&region), depth, low, high, &groups, false).unwrap();
                let (a, b) = (
                    quick.tessellate_with(1e-3, true).unwrap().measure().volume - before,
                    slow.tessellate_with(1e-3, true).unwrap().measure().volume - before,
                );
                assert!(a * depth > 0.0 && (a - b).abs() < 0.01 * b.abs() + 0.05, "{name} {depth}: in place {a}, by booleans {b}");
                // And emboss itself takes it, with no boolean.
                let (out, times) = crate::profile::capture(|| emboss_projected(&body, &over, std::slice::from_ref(&region), depth));
                let out = out.unwrap();
                assert_eq!(times.boolean_ms, 0.0, "{name} {depth}: no boolean runs");
                assert!((out.tessellate_with(1e-3, true).unwrap().measure().volume - before - a).abs() < 1e-6, "{name} {depth}");
            }
        }
    }
}
