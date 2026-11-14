//! Exact radial embossing of orthogonal profiles on complete cylindrical walls.
use crate::body::{Body, Solid, from_p3, p3};
use crate::history::Change;
use crate::numbered::NumberedRegion;
use crate::offset::{Surf, surf_of};
use crate::record::Operand;
use crate::{KernelError, Result, guard};
use solidcraft_geom::{Loop2, Plane, Region2, Seg2, Vec2, Vec3};
use truck_modeling::{self as mt, Transformed, builder};

fn fail(s: &str) -> KernelError {
    KernelError::Invalid(format!("cylinder emboss: {s}"))
}
fn angle(p: Vec3, o: Vec3, axis: Vec3, radial: Vec3, tangent: Vec3) -> f64 {
    let w = p - o;
    let w = w - axis * w.dot(axis);
    w.dot(tangent).atan2(w.dot(radial))
}
fn unwrap(a: f64, around: f64) -> f64 {
    around + (a - around + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

fn wall_angles(face: &mt::Face, o: Vec3, axis: Vec3, radial: Vec3, tangent: Vec3, tol: f64) -> Option<(f64, f64)> {
    if face.boundaries().len() != 1 || face.edge_iter().count() != 4 {
        return None;
    }
    for edge in face.edge_iter() {
        if let Some(Some(mid)) = crate::offset::arc_mid(&edge, tol * 10.) {
            let am = angle(mid, o, axis, radial, tangent);
            let aa = unwrap(angle(from_p3(edge.front().point()), o, axis, radial, tangent), am);
            let ab = unwrap(angle(from_p3(edge.back().point()), o, axis, radial, tangent), am);
            return Some((aa.min(ab), aa.max(ab)));
        }
    }
    None
}

/// Certify a tessellated pick and project it onto the cylinder used by emboss.
pub fn cylinder_emboss_anchor(body: &Body, face: usize, at: Vec3) -> Result<Vec3> {
    if !at.is_finite() || at.len() > 1e9 {
        return Err(fail("invalid selected face point"));
    }
    guard("cylinder emboss anchor", || {
        let f = body.solid.face_iter().nth(face).ok_or_else(|| fail("selected face"))?;
        let tol = (body.size() * 1e-8).max(1e-8);
        let Some(Surf::Cylinder { o, a, r, convex: true }) = surf_of(f, tol) else {
            return Err(fail("selected face is not an exterior cylinder"));
        };
        let w = at - o;
        let radial = w - a * w.dot(a);
        if (radial.len() - r).abs() > (body.size() * 1e-3).max(1e-3).min(r * 0.05) {
            return Err(fail("selected point is too far from cylinder"));
        }
        Ok(o + a * w.dot(a) + radial.normalized().ok_or_else(|| fail("radial point"))? * r)
    })
}

/// Wrap sketch arc length around an exterior cylinder, retaining exact radial depth.
/// Profiles must contain orthogonal lines and lie inside one uninterrupted wall face.
pub fn emboss_cylinder(body: &Body, plane: &Plane, regions: &[Region2], depth: f64) -> Result<Body> {
    emboss_impl(body, None, plane, regions, depth, false).and_then(EmbossOutcome::body)
}

/// As [`emboss_cylinder`], requiring the saved selected point to identify that wall.
pub fn emboss_cylinder_at(body: &Body, at: Vec3, plane: &Plane, regions: &[Region2], depth: f64) -> Result<Body> {
    if !at.is_finite() || at.len() > 1e9 {
        return Err(fail("invalid selected face point"));
    }
    emboss_impl(body, Some(at), plane, regions, depth, false).and_then(EmbossOutcome::body)
}

enum EmbossOutcome {
    Body(Body),
    Anchor(usize, Vec3),
    NoMatch,
}
impl EmbossOutcome {
    fn body(self) -> Result<Body> {
        match self {
            Self::Body(body) => Ok(body),
            Self::Anchor(..) | Self::NoMatch => Err(fail("unexpected qualification result")),
        }
    }
}

/// Qualify a tangent cylindrical target without changing it. A tangent exterior
/// cylinder with an unsupported profile or depth returns an explicit error;
/// a body without such a tangent wall returns `None` for planar compatibility.
/// The anchor lies on a validated profile boundary, clear of seams and endcaps.
pub fn infer_cylinder_emboss(body: &Body, plane: &Plane, regions: &[Region2], depth: f64) -> Result<Option<(usize, Vec3)>> {
    if body.is_mesh() {
        return Ok(None);
    }
    guard("cylinder emboss inference", || {
        let tol = (body.size() * 1e-8).max(1e-8);
        let mut tangent = false;
        for (index, face) in body.solid.face_iter().enumerate() {
            if index >= 50_000 {
                return Err(fail("target search exceeds face work limit"));
            }
            if let Some(Surf::Cylinder { o, a, r, convex: true }) = surf_of(face, tol) {
                let w = plane.origin - o;
                let normal = plane.normal();
                let signed = w.dot(normal);
                if normal.dot(a).abs() < 1e-8 && (signed.abs() - r).abs() <= tol * 10.0 {
                    let radial = if signed < 0.0 { -normal } else { normal };
                    // Every supported uninterrupted wall uses one angle interval
                    // around this tangent normal, contained in (-pi,pi). A remote
                    // footprint entirely outside even that global interval cannot
                    // select this body, regardless of other unsupported faces.
                    if !profile_interval_overlaps(plane, regions, o, a.cross(radial), -std::f64::consts::PI * r, std::f64::consts::PI * r)? {
                        continue;
                    }
                    // Where the wall's faces meet (its seams) does not matter here: a sketch
                    // may touch the wall on a seam, and the profile is laid clear of them.
                    let relevant = match face_axial_bounds(face, o, a)? {
                        Some((lo, hi)) => profile_interval_overlaps(plane, regions, o, a, lo, hi)?,
                        None => true,
                    };
                    if relevant && signed < 0.0 {
                        return Err(fail("sketch normal must point outwards from the exterior wall"));
                    }
                    tangent |= relevant;
                }
            }
        }
        if !tangent {
            return Ok(None);
        }
        match emboss_impl(body, None, plane, regions, depth, true)? {
            EmbossOutcome::Anchor(index, at) => Ok(Some((index, at))),
            EmbossOutcome::NoMatch => Ok(None),
            EmbossOutcome::Body(_) => Err(fail("unexpected construction result")),
        }
    })
}

/// Whether a body contains an analytic exterior cylindrical wall. This bounded
/// preflight avoids resolving cylinder placement context for ordinary planar targets.
pub fn has_cylinder_emboss_wall(body: &Body) -> Result<bool> {
    if body.is_mesh() {
        return Ok(false);
    }
    guard("cylinder emboss target", || {
        let tol = (body.size() * 1e-8).max(1e-8);
        for (index, face) in body.solid.face_iter().enumerate() {
            if index >= 50_000 {
                return Err(fail("target search exceeds face work limit"));
            }
            if matches!(surf_of(face, tol), Some(Surf::Cylinder { convex: true, .. })) {
                return Ok(true);
            }
        }
        Ok(false)
    })
}
/// How far a wrapped profile may reach round the wall: a little under half way.
const HALF_WAY: f64 = std::f64::consts::PI - 0.05;

/// How a round wall's faces have to turn about its axis to lie clear of a profile.
struct SeamTurn {
    turn: f64,
    o: Vec3,
    axis: Vec3,
    /// The wall's faces, by index.
    walls: Vec<usize>,
}

/// A round wall's faces meet at seams that could lie anywhere round it: when the profile does
/// not fit inside one of the wall's faces as they lie, the turn about the axis that centres a
/// face under the profile. `None`: no turn is needed (or the body is not one this could help;
/// the caller's own checks say why).
fn seam_turn(body: &Body, plane: &Plane, regions: &[Region2]) -> Result<Option<SeamTurn>> {
    let tol = (body.size() * 1e-8).max(1e-8);
    let normal = plane.normal();
    let mut wall = None;
    let mut faces = Vec::new();
    for (index, face) in body.solid.face_iter().enumerate().take(4097) {
        let Some(surface) = surf_of(face, tol) else { continue };
        if wall.is_none()
            && let Surf::Cylinder { o, a, r, convex: true } = surface
            && normal.dot(a).abs() <= 1e-8
            && ((plane.origin - o).dot(normal) - r).abs() <= tol * 10.0
        {
            wall = Some((o, a, r));
        }
        faces.push((index, face, surface));
    }
    let Some((o, axis, r)) = wall else { return Ok(None) };
    let Some(radial) = normal.normalized() else { return Ok(None) };
    let tangent = axis.cross(radial);
    // The profile's reach round the wall, as angles from where the sketch touches it.
    let s0 = (plane.origin - o).dot(tangent);
    let fine = (r * 1e-3).clamp(1e-6, 0.05);
    let (mut lo, mut hi, mut count) = (f64::INFINITY, f64::NEG_INFINITY, 0usize);
    for segment in regions.iter().flat_map(|region| std::iter::once(&region.outer).chain(&region.holes)).flat_map(|lp| &lp.segs) {
        count = count.saturating_add(1);
        if count > 4096 {
            return Ok(None);
        }
        for p in segment.polyline(fine) {
            if !p.is_finite() || p.len() > 1e7 {
                return Ok(None);
            }
            let angle = (s0 + plane.dir_to_world(p).dot(tangent)) / r;
            lo = lo.min(angle);
            hi = hi.max(angle);
        }
    }
    if !(lo.is_finite() && hi.is_finite()) || hi - lo >= HALF_WAY {
        return Ok(None);
    }
    let centre = (lo + hi) / 2.0;
    let margin = 1e-6 + tol / r;
    let mut nearest: Option<(f64, f64)> = None;
    let mut walls = Vec::new();
    for (index, face, surface) in &faces {
        let Surf::Cylinder { o: fo, a: fa, r: fr, convex: true } = *surface else { continue };
        if fa.dot(axis).abs() < 1.0 - 1e-8 || (fo - o - axis * (fo - o).dot(axis)).len() > tol * 10.0 || (fr - r).abs() > tol * 10.0 {
            continue;
        }
        if face.boundaries().len() != 1 || face.edge_iter().count() != 4 {
            continue;
        }
        let Some((a0, a1)) = wall_angles(face, o, axis, radial, tangent, tol) else { continue };
        walls.push(*index);
        let mid = unwrap((a0 + a1) / 2.0, centre);
        let half = (a1 - a0) / 2.0;
        if mid - half + margin < lo && hi < mid + half - margin {
            return Ok(None);
        }
        if half * 2.0 > hi - lo + 4.0 * margin && nearest.is_none_or(|(d, _)| (mid - centre).abs() < d) {
            nearest = Some(((mid - centre).abs(), centre - mid));
        }
    }
    Ok(nearest.map(|(_, turn)| SeamTurn { turn, o, axis, walls }))
}

/// Turn the two faces of a round wall about its axis within the body's faces: the wall keeps
/// its shape and only its seams move. The faces the wall ends on (a flat end, the plate a boss
/// stands on) get the turned circles in place of the old ones. `false`, with nothing changed,
/// when the wall is not two faces between two whole circles that this can do it for.
fn reseam(faces: &mut [mt::Face], turn: &SeamTurn) -> Result<bool> {
    let [w0, w1] = turn.walls[..] else { return Ok(false) };
    let (Some(f0), Some(f1)) = (faces.get(w0), faces.get(w1)) else { return Ok(false) };
    let ring: mt::Shell = vec![f0.clone(), f1.clone()].into();
    let axis = mt::Vector3::new(turn.axis.x, turn.axis.y, turn.axis.z);
    let turned: mt::Shell = builder::rotated(&ring, p3(turn.o), axis, mt::Rad(turn.turn));
    // Each of the wall's edges with its turned copy: two seams the faces share, four arcs.
    let mut pairs: Vec<(mt::Edge, mt::Edge)> = Vec::new();
    for (old, new) in ring.face_iter().zip(turned.face_iter()) {
        for (ow, nw) in old.absolute_boundaries().iter().zip(new.absolute_boundaries()) {
            for (oe, ne) in ow.edge_iter().zip(nw.edge_iter()) {
                if !pairs.iter().any(|(e, _)| e.is_same(oe)) {
                    pairs.push((oe.clone(), ne.clone()));
                }
            }
        }
    }
    if pairs.len() != 6 {
        return Ok(false);
    }
    let image = |edge: &mt::Edge| pairs.iter().find(|(old, _)| old.is_same(edge)).map(|(old, new)| if old.orientation() == edge.orientation() { new.clone() } else { new.inverse() });
    let mut replaced: Vec<(usize, mt::Face)> = Vec::new();
    for (index, face) in faces.iter().enumerate() {
        if index == w0 || index == w1 {
            continue;
        }
        let mut wires = Vec::new();
        let mut touched = false;
        for wire in face.absolute_boundaries() {
            let images: Vec<Option<mt::Edge>> = wire.edge_iter().map(&image).collect();
            if images.iter().all(Option::is_none) {
                wires.push(wire.clone());
            } else if images.iter().all(Option::is_some) {
                touched = true;
                wires.push(images.into_iter().flatten().collect::<Vec<_>>().into());
            } else {
                // The circle runs on into other edges: its seam points cannot move.
                return Ok(false);
            }
        }
        if touched {
            let mut rebuilt = mt::Face::try_new(wires, face.surface()).map_err(|e| fail(&e.to_string()))?;
            if !face.orientation() {
                rebuilt.invert();
            }
            replaced.push((index, rebuilt));
        }
    }
    for (index, face) in replaced {
        if let Some(slot) = faces.get_mut(index) {
            *slot = face;
        }
    }
    for (index, face) in [w0, w1].into_iter().zip(turned.face_iter()) {
        if let Some(slot) = faces.get_mut(index) {
            *slot = face.clone();
        }
    }
    Ok(true)
}


/// Whether every face of the body is a cylinder about one axis or a flat end square to it: a
/// cylinder or a tube, the same all the way round.
fn round_all_the_way(body: &Body) -> bool {
    let tol = (body.size() * 1e-8).max(1e-8);
    let mut frame: Option<(Vec3, Vec3)> = None;
    let mut flat = Vec::new();
    for face in body.solid.face_iter().take(17) {
        match surf_of(face, tol) {
            Some(Surf::Cylinder { o, a, .. }) => match frame {
                None => frame = Some((o, a)),
                Some((fo, fa)) => {
                    if fa.dot(a).abs() < 1.0 - 1e-8 || (o - fo - fa * (o - fo).dot(fa)).len() > tol * 10.0 {
                        return false;
                    }
                }
            },
            Some(Surf::Plane { n, .. }) => flat.push(n),
            _ => return false,
        }
    }
    body.solid.face_iter().take(17).count() <= 16 && frame.is_some_and(|(_, a)| flat.iter().all(|n| n.dot(a).abs() > 1.0 - 1e-8))
}

/// Sinking a profile into a round wall of a larger body takes material from under the wall
/// only: refused when anything else of the body (a bore, a pocket from the other side) reaches
/// into what would be taken away. Checked on the body's display points, so a guard, not a proof.
#[allow(clippy::too_many_arguments)]
fn sunk_band_is_clear(body: &Body, plane: &Plane, regions: &[Region2], wall: usize, o: Vec3, axis: Vec3, r: f64, rr: f64, tangent: Vec3) -> Result<()> {
    let radial = plane.normal().normalized().ok_or_else(|| fail("radial frame"))?;
    let s0 = (plane.origin - o).dot(tangent);
    let z0 = (plane.origin - o).dot(axis);
    let (mut slo, mut shi, mut zlo, mut zhi) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    let fine = (r * 1e-2).clamp(1e-6, 0.5);
    for segment in regions.iter().flat_map(|region| &region.outer.segs) {
        for p in segment.polyline(fine) {
            let w = plane.dir_to_world(p);
            slo = slo.min(s0 + w.dot(tangent));
            shi = shi.max(s0 + w.dot(tangent));
            zlo = zlo.min(z0 + w.dot(axis));
            zhi = zhi.max(z0 + w.dot(axis));
        }
    }
    let mesh = body.tessellate((body.size() * 1e-3).max(1e-4))?;
    let centre = (slo + shi) / (2.0 * r);
    let margin = (r - rr) * 0.02;
    for (tri, face) in mesh.triangles.iter().zip(&mesh.tri_face) {
        if *face as usize == wall {
            continue;
        }
        let Some(corners) = mesh.tri(tri) else { continue };
        for p in corners {
            let h = (p - o).dot(axis);
            let v = p - o - axis * h;
            let rho = v.len();
            if rho <= rr + margin || rho >= r - margin || h <= zlo || h >= zhi {
                continue;
            }
            let theta = unwrap(angle(p, o, axis, radial, tangent), centre);
            if theta * r > slo && theta * r < shi {
                return Err(fail("the cut would break into other parts of the body; use a smaller depth"));
            }
        }
    }
    Ok(())
}

fn emboss_impl(body: &Body, anchor: Option<Vec3>, plane: &Plane, regions: &[Region2], depth: f64, qualify: bool) -> Result<EmbossOutcome> {
    body.require_brep("cylinder emboss")?;
    if !depth.is_finite() || depth.abs() < 1e-6 || depth.abs() > 1e6 || regions.is_empty() || regions.len() > 64 {
        return Err(fail("needs finite nonzero depth and 1..64 profiles"));
    }
    if !plane.origin.is_finite()
        || !plane.x.is_finite()
        || !plane.y.is_finite()
        || (plane.x.len() - 1.0).abs() > 1e-8
        || (plane.y.len() - 1.0).abs() > 1e-8
        || plane.x.dot(plane.y).abs() > 1e-8
    {
        return Err(fail("invalid sketch frame"));
    }
    guard("cylinder emboss", || {
        if body.solid.boundaries().len() != 1 || body.solid.face_iter().take(4097).count() > 4096 || body.solid.edge_iter().take(65537).count() > 65536 {
            return Err(fail("the body has too many faces, or a void inside"));
        }
        // A body that is round all the way (a cylinder, a tube): its wall's seams are turned
        // out of the profile's way (the body as given is still the operand). Any other body
        // keeps its faces as they are, and the profile has to fit one face of the round wall.
        let given = body;
        let round = round_all_the_way(body);
        let seams = seam_turn(body, plane, regions)?;
        let turned = match &seams {
            Some(turn) if round => Some(crate::ops::transform(body, Vec3::ZERO, turn.o, turn.axis, turn.turn)?),
            _ => None,
        };
        let body = turned.as_ref().unwrap_or(given);
        let mut faces: Vec<_> = body.solid.face_iter().cloned().collect();
        if !round && let Some(turn) = &seams {
            reseam(&mut faces, turn)?;
        }
        let tol = (body.size() * 1e-8).max(1e-8);
        let surfaces: Vec<Option<Surf>> = faces.iter().map(|f| surf_of(f, tol)).collect();
        let mut chosen = None;
        for (fi, s) in surfaces.iter().enumerate() {
            let Some(Surf::Cylinder { o, a, r, convex: true }) = *s else { continue };
            let w = plane.origin - o;
            let radial = plane.normal();
            if radial.dot(a).abs() > 1e-8 || (w.dot(radial) - r).abs() > tol * 10.0 {
                continue;
            }
            let radial = radial.normalized().ok_or_else(|| fail("radial frame"))?;
            let tangent = a.cross(radial);
            let f = faces.get(fi).ok_or_else(|| fail("face"))?;
            if f.boundaries().len() != 1 || f.edge_iter().count() != 4 {
                continue;
            }
            let Some((alo, ahi)) = wall_angles(f, o, a, radial, tangent, tol) else {
                continue;
            };
            // The wall's face under the profile's first point.
            let first = regions.first().and_then(|region| region.outer.segs.first()).ok_or_else(|| fail("empty profile"))?.start();
            let under = unwrap(((plane.origin - o).dot(tangent) + plane.dir_to_world(first).dot(tangent)) / r, (alo + ahi) / 2.0);
            if under <= alo + tol / r || under >= ahi - tol / r {
                continue;
            }
            if chosen.is_some() {
                return Err(fail("ambiguous cylindrical face"));
            }
            // The face's angles as the profile's are counted: from where the sketch touches.
            let shift = ((plane.origin - o).dot(tangent) + plane.dir_to_world(first).dot(tangent)) / r - under;
            chosen = Some((fi, o, a, r, radial, tangent, alo + shift, ahi + shift));
        }
        let (fi, o, axis, r, radial, tangent, alo, ahi) =
            chosen.ok_or_else(|| fail("sketch must be tangent to one complete exterior cylindrical wall, its profile no more than half way round it"))?;
        if qualify && !profile_interval_overlaps(plane, regions, o, tangent, alo * r, ahi * r)? {
            return Ok(EmbossOutcome::NoMatch);
        }
        let mut inner: f64 = 0.0;
        let (lo, hi) = if round {
            let mut caps = Vec::new();
            for s in &surfaces {
                match *s {
                    Some(Surf::Plane { n, d }) if n.dot(axis).abs() > 1.0 - 1e-8 => caps.push((d - n.dot(o)) / n.dot(axis)),
                    Some(Surf::Cylinder { o: co, a: ca, r: cr, convex })
                        if ca.dot(axis).abs() > 1.0 - 1e-8 && (co - o - axis * (co - o).dot(axis)).len() < tol * 10.0 =>
                    {
                        if convex && (cr - r).abs() > tol * 10.0 {
                            return Err(fail("interrupted or stepped cylinder"));
                        }
                        if !convex {
                            inner = inner.max(cr);
                        }
                    }
                    _ => return Err(fail("requires a complete cylinder or coaxial sleeve")),
                }
            }
            if caps.len() != 2 {
                return Err(fail("requires two planar endcaps"));
            }
            (caps.iter().copied().fold(f64::INFINITY, f64::min), caps.iter().copied().fold(f64::NEG_INFINITY, f64::max))
        } else {
            // A round wall on a larger body (a boss on a plate): the wall's face itself says
            // how far it runs along the axis.
            let face = faces.get(fi).ok_or_else(|| fail("face"))?;
            face_axial_bounds(face, o, axis)?.ok_or_else(|| fail("the round wall's ends are not plain circles"))?
        };
        // An infinite cylinder can be tangent while its finite wall is far from
        // the selected footprint. Conservative analytic/control-polygon bounds
        // exclude that body before unsupported-profile or depth diagnostics.
        if qualify && !profile_interval_overlaps(plane, regions, o, axis, lo, hi)? {
            return Ok(EmbossOutcome::NoMatch);
        }
        let rr = r + depth;
        if rr <= inner + tol * 10.0 {
            return Err(fail("depth reaches the axis or inner wall"));
        }
        if !round && depth < 0.0 && !qualify {
            sunk_band_is_clear(body, plane, regions, fi, o, axis, r, rr, tangent)?;
        }
        if let Some(at) = anchor {
            let h = (at - o).dot(axis);
            let v = at - o - axis * h;
            if (v.len() - r).abs() > tol * 10.0 || h <= lo + tol || h >= hi - tol {
                return Err(fail("saved selection no longer identifies the sketch's cylindrical face"));
            }
        }
        let z0 = (plane.origin - o).dot(axis);
        let s0 = (plane.origin - o).dot(tangent);
        let map2 = |p: Vec2| Vec2::new(s0 + plane.dir_to_world(p).dot(tangent), z0 + plane.dir_to_world(p).dot(axis));
        // The sketch's frame onto (arc length, height) is a rigid motion, mirrored when the
        // sketch's x and y turn the other way round the wall.
        let mirrored = plane.x.dot(tangent) * plane.y.dot(axis) - plane.y.dot(tangent) * plane.x.dot(axis) < 0.0;
        let map_seg = |s: &Seg2| -> Seg2 {
            match *s {
                Seg2::Arc { center, radius, sweep, .. } => {
                    let c = map2(center);
                    let from = map2(s.start()) - c;
                    Seg2::Arc { center: c, radius, start: from.y.atan2(from.x), sweep: if mirrored { -sweep } else { sweep } }
                }
                _ => s.map_controls(map2),
            }
        };
        // How finely a wrapped curve is checked against the wall's seam and ends.
        let check = (r * 1e-3).clamp(1e-6, 0.05);
        let mut count = 0usize;
        // The regions mapped onto the wall as given (their loops' turning may differ from the
        // sketch's): profile numbering follows them.
        let mut unoriented = Vec::new();
        for reg in regions {
            let mut loops = Vec::new();
            for lp in std::iter::once(&reg.outer).chain(&reg.holes) {
                count = count.saturating_add(lp.segs.len());
                if count > 4096 {
                    return Err(fail("profile geometry budget"));
                }
                if lp.segs.is_empty() || !lp.is_closed(tol) {
                    return Err(fail("profile geometry budget or open loop"));
                }
                // A loop of one or two curves (a circle, a slot's ends) is cut into at least
                // three, so its wrapped edges never run from a corner back to itself.
                let mut given = lp.segs.clone();
                while given.len() < 3 {
                    given = given.iter().flat_map(|s| {
                        let (a, b) = s.split_half();
                        [a, b]
                    }).collect();
                }
                let mut segs = Vec::new();
                for s in &given {
                    if !s.start().is_finite() || !s.end().is_finite() || s.start().len() > 1e7 || s.end().len() > 1e7 {
                        return Err(fail("nonfinite or excessive profile coordinates"));
                    }
                    let m = map_seg(s);
                    if m.length() < tol {
                        return Err(fail("profile has an edge of no length"));
                    }
                    for p in m.polyline(check) {
                        if !p.is_finite() || p.x / r <= alo + tol / r || p.x / r >= ahi - tol / r || p.y <= lo + tol || p.y >= hi - tol {
                            return Err(fail("profile crosses a cylinder seam or endcap boundary"));
                        }
                    }
                    segs.push(m);
                }
                loops.push(Loop2 { segs });
            }
            let mut given = loops.into_iter();
            unoriented.push(Region2 { outer: given.next().ok_or_else(|| fail("profile"))?, holes: given.collect() });
        }
        let numbered: Vec<NumberedRegion> = crate::numbered::number_regions(&unoriented).iter().map(NumberedRegion::oriented).collect();
        let mapped: Vec<Region2> = numbered.iter().map(NumberedRegion::region).collect();
        validate_profiles(&mapped, tol)?;
        if qualify {
            let segment = mapped.first().and_then(|region| region.outer.segs.first()).ok_or_else(|| fail("empty profile"))?;
            let p = (segment.start() + segment.end()) * 0.5;
            let at = o + axis * p.y + (radial * (p.x / r).cos() + tangent * (p.x / r).sin()) * r;
            // The face of the body as given that the anchor is on (its faces lie turned from
            // the ones worked on here when the seams were moved out of the way).
            let theta = angle(at, o, axis, radial, tangent);
            let on = given
                .solid
                .face_iter()
                .enumerate()
                .find(|(_, face)| {
                    matches!(surf_of(face, tol), Some(Surf::Cylinder { r: fr, convex: true, .. }) if (fr - r).abs() <= tol * 10.0)
                        && wall_angles(face, o, axis, radial, tangent, tol).is_some_and(|(a0, a1)| {
                            let t = unwrap(theta, (a0 + a1) / 2.0);
                            a0 < t && t < a1
                        })
                })
                .map_or(fi, |(index, _)| index);
            return Ok(EmbossOutcome::Anchor(on, at));
        }
        let at = |p: Vec2, radius: f64| o + axis * p.y + (radial * (p.x / r).cos() + tangent * (p.x / r).sin()) * radius;
        let selected = faces.get(fi).ok_or_else(|| fail("face"))?;
        let mut base_patches = vec![selected.absolute_boundaries().clone()];
        let mut hole_patches = Vec::new();
        let mut footprints = Vec::new();
        let mut added = Vec::new();
        let k = rr / r;
        let coord = |v: Vec3| [v.x, v.y, v.z];
        let av = coord(axis);
        let ov = coord(o);
        let mut m = [[0.0; 4]; 4];
        for (j, col) in m.iter_mut().take(3).enumerate() {
            for (i, slot) in col.iter_mut().take(3).enumerate() {
                *slot = if i == j { k } else { 0.0 } + (1.0 - k) * av.get(i).copied().unwrap_or(0.0) * av.get(j).copied().unwrap_or(0.0);
            }
        }
        for (i, oi) in ov.iter().enumerate() {
            let translation =
                *oi - (0..3).map(|j| m.get(j).and_then(|row| row.get(i)).copied().unwrap_or(0.0) * ov.get(j).copied().unwrap_or(0.0)).sum::<f64>();
            if let Some(slot) = m.get_mut(3).and_then(|row| row.get_mut(i)) {
                *slot = translation;
            }
        }
        if let Some(slot) = m.get_mut(3).and_then(|row| row.get_mut(3)) {
            *slot = 1.0;
        }
        let [c0, c1, c2, c3] = m;
        let [a, b, c, d] = c0;
        let [e, f, g, h] = c1;
        let [i, j, l, n] = c2;
        let [p, q, s, t] = c3;
        let mat = mt::Matrix4::new(a, b, c, d, e, f, g, h, i, j, l, n, p, q, s, t);
        let raised = selected.oriented_surface().transformed(mat);
        // History of the faces added (walls from their profile segments, the raised or sunk
        // region the profile's end cap), in the order added.
        let mut added_history = Vec::new();
        for reg in &numbered {
            let mut cap = Vec::new();
            for (li, numbered_loop) in reg.loops().enumerate() {
                let lp = &numbered_loop.lp;
                let (base, top, walls) = wrapped_loop(lp, r, rr, &at)?;
                // One wall per segment, in order.
                added_history.extend((0..walls.len()).map(|j| crate::record::profile(numbered_loop.numbers(j))));
                if li == 0 {
                    footprints.push((lp, base.inverse()));
                } else {
                    let index = base_patches.len();
                    base_patches.push(vec![base.inverse()]);
                    hole_patches.push((lp, index));
                }
                cap.push(top);
                added.extend(walls);
            }
            added.push(mt::Face::try_new(cap, raised.clone()).map_err(|e| fail(&e.to_string()))?);
            added_history.push(crate::record::cap(true));
        }
        // An island inside a profile hole cuts that hole's original-radius patch,
        // rather than adding another hole to the already-cut exterior patch.
        for (lp, wire) in footprints {
            let probe = lp.segs.first().ok_or_else(|| fail("empty profile"))?.start();
            let owner = hole_patches
                .iter()
                .filter(|(hole, _)| hole.contains(probe))
                .min_by(|(a, _), (b, _)| a.signed_area().abs().total_cmp(&b.signed_area().abs()))
                .map(|(_, index)| *index)
                .unwrap_or(0);
            base_patches.get_mut(owner).ok_or_else(|| fail("profile ownership"))?.push(wire);
        }
        let mut all: Vec<_> = faces.iter().enumerate().filter(|(i, _)| *i != fi).map(|(_, f)| f.clone()).collect();
        // History (one operand, the body; profile numbering over `regions`), face by face as
        // gathered: the other faces kept, the wall's pieces left around the footprints (split
        // when the profile's holes leave more than one), then the faces added.
        let pieces = if base_patches.len() > 1 { Change::Split } else { Change::Modified };
        let mut history: Vec<_> = crate::record::kept_except(faces.len(), fi).collect();
        history.extend(std::iter::repeat_n(crate::record::from_face(0, fi, pieces), base_patches.len()));
        history.extend(added_history);
        for patch in base_patches {
            all.push(mt::Face::try_new(patch, selected.oriented_surface()).map_err(|e| fail(&e.to_string()))?);
        }
        all.extend(added);
        let solid = Solid::try_new(vec![all.into()]).map_err(|e| fail(&e.to_string()))?;
        let result = Body::new(solid)?;
        if !result.validity().is_empty() {
            return Err(fail("rebuilt cylinder is not a closed manifold"));
        }
        Ok(EmbossOutcome::Body(crate::record::attach(result, &[Operand::new(given)], Some(history), Default::default())?))
    })
}

fn profile_interval_overlaps(plane: &Plane, regions: &[Region2], o: Vec3, axis: Vec3, lo: f64, hi: f64) -> Result<bool> {
    let z0 = (plane.origin - o).dot(axis);
    let direction = Vec2::new(plane.x.dot(axis), plane.y.dot(axis));
    let mut count = 0usize;
    let mut overlaps = false;
    for region in regions {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for segment in &region.outer.segs {
            count = count.saturating_add(1);
            if count > 4096 {
                return Err(fail("profile geometry budget"));
            }
            let mut add = |p: Vec2| -> Result<()> {
                if !p.is_finite() || p.len() > 1e7 {
                    return Err(fail("nonfinite or excessive profile coordinates"));
                }
                let z = z0 + p.dot(direction);
                min = min.min(z);
                max = max.max(z);
                Ok(())
            };
            match *segment {
                Seg2::Line { a, b } => {
                    add(a)?;
                    add(b)?;
                }
                Seg2::Arc { center, radius, .. } => {
                    add(center)?;
                    if !radius.is_finite() || radius <= 0.0 || radius > 1e7 {
                        return Err(fail("invalid profile radius"));
                    }
                    let z = z0 + center.dot(direction);
                    min = min.min(z - radius * direction.len());
                    max = max.max(z + radius * direction.len());
                }
                Seg2::Cubic { p0, p1, p2, p3 } => {
                    for p in [p0, p1, p2, p3] {
                        add(p)?;
                    }
                }
                Seg2::Conic { a, apex, b, w } if w.is_finite() && w > 0.0 => {
                    for p in [a, apex, b] {
                        add(p)?;
                    }
                }
                Seg2::Bezier { n, p } if (1..=solidcraft_geom::MAX_BEZIER_DEGREE as u8).contains(&n) => {
                    for p in p.iter().take(usize::from(n) + 1) {
                        add(*p)?;
                    }
                }
                _ => return Err(fail("unsupported profile geometry")),
            }
        }
        overlaps |= min < hi && max > lo;
    }
    Ok(overlaps)
}

fn face_axial_bounds(face: &mt::Face, o: Vec3, axis: Vec3) -> Result<Option<(f64, f64)>> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut count = 0usize;
    let mut add = |point: Vec3| -> Result<()> {
        count = count.saturating_add(1);
        if count > 100_000 || !point.is_finite() {
            return Err(fail("target boundary work limit or nonfinite geometry"));
        }
        let z = (point - o).dot(axis);
        lo = lo.min(z);
        hi = hi.max(z);
        Ok(())
    };
    for edge in face.edge_iter() {
        match edge.curve() {
            mt::Curve::Line(_) => {
                add(from_p3(edge.front().point()))?;
                add(from_p3(edge.back().point()))?;
            }
            mt::Curve::BSplineCurve(curve) => {
                for point in curve.control_points() {
                    add(from_p3(*point))?;
                }
            }
            mt::Curve::NurbsCurve(curve) => {
                for point in curve.control_points() {
                    if !point.w.is_finite() || point.w <= 0.0 {
                        return Ok(None);
                    }
                    add(Vec3::new(point.x / point.w, point.y / point.w, point.z / point.w))?;
                }
            }
            mt::Curve::IntersectionCurve(_) => return Ok(None),
        }
    }
    Ok((lo.is_finite() && hi.is_finite()).then_some((lo, hi)))
}

fn wrapped_loop(lp: &Loop2, r: f64, rr: f64, at: &impl Fn(Vec2, f64) -> Vec3) -> Result<(mt::Wire, mt::Wire, Vec<mt::Face>)> {
    let base: Vec<_> = lp.segs.iter().map(|s| builder::vertex(p3(at(s.start(), r)))).collect();
    let top: Vec<_> = lp.segs.iter().map(|s| builder::vertex(p3(at(s.start(), rr)))).collect();
    let radial: Vec<_> = base.iter().zip(&top).map(|(a, b)| builder::line(a, b)).collect();
    let mut be = Vec::new();
    let mut te = Vec::new();
    let mut walls = Vec::new();
    for (i, s) in lp.segs.iter().enumerate() {
        let next = (i + 1) % lp.segs.len();
        let (Some(a), Some(b), Some(c), Some(d), Some(ra), Some(rb)) =
            (base.get(i), base.get(next), top.get(i), top.get(next), radial.get(i), radial.get(next))
        else {
            return Err(fail("loop topology"));
        };
        // A line along the axis stays a line and one round the wall an arc, both with a flat
        // side; any other curve wraps to a cubic spline through its points on the wall (and the
        // same spline moved out radially at the top), with a ruled side between the two.
        let (eb, et, flat) = match *s {
            Seg2::Line { a: sa, b: sb } if (sb.x - sa.x).abs() <= 1e-10 => (builder::line(a, b), builder::line(c, d), true),
            Seg2::Line { a: sa, b: sb } if (sb.y - sa.y).abs() <= 1e-10 => {
                (builder::circle_arc(a, b, p3(at(s.mid(), r))), builder::circle_arc(c, d, p3(at(s.mid(), rr))), true)
            }
            _ => {
                let n = wrap_samples(s, r);
                let ts: Vec<f64> = (0..=n).map(|k| k as f64 / n as f64).collect();
                let low: Vec<Vec3> = ts.iter().map(|&t| at(s.point_at(t), r)).collect();
                let high: Vec<Vec3> = ts.iter().map(|&t| at(s.point_at(t), rr)).collect();
                let (Some(lc), Some(hc)) = (crate::build::interpolate_cubic(&low), crate::build::interpolate_cubic(&high)) else {
                    return Err(fail("wrapped curve"));
                };
                (mt::Edge::new(a, b, mt::Curve::BSplineCurve(lc)), mt::Edge::new(c, d, mt::Curve::BSplineCurve(hc)), false)
            }
        };
        let w: mt::Wire = vec![eb.clone(), rb.clone(), et.inverse(), ra.inverse()].into();
        walls.push(if flat {
            builder::try_attach_plane(&[w]).map_err(|e| fail(&e.to_string()))?
        } else {
            let surface = mt::BSplineSurface::homotopy(eb.oriented_curve().lift_up(), et.oriented_curve().lift_up());
            mt::Face::try_new(vec![w], mt::Surface::NurbsSurface(mt::NurbsSurface::new(surface))).map_err(|e| fail(&e.to_string()))?
        });
        be.push(eb);
        te.push(et);
    }
    Ok((be.into(), te.into(), walls))
}

/// How many spans a wrapped curve's spline gets: enough for its own bends (a chord error of
/// about a thousandth of the radius) and for the wall's turn under it (one span per 3°).
fn wrap_samples(s: &Seg2, r: f64) -> usize {
    let bends = s.polyline((r * 1e-3).clamp(1e-5, 0.02)).len().saturating_sub(1);
    let turn = ((s.end().x - s.start().x).abs().max((s.mid().x - s.start().x).abs() * 2.0) / r / 3f64.to_radians()).ceil() as usize;
    (bends * 2).max(turn).clamp(6, 256)
}

fn validate_profiles(regions: &[Region2], tol: f64) -> Result<()> {
    let loops: Vec<_> = regions.iter().flat_map(|r| std::iter::once(&r.outer).chain(&r.holes)).collect();
    // Each edge as a fine polyline with its box: curves are tested where they run, not by
    // their chords (two bowed edges of a letter can clear each other while their chords cross).
    let extent = loops.iter().flat_map(|lp| lp.segs.iter()).flat_map(|s| [s.start(), s.mid()]).fold((Vec2::new(f64::INFINITY, f64::INFINITY), Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY)), |(lo, hi), p| {
        (Vec2::new(lo.x.min(p.x), lo.y.min(p.y)), Vec2::new(hi.x.max(p.x), hi.y.max(p.y)))
    });
    let fine = ((extent.1 - extent.0).len() * 1e-5).clamp(1e-7, 1e-3);
    struct Edge {
        l: usize,
        i: usize,
        s: Seg2,
        pts: Vec<Vec2>,
        lo: Vec2,
        hi: Vec2,
    }
    let edges: Vec<Edge> = loops
        .iter()
        .enumerate()
        .flat_map(|(l, lp)| lp.segs.iter().enumerate().map(move |(i, s)| (l, i, *s)))
        .map(|(l, i, s)| {
            let pts = s.polyline(fine);
            let lo = pts.iter().fold(Vec2::new(f64::INFINITY, f64::INFINITY), |m, p| Vec2::new(m.x.min(p.x), m.y.min(p.y)));
            let hi = pts.iter().fold(Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY), |m, p| Vec2::new(m.x.max(p.x), m.y.max(p.y)));
            Edge { l, i, s, pts, lo, hi }
        })
        .collect();
    let mut work = 0usize;
    for (k, e) in edges.iter().enumerate() {
        for f in edges.iter().skip(k + 1) {
            if e.lo.x > f.hi.x + tol || f.lo.x > e.hi.x + tol || e.lo.y > f.hi.y + tol || f.lo.y > e.hi.y + tol {
                continue;
            }
            let len = loops.get(e.l).map(|lp| lp.segs.len()).unwrap_or(0);
            if e.l == f.l && ((e.i + 1) % len == f.i || (f.i + 1) % len == e.i) {
                continue;
            }
            work = work.saturating_add(e.pts.len().saturating_mul(f.pts.len()));
            if work > 50_000_000 {
                return Err(fail("profile geometry budget"));
            }
            let crosses = e.pts.windows(2).any(|u| {
                let (Some(&a), Some(&b)) = (u.first(), u.get(1)) else { return false };
                let ab = b - a;
                f.pts.windows(2).any(|w| {
                    let (Some(&c), Some(&d)) = (w.first(), w.get(1)) else { return false };
                    let cd = d - c;
                    let cross = ab.cross(cd);
                    if cross.abs() <= 1e-300 {
                        return false;
                    }
                    let u = (c - a).cross(cd) / cross;
                    let v = (c - a).cross(ab) / cross;
                    (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v)
                })
            });
            let (s, t) = (&e.s, &f.s);
            if crosses
                || [s.start(), s.end()].iter().any(|p| t.point_at(t.closest_param(*p)).dist(*p) < tol)
                || [t.start(), t.end()].iter().any(|p| s.point_at(s.closest_param(*p)).dist(*p) < tol)
            {
                return Err(fail("profile boundaries intersect or touch"));
            }
        }
    }
    for (i, r) in regions.iter().enumerate() {
        if r.area() <= tol * tol {
            return Err(fail("profile has no area"));
        }
        for (h, lp) in r.holes.iter().enumerate() {
            if !r.outer.contains(lp.segs.first().ok_or_else(|| fail("empty hole"))?.start()) {
                return Err(fail("hole outside profile"));
            }
            for other in r.holes.iter().skip(h + 1) {
                if lp.contains(other.segs.first().ok_or_else(|| fail("empty hole"))?.start())
                    || other.contains(lp.segs.first().ok_or_else(|| fail("empty hole"))?.start())
                {
                    return Err(fail("nested profile holes"));
                }
            }
        }
        for other in regions.iter().skip(i + 1) {
            if r.contains(other.outer.segs.first().ok_or_else(|| fail("empty profile"))?.start())
                || other.contains(r.outer.segs.first().ok_or_else(|| fail("empty profile"))?.start())
            {
                return Err(fail("overlapping profiles"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn profile() -> Region2 {
        Region2 { outer: Loop2::polygon(&[Vec2::new(-2., 5.), Vec2::new(2., 5.), Vec2::new(2., 10.), Vec2::new(-2., 10.)]), holes: vec![] }
    }
    fn plane() -> Plane {
        Plane::new(Vec3::Y * 10., -Vec3::X, Vec3::Z).unwrap()
    }
    #[test]
    fn inference_uses_finite_wall_footprint_and_an_interior_profile_anchor() {
        let near = crate::cylinder(Vec3::ZERO, Vec3::Z, 10., 20.).unwrap();
        let far = crate::cylinder(Vec3::Z * 100., Vec3::Z, 10., 20.).unwrap();
        let other = crate::cylinder(Vec3::Z * 120., Vec3::Z, 8., 10.).unwrap();
        let unsupported = crate::ops::join_pieces(vec![far.clone(), other]).unwrap().unwrap();
        let regions = [profile()];
        for body in [&far, &unsupported] {
            assert!(infer_cylinder_emboss(body, &plane(), &regions, 1.).unwrap().is_none());
        }
        for x in [20., 80.] {
            let base = crate::cylinder(Vec3::X * x, Vec3::Z, 10., 20.).unwrap();
            let step = crate::cylinder(Vec3::X * x + Vec3::Z * 20., Vec3::Z, 8., 10.).unwrap();
            let remote = crate::ops::join_pieces(vec![base, step]).unwrap().unwrap();
            let inferred = infer_cylinder_emboss(&remote, &plane(), &regions, 1.);
            if x == 20. {
                // The offset maps this footprint across the remote wall's seam;
                // partial relevance must retain conservative unsupported refusal.
                assert!(inferred.is_err());
            } else {
                assert!(inferred.unwrap().is_none());
            }
        }
        let (index, anchor) = infer_cylinder_emboss(&near, &plane(), &regions, 1.).unwrap().unwrap();
        assert!(anchor.z > 0. && anchor.z < 20.);
        assert!((anchor.x.hypot(anchor.y) - 10.).abs() < 1e-9);
        assert!(cylinder_emboss_anchor(&near, index, anchor).unwrap().dist(anchor) < 1e-10);
        let shifted = Plane::new(Vec3::new(-3., 10., 0.), -Vec3::X, Vec3::Z).unwrap();
        let shifted_profile =
            Region2 { outer: Loop2::polygon(&[Vec2::new(-5., 5.), Vec2::new(-1., 5.), Vec2::new(-1., 10.), Vec2::new(-5., 10.)]), holes: vec![] };
        let (_, other_anchor) = infer_cylinder_emboss(&near, &shifted, std::slice::from_ref(&shifted_profile), 1.).unwrap().unwrap();
        assert!(other_anchor.dist(anchor) < 1e-10);
        let before = near.tessellate_with(1e-4, true).unwrap().measure().volume;
        let result = emboss_cylinder_at(&near, other_anchor, &shifted, &[shifted_profile], 1.).unwrap();
        assert!((result.tessellate_with(1e-4, true).unwrap().measure().volume - before - 21.).abs() < 0.02);
        assert!(infer_cylinder_emboss(&near, &plane(), &regions, -10.).is_err());
        let inward = Plane::new(Vec3::Y * 10., Vec3::X, Vec3::Z).unwrap();
        assert!(infer_cylinder_emboss(&near, &inward, &regions, 1.).unwrap_err().to_string().contains("outwards"));
    }
    #[test]
    fn wrapped_nested_island_uses_its_enclosing_hole_patch() {
        let body = crate::cylinder(Vec3::ZERO, Vec3::Z, 10., 20.).unwrap();
        let mut ring = profile();
        ring.holes.push(Loop2::polygon(&[Vec2::new(-1., 6.), Vec2::new(1., 6.), Vec2::new(1., 9.), Vec2::new(-1., 9.)]));
        let island =
            Region2 { outer: Loop2::polygon(&[Vec2::new(-0.5, 6.5), Vec2::new(0.5, 6.5), Vec2::new(0.5, 8.5), Vec2::new(-0.5, 8.5)]), holes: vec![] };
        let before = body.tessellate_with(1e-4, true).unwrap().measure().volume;
        for depth in [1., -1.] {
            for regions in [vec![ring.clone(), island.clone()], vec![island.clone(), ring.clone()]] {
                let result = emboss_cylinder(&body, &plane(), &regions, depth).unwrap();
                assert_eq!(result.shell_count(), 1);
                assert!(result.validity().is_empty());
                let after = result.tessellate_with(1e-4, true).unwrap().measure().volume;
                let expected = 16. * (depth + depth * depth / 20.);
                assert!((after - before - expected).abs() < 0.02, "{} vs {expected}", after - before);
                let mesh = result.tessellate_with(0.001, true).unwrap();
                for (s, raised) in [(0., true), (0.75, false), (1.5, true)] {
                    let radial = -Vec3::X * (s / 10.0_f64).sin() + Vec3::Y * (s / 10.0_f64).cos();
                    let radius = if depth > 0. { 10.5 } else { 9.5 };
                    assert_eq!(mesh.contains(radial * radius + Vec3::Z * 7.5), if depth > 0. { raised } else { !raised });
                }
            }
        }
    }

    #[test]
    fn exact_wrapped_rectangle_is_connected_and_has_radial_depth() {
        let body = crate::cylinder(Vec3::ZERO, Vec3::Z, 10., 20.).unwrap();
        for depth in [1., -1.] {
            let result = emboss_cylinder(&body, &plane(), &[profile()], depth).unwrap();
            assert_eq!(result.shell_count(), 1);
            assert!(result.validity().is_empty());
            let before = body.tessellate_with(1e-4, true).unwrap().measure().volume;
            let after = result.tessellate_with(1e-4, true).unwrap().measure().volume;
            let expected = if depth > 0. { 21. } else { -19. };
            assert!((after - before - expected).abs() < 0.02, "{} vs {expected}", after - before);
            let mesh = result.tessellate_with(0.001, true).unwrap();
            for s in [-1.5, 0., 1.5] {
                let radial = -Vec3::X * (s / 10.0_f64).sin() + Vec3::Y * (s / 10.0_f64).cos();
                assert_eq!(mesh.contains(radial * (if depth > 0. { 10.5 } else { 9.5 }) + Vec3::Z * 7.5), depth > 0.);
            }
        }
    }

    #[test]
    fn wrapped_holes_and_concave_profiles_preserve_material_on_rotated_axes() {
        let origin = Vec3::new(123.0, -456.0, 789.0);
        let axis = Vec3::X;
        let radial = Vec3::Y;
        let tangent = Vec3::Z;
        let body = crate::cylinder(origin, axis, 10.0, 20.0).unwrap();
        let plane = Plane::new(origin + radial * 10.0, tangent, axis).unwrap();
        let mut holed = profile();
        holed.holes.push(Loop2::polygon(&[Vec2::new(-1., 6.), Vec2::new(1., 6.), Vec2::new(1., 9.), Vec2::new(-1., 9.)]));
        let concave = Region2 {
            outer: Loop2::polygon(&[
                Vec2::new(-2., 5.),
                Vec2::new(2., 5.),
                Vec2::new(2., 7.),
                Vec2::new(0., 7.),
                Vec2::new(0., 10.),
                Vec2::new(-2., 10.),
            ]),
            holes: vec![],
        };
        for profile in [holed, concave] {
            for depth in [1., -1.] {
                let result = emboss_cylinder_at(&body, origin + radial * 10.0 + axis * 7.5, &plane, std::slice::from_ref(&profile), depth).unwrap();
                assert_eq!(result.shell_count(), 1);
                let before = body.tessellate_with(1e-4, true).unwrap().measure().volume;
                let after = result.tessellate_with(1e-4, true).unwrap().measure().volume;
                let want = profile.area().abs() * (depth + depth * depth / 20.0);
                assert!((after - before - want).abs() < 0.02, "{} vs {want}", after - before);
                let point = |s: f64, z: f64, r: f64| origin + axis * z + (radial * (s / 10.0).cos() + tangent * (s / 10.0).sin()) * r;
                let mesh = result.tessellate_with(0.001, true).unwrap();
                for (s, z) in [(-1.5, 7.5), (1.5, 7.5), (0.5, 6.5)] {
                    let material = profile.contains(Vec2::new(s, z));
                    assert_eq!(mesh.contains(point(s, z, if depth > 0. { 10.5 } else { 9.5 })), if depth > 0. { material } else { !material });
                }
                let imported = crate::step_import(&crate::step_export(&[&result], "wrapped cylinder").unwrap()).unwrap();
                assert!(imported.warnings.is_empty(), "{:?}", imported.warnings);
                assert_eq!(imported.bodies.len(), 1);
                let round = imported.bodies.first().unwrap();
                assert!(round.body.validity().is_empty());
                let roundmesh = round.body.tessellate_with(0.001, true).unwrap();
                assert_eq!(roundmesh.contains(point(-1.5, 7.5, if depth > 0. { 10.5 } else { 9.5 })), depth > 0.);
                let cut = crate::boolean(
                    &round.body,
                    &crate::box_solid(origin + Vec3::new(5., -20., -20.), origin + Vec3::new(10., 20., 20.)).unwrap(),
                    crate::BoolOp::Cut,
                )
                .unwrap()
                .unwrap();
                assert!(!cut.tessellate(0.01).unwrap().contains(point(-1.5, 7.5, 9.0)));
            }
        }
    }

    #[test]
    fn any_profile_wraps_round_the_wall_with_radial_depth() {
        let body = crate::cylinder(Vec3::ZERO, Vec3::Z, 10., 20.).unwrap();
        let before = body.tessellate_with(1e-4, true).unwrap().measure().volume;
        let circle = Region2 { outer: Loop2::circle(Vec2::new(0., 7.5), 2.), holes: vec![] };
        let slanted = Region2 { outer: Loop2::polygon(&[Vec2::new(-3., 4.), Vec2::new(1., 5.), Vec2::new(3., 12.), Vec2::new(-1., 11.)]), holes: vec![] };
        let ring = Region2 { outer: Loop2::circle(Vec2::new(0., 10.), 4.), holes: vec![Loop2::circle(Vec2::new(0., 10.), 2.)] };
        let curvy = Region2 {
            outer: Loop2 {
                segs: vec![
                    Seg2::Line { a: Vec2::new(-4., 3.), b: Vec2::new(4., 3.) },
                    Seg2::Cubic { p0: Vec2::new(4., 3.), p1: Vec2::new(6., 8.), p2: Vec2::new(2., 12.), p3: Vec2::new(4., 16.) },
                    Seg2::Line { a: Vec2::new(4., 16.), b: Vec2::new(-4., 16.) },
                    Seg2::Arc { center: Vec2::new(-4., 9.5), radius: 6.5, start: std::f64::consts::FRAC_PI_2, sweep: std::f64::consts::PI },
                ],
            },
            holes: vec![],
        };
        // Clear of the wall's seam, a little round from the sketch's x = -9.6.
        let curvy = Region2 { outer: Loop2 { segs: curvy.outer.segs.iter().map(|s| s.map_controls(|p| p + Vec2::new(5., 0.))).map(|s| match s { Seg2::Arc { center, radius, start, sweep } => Seg2::Arc { center: center + Vec2::new(5., 0.), radius, start, sweep }, s => s }).collect() }, holes: vec![] };
        for (profile, name) in [(circle, "circle"), (slanted, "slanted"), (ring, "ring"), (curvy, "curvy")] {
            for depth in [1., -0.5] {
                let result = emboss_cylinder(&body, &plane(), std::slice::from_ref(&profile), depth)
                    .unwrap_or_else(|e| panic!("{name} {depth}: {e}"));
                assert_eq!(result.shell_count(), 1, "{name}");
                assert!(result.validity().is_empty(), "{name}: {:?}", result.validity());
                let after = result.tessellate_with(1e-4, true).unwrap().measure().volume;
                // Radial depth over a wall of radius 10: the profile's area grows by (1 + d/20).
                let want = profile.area().abs() * (depth + depth * depth / 20.0);
                assert!((after - before - want).abs() < want.abs() * 0.01 + 0.02, "{name} {depth}: {} vs {want}", after - before);
                let point = |s: f64, z: f64, rad: f64| (-Vec3::X * (s / 10.0_f64).sin() + Vec3::Y * (s / 10.0_f64).cos()) * rad + Vec3::Z * z;
                let mesh = result.tessellate_with(0.001, true).unwrap();
                let inside = profile.interior_point();
                let probe = point(inside.x, inside.y, 10.0 + depth / 2.);
                assert_eq!(mesh.contains(probe), depth > 0., "{name} {depth}");
            }
        }
    }

    /// The wall's two faces meet at seams that could lie anywhere: a profile over one wraps as
    /// well as any other, as far as just under half way round; further is refused.
    #[test]
    fn a_profile_over_the_wall_s_seam_wraps_like_any_other() {
        let body = crate::cylinder(Vec3::ZERO, Vec3::Z, 10., 20.).unwrap();
        let before = body.tessellate_with(1e-4, true).unwrap().measure().volume;
        let point = |s: f64, z: f64, rad: f64| (-Vec3::X * (s / 10.0_f64).sin() + Vec3::Y * (s / 10.0_f64).cos()) * rad + Vec3::Z * z;
        // Every 2 mm round the whole wall: wherever the seams are, some of these lie over them.
        for step in 0..32 {
            let s = -31.0 + 2.0 * step as f64;
            let circle = Region2 { outer: Loop2::circle(Vec2::new(s, 10.), 3.), holes: vec![] };
            for depth in [1., -1.] {
                let result = emboss_cylinder(&body, &plane(), std::slice::from_ref(&circle), depth).unwrap_or_else(|e| panic!("at {s}, {depth}: {e}"));
                assert_eq!(result.shell_count(), 1);
                assert!(result.validity().is_empty(), "at {s}: {:?}", result.validity());
                let after = result.tessellate_with(1e-4, true).unwrap().measure().volume;
                let want = circle.area().abs() * (depth + depth * depth / 20.0);
                assert!((after - before - want).abs() < 0.05, "at {s}, {depth}: {} vs {want}", after - before);
                assert_eq!(result.tessellate_with(0.001, true).unwrap().contains(point(s, 10., 10.0 + depth / 2.)), depth > 0., "at {s}");
            }
        }
        // 28 mm round a wall 62.8 mm about: under half way, anywhere. 34 mm: over half way.
        for s in [-30., -9.6, 0., 17.] {
            let wide = Region2 { outer: Loop2::polygon(&[Vec2::new(s, 5.), Vec2::new(s + 28., 5.), Vec2::new(s + 28., 10.), Vec2::new(s, 10.)]), holes: vec![] };
            let result = emboss_cylinder(&body, &plane(), &[wide], 1.).unwrap_or_else(|e| panic!("wide at {s}: {e}"));
            assert!(result.validity().is_empty());
            assert!((result.tessellate_with(1e-4, true).unwrap().measure().volume - before - 147.).abs() < 0.1);
        }
        let over = Region2 { outer: Loop2::polygon(&[Vec2::new(-17., 5.), Vec2::new(17., 5.), Vec2::new(17., 10.), Vec2::new(-17., 10.)]), holes: vec![] };
        assert!(emboss_cylinder(&body, &plane(), &[over], 1.).is_err());
    }

    /// A round boss on a plate, one body: profiles wrap round the boss wherever they are drawn,
    /// over the seams of its wall too, raised or sunk; the plate stays as it is.
    #[test]
    fn a_boss_on_a_plate_takes_wrapped_profiles_all_round() {
        let plate = crate::box_solid(Vec3::new(-30., -30., -5.), Vec3::new(30., 30., 0.)).unwrap();
        let boss = crate::cylinder(-Vec3::Z * 2., Vec3::Z, 10., 22.).unwrap();
        let body = crate::boolean(&plate, &boss, crate::BoolOp::Union).unwrap().unwrap();
        assert_eq!(body.shell_count(), 1);
        assert!(!round_all_the_way(&body));
        let before = body.tessellate_with(1e-4, true).unwrap().measure().volume;
        let point = |s: f64, z: f64, rad: f64| (-Vec3::X * (s / 10.0_f64).sin() + Vec3::Y * (s / 10.0_f64).cos()) * rad + Vec3::Z * z;
        for step in 0..16 {
            let s = -31.0 + 4.0 * step as f64;
            let circle = Region2 { outer: Loop2::circle(Vec2::new(s, 10.), 3.), holes: vec![] };
            for depth in [1., -1.] {
                let result = emboss_cylinder(&body, &plane(), std::slice::from_ref(&circle), depth).unwrap_or_else(|e| panic!("at {s}, {depth}: {e}"));
                assert_eq!(result.shell_count(), 1);
                assert!(result.validity().is_empty(), "at {s}: {:?}", result.validity());
                let after = result.tessellate_with(1e-4, true).unwrap().measure().volume;
                let want = circle.area().abs() * (depth + depth * depth / 20.0);
                assert!((after - before - want).abs() < 0.05, "at {s}, {depth}: {} vs {want}", after - before);
                assert_eq!(result.tessellate_with(0.001, true).unwrap().contains(point(s, 10., 10.0 + depth / 2.)), depth > 0., "at {s}");
            }
        }
        // Past the boss's top, or down onto the plate: refused.
        for z in [19., 1.] {
            let off = Region2 { outer: Loop2::circle(Vec2::new(0., z), 3.), holes: vec![] };
            assert!(emboss_cylinder(&body, &plane(), &[off], 1.).is_err());
        }
        // A bore down the boss: a cut that would reach it is refused, a shallow one is made.
        let bore = crate::cylinder(Vec3::Z * 5., Vec3::Z, 8., 20.).unwrap();
        let bored = crate::boolean(&body, &bore, crate::BoolOp::Cut).unwrap().unwrap();
        let circle = Region2 { outer: Loop2::circle(Vec2::new(0., 12.), 3.), holes: vec![] };
        assert!(emboss_cylinder(&bored, &plane(), std::slice::from_ref(&circle), -3.).is_err());
        assert!(emboss_cylinder(&bored, &plane(), &[circle], -1.).unwrap().validity().is_empty());
    }

    #[test]
    fn sleeve_depth_and_hostile_profiles_refuse_changes_atomically() {
        let outer = crate::cylinder(Vec3::ZERO, Vec3::Z, 10., 20.).unwrap();
        let inner = crate::cylinder(-Vec3::Z, Vec3::Z, 8., 22.).unwrap();
        let sleeve = crate::boolean(&outer, &inner, crate::BoolOp::Cut).unwrap().unwrap();
        let good = emboss_cylinder(&sleeve, &plane(), &[profile()], -1.).unwrap();
        assert_eq!(good.shell_count(), 1);
        let before = crate::step_export(&[&sleeve], "unchanged").unwrap();
        let mut cap = profile();
        cap.outer = Loop2::polygon(&[Vec2::new(-2., 19.), Vec2::new(2., 19.), Vec2::new(2., 21.), Vec2::new(-2., 21.)]);
        let mut crossing = profile();
        crossing.outer = Loop2::polygon(&[Vec2::new(-2., 5.), Vec2::new(2., 10.), Vec2::new(-2., 10.), Vec2::new(2., 5.)]);
        for (profiles, d) in [
            (vec![profile()], -2.),
            (vec![cap], 1.),
            (vec![crossing], 1.),
            (vec![profile()], f64::NAN),
            (vec![profile(); 65], 1.),
        ] {
            assert!(emboss_cylinder(&sleeve, &plane(), &profiles, d).is_err());
        }
        // A saved pick anywhere on the wall names it; one off the wall, or past its end, does not.
        assert!(emboss_cylinder_at(&sleeve, -Vec3::Y * 10. + Vec3::Z * 7.5, &plane(), &[profile()], 1.).is_ok());
        assert!(emboss_cylinder_at(&sleeve, Vec3::Y * 9. + Vec3::Z * 7.5, &plane(), &[profile()], 1.).is_err());
        assert!(emboss_cylinder_at(&sleeve, Vec3::Y * 10. + Vec3::Z * 25., &plane(), &[profile()], 1.).is_err());
        assert_eq!(crate::step_export(&[&sleeve], "unchanged").unwrap(), before);
    }
}
