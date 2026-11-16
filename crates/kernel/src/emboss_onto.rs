//! Emboss on any face: profiles are projected straight along the sketch normal onto the side of
//! the body that faces the sketch, then raised or sunk by an even depth along that surface's
//! normals. The walls of the raised or sunk part run along the sketch normal.
//!
//! The part is cut from a layer of the faces under the profiles: the faces offset a little the
//! other way (so the layer overlaps the body's surface instead of lying on it) and thickened
//! past the depth, then trimmed to each profile's prism and joined to, or cut from, the body.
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
    let d = depth.abs();
    // The layer starts this far on the other side of the surface.
    let lap = (d * 0.1).clamp(0.02, 0.5);
    let layer = if depth > 0.0 {
        crate::thicken(&crate::offset_surface(body, &faces, -lap, FIT)?, d + lap, false)
    } else {
        crate::thicken(&crate::offset_surface(body, &faces, lap, FIT)?, -(d + lap), false)
    }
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
}
