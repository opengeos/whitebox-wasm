//! Point-in-ring tests.

use crate::algorithms::segment::{point_on_segment, point_on_segment_eps};
use crate::geom::Coord;

/// Result for point-in-ring classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointInRing {
    /// Outside ring.
    Outside,
    /// Strictly inside ring.
    Inside,
    /// On ring boundary.
    Boundary,
}

/// Ray-casting point-in-ring classification.
pub fn classify_point_in_ring(p: Coord, ring: &[Coord]) -> PointInRing {
    if ring.len() < 4 {
        return PointInRing::Outside;
    }

    let mut inside = false;
    for i in 0..(ring.len() - 1) {
        let a = ring[i];
        let b = ring[i + 1];

        if point_on_segment(p, a, b) {
            return PointInRing::Boundary;
        }

        let y_cross = (a.y > p.y) != (b.y > p.y);
        if y_cross {
            let x_int = (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x;
            if x_int > p.x {
                inside = !inside;
            }
        }
    }

    if inside {
        PointInRing::Inside
    } else {
        PointInRing::Outside
    }
}

/// Ray-casting point-in-ring classification with caller-provided boundary epsilon.
///
/// `eps` controls the tolerance for [`PointInRing::Boundary`] classification via
/// [`point_on_segment_eps`]; the ray-casting parity test for non-boundary points
/// uses exact coordinate comparisons.
pub fn classify_point_in_ring_eps(p: Coord, ring: &[Coord], eps: f64) -> PointInRing {
    if ring.len() < 4 {
        return PointInRing::Outside;
    }

    let mut inside = false;
    for i in 0..(ring.len() - 1) {
        let a = ring[i];
        let b = ring[i + 1];

        if point_on_segment_eps(p, a, b, eps) {
            return PointInRing::Boundary;
        }

        let y_cross = (a.y > p.y) != (b.y > p.y);
        if y_cross {
            let x_int = (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x;
            if x_int > p.x {
                inside = !inside;
            }
        }
    }

    if inside {
        PointInRing::Inside
    } else {
        PointInRing::Outside
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exterior_point_outside_eps_is_not_classified_inside() {
        let ring = [
            Coord::xy(0.0, 0.05),
            Coord::xy(10.0, 1.0),
            Coord::xy(0.0, 10.0),
            Coord::xy(0.0, 0.05),
        ];
        // Distance to ring is > 0.4 > 4 * eps; previously misclassified as Inside.
        assert_eq!(
            classify_point_in_ring_eps(Coord::xy(-0.4, 0.0), &ring, 0.1),
            PointInRing::Outside
        );
        // Point within eps of an edge is still classified as Boundary.
        assert_eq!(
            classify_point_in_ring_eps(Coord::xy(-0.05, 5.0), &ring, 0.1),
            PointInRing::Boundary
        );
        // Interior point well inside the ring.
        assert_eq!(
            classify_point_in_ring_eps(Coord::xy(2.0, 2.0), &ring, 0.1),
            PointInRing::Inside
        );
    }
}
