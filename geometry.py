"""
Deterministic 3D geometry helpers for the navigation agent.

IMPORTANT (assignment rules):
- The LLM must never do geometry/math/validation. All calculations live here or in
  other Python tool code.
- Obstacle clearance validation must be reliable over the ENTIRE segment (not just
  sampled points). We use an exact/reliable segment-to-AABB minimum-distance check.
- 0.02 m sampling is used for ROUTE DISTINCTNESS (as required by the assignment),
  not as the primary obstacle-clearance safety check.
- Tolerance: 1e-6 m (touching clearance exactly is valid).

Coordinates are 3D points [x, y, z] in metres.
Obstacles/bounds are axis-aligned boxes (AABBs) with min/max corners.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

# A small tolerance from the assignment (1e-6 m).
EPS = 1e-6

# A point is a sequence of 3 numbers (x, y, z). We accept list/tuple for flexibility.
Point3D = Sequence[float]
AABB = tuple[Point3D, Point3D]  # (min_corner, max_corner)


# -----------------------------
# Basic vector helpers
# -----------------------------

def sub(a: Point3D, b: Point3D) -> tuple[float, float, float]:
    """Return a - b (3D vector subtraction)."""
    return (float(a[0]) - float(b[0]), float(a[1]) - float(b[1]), float(a[2]) - float(b[2]))


def add(a: Point3D, b: Point3D) -> tuple[float, float, float]:
    """Return a + b."""
    return (float(a[0]) + float(b[0]), float(a[1]) + float(b[1]), float(a[2]) + float(b[2]))


def scale(a: Point3D, s: float) -> tuple[float, float, float]:
    """Return a * s (scalar multiplication)."""
    return (float(a[0]) * s, float(a[1]) * s, float(a[2]) * s)


def dot(a: Point3D, b: Point3D) -> float:
    """Dot product of two 3D vectors."""
    return float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]) + float(a[2]) * float(b[2])


def norm(a: Point3D) -> float:
    """Euclidean length (magnitude) of a vector."""
    return math.sqrt(dot(a, a))


def distance(a: Point3D, b: Point3D) -> float:
    """Euclidean distance between two points."""
    return norm(sub(a, b))


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp value into [lo, hi]."""
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def lerp_point(a: Point3D, b: Point3D, t: float) -> tuple[float, float, float]:
    """Linear interpolation between points a and b.

    t=0 -> a, t=1 -> b. This defines a straight segment (assignment requirement).
    """
    return (
        float(a[0]) + (float(b[0]) - float(a[0])) * t,
        float(a[1]) + (float(b[1]) - float(a[1])) * t,
        float(a[2]) + (float(b[2]) - float(a[2])) * t,
    )


# -----------------------------
# Point / AABB distance
# -----------------------------

def point_to_aabb_distance(point: Point3D, box_min: Point3D, box_max: Point3D) -> float:
    """Euclidean distance from a point to an axis-aligned box (AABB).

    If the point is inside (or on) the box, distance is 0.
    Otherwise we clamp the point to the box and measure distance to that clamped point.
    This matches the assignment's "Euclidean distance ... from every obstacle box".
    """
    dx = 0.0
    dy = 0.0
    dz = 0.0

    px, py, pz = float(point[0]), float(point[1]), float(point[2])

    if px < float(box_min[0]):
        dx = float(box_min[0]) - px
    elif px > float(box_max[0]):
        dx = px - float(box_max[0])

    if py < float(box_min[1]):
        dy = float(box_min[1]) - py
    elif py > float(box_max[1]):
        dy = py - float(box_max[1])

    if pz < float(box_min[2]):
        dz = float(box_min[2]) - pz
    elif pz > float(box_max[2]):
        dz = pz - float(box_max[2])

    return math.sqrt(dx * dx + dy * dy + dz * dz)


# -----------------------------
# Segment / AABB minimum distance (full-segment, reliable)
# -----------------------------

def _axis_distance_to_interval(value: float, lo: float, hi: float) -> float:
    """1D distance from value to interval [lo, hi] (0 if inside)."""
    if value < lo:
        return lo - value
    if value > hi:
        return value - hi
    return 0.0


def segment_to_aabb_min_distance(
    p0: Point3D,
    p1: Point3D,
    box_min: Point3D,
    box_max: Point3D,
) -> float:
    """Minimum Euclidean distance between a line segment and an AABB.

    This checks the ENTIRE segment (all t in [0,1]), not sampled points.

    Why not sampling? A 0.02 m sample can miss a small violation between samples.
    Why not "inflate the box by clearance"? Because Euclidean distance to an AABB has
    rounded corner/edge behavior; a naive inflated AABB is not the same as true
    Euclidean clearance. The assignment states Euclidean distance >= clearance.

    Method (exact/reliable for this case):
    - Let P(t) = p0 + t*(p1-p0), t in [0,1].
    - For each axis, point-to-interval distance changes at t values where P(t) crosses
      box_min/box_max on that axis.
    - Collect those breakpoints (plus 0 and 1). Between breakpoints each axis is in a
      fixed region (below / inside / above), so squared distance is a quadratic in t.
    - The minimum over the whole segment is the minimum among interval endpoints and
      any quadratic vertex that lies inside an interval.
    """
    a = (float(p0[0]), float(p0[1]), float(p0[2]))
    b = (float(p1[0]), float(p1[1]), float(p1[2]))
    d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])  # segment direction (p1-p0)

    # Breakpoints where the "closest side" on any axis can change.
    breakpoints: list[float] = [0.0, 1.0]
    for axis in range(3):
        da = d[axis]
        if abs(da) < 1e-15:
            # Segment does not move on this axis; no boundary crossing.
            continue
        for boundary in (float(box_min[axis]), float(box_max[axis])):
            t = (boundary - a[axis]) / da
            # Keep only t values on the segment (with tiny epsilon for float safety).
            if -1e-12 <= t <= 1.0 + 1e-12:
                t_clamped = min(1.0, max(0.0, t))
                breakpoints.append(t_clamped)

    # Sort and deduplicate breakpoints.
    breakpoints.sort()
    unique_ts: list[float] = []
    for t in breakpoints:
        if not unique_ts or abs(t - unique_ts[-1]) > 1e-9:
            unique_ts.append(t)

    def dist_sq_at(t: float) -> float:
        """Squared distance from P(t) to the AABB."""
        px = a[0] + d[0] * t
        py = a[1] + d[1] * t
        pz = a[2] + d[2] * t
        dx = _axis_distance_to_interval(px, float(box_min[0]), float(box_max[0]))
        dy = _axis_distance_to_interval(py, float(box_min[1]), float(box_max[1]))
        dz = _axis_distance_to_interval(pz, float(box_min[2]), float(box_max[2]))
        return dx * dx + dy * dy + dz * dz

    def min_on_interval(t0: float, t1: float) -> float:
        """Min squared distance on [t0, t1], where active sides are fixed."""
        # Candidates: interval endpoints.
        best = min(dist_sq_at(t0), dist_sq_at(t1))

        # Build quadratic coefficients A*t^2 + B*t + C for this interval.
        # Use midpoint to determine which side (below/inside/above) each axis is on.
        tm = (t0 + t1) * 0.5
        pm = (
            a[0] + d[0] * tm,
            a[1] + d[1] * tm,
            a[2] + d[2] * tm,
        )

        quad_a = 0.0
        quad_b = 0.0
        # C is not needed to locate the vertex; we still evaluate dist_sq_at(t_vertex).
        for axis in range(3):
            lo = float(box_min[axis])
            hi = float(box_max[axis])
            v = pm[axis]
            da = d[axis]
            a0 = a[axis]
            if v < lo:
                # distance term = (lo - (a0 + da*t))
                m = -da
                c = lo - a0
                quad_a += m * m
                quad_b += 2.0 * m * c
            elif v > hi:
                # distance term = ((a0 + da*t) - hi)
                m = da
                c = a0 - hi
                quad_a += m * m
                quad_b += 2.0 * m * c
            else:
                # inside on this axis -> contributes 0 on this whole interval
                pass

        # If quadratic has curvature, its vertex may be the minimum.
        if quad_a > 1e-18:
            t_vertex = -quad_b / (2.0 * quad_a)
            if t0 < t_vertex < t1:
                best = min(best, dist_sq_at(t_vertex))

        return best

    best_sq = float("inf")
    for i in range(len(unique_ts) - 1):
        t0 = unique_ts[i]
        t1 = unique_ts[i + 1]
        if t1 - t0 < 1e-12:
            continue
        best_sq = min(best_sq, min_on_interval(t0, t1))

    # Safety fallback (should not be needed): also check endpoints directly.
    best_sq = min(best_sq, dist_sq_at(0.0), dist_sq_at(1.0))

    # Numerical guard: tiny negative due to float error should become 0.
    if best_sq < 0 and best_sq > -1e-12:
        best_sq = 0.0
    return math.sqrt(max(0.0, best_sq))


# -----------------------------
# Bounds / altitude / length helpers
# -----------------------------

def point_in_bounds(point: Point3D, bounds_min: Point3D, bounds_max: Point3D, tol: float = EPS) -> bool:
    """Check if a point is inside axis-aligned bounds (inclusive, with tolerance)."""
    return (
        float(bounds_min[0]) - tol <= float(point[0]) <= float(bounds_max[0]) + tol
        and float(bounds_min[1]) - tol <= float(point[1]) <= float(bounds_max[1]) + tol
        and float(bounds_min[2]) - tol <= float(point[2]) <= float(bounds_max[2]) + tol
    )


def segment_in_bounds(p0: Point3D, p1: Point3D, bounds_min: Point3D, bounds_max: Point3D, tol: float = EPS) -> bool:
    """Check if an entire straight segment is inside bounds (inclusive).

    Bounds form a convex AABB. A straight segment between two points that are inside a
    convex set stays inside that set. Therefore endpoint inclusion is sufficient.
    (We still check both endpoints explicitly.)
    """
    return point_in_bounds(p0, bounds_min, bounds_max, tol=tol) and point_in_bounds(
        p1, bounds_min, bounds_max, tol=tol
    )


def segment_max_altitude(p0: Point3D, p1: Point3D) -> float:
    """Maximum z value anywhere on a straight segment.

    Since z varies linearly along a straight segment, the max is at an endpoint.
    """
    return max(float(p0[2]), float(p1[2]))


def polyline_length(points: Sequence[Point3D]) -> float:
    """Total length of a polyline (sum of consecutive segment lengths)."""
    if len(points) < 2:
        return 0.0
    total = 0.0
    for i in range(len(points) - 1):
        total += distance(points[i], points[i + 1])
    return total


# -----------------------------
# Route sampling (for DISTINCTNESS only, per assignment)
# -----------------------------

def sample_polyline_points(points: Sequence[Point3D], step_m: float = 0.02) -> list[tuple[float, float, float]]:
    """Sample points along a polyline every step_m metres (default 0.02 m).

    This is used for route DISTINCTNESS checks (assignment requires 0.02 m sampling).
    It is NOT used as the primary obstacle-clearance safety check.

    The returned list includes the first point and the final point of the route.
    """
    if not points:
        return []
    if len(points) == 1:
        p = points[0]
        return [(float(p[0]), float(p[1]), float(p[2]))]

    if step_m <= 0:
        raise ValueError("step_m must be > 0")

    sampled: list[tuple[float, float, float]] = []
    for i in range(len(points) - 1):
        start = points[i]
        end = points[i + 1]
        seg_len = distance(start, end)
        if seg_len <= 1e-12:
            # Zero-length segment: just keep the start point (end will be handled next / final).
            if not sampled:
                sampled.append((float(start[0]), float(start[1]), float(start[2])))
            continue

        # Number of intervals so each sample step is <= step_m (and close to 0.02 m).
        n_steps = max(1, int(math.ceil(seg_len / step_m)))
        for step_idx in range(n_steps):  # exclude segment end here; next segment adds it
            t = step_idx / n_steps
            sampled.append(lerp_point(start, end, t))

    # Always include exact final point.
    last = points[-1]
    sampled.append((float(last[0]), float(last[1]), float(last[2])))
    return sampled


# -----------------------------
# Route clearance metric helper (uses full-segment min distance)
# -----------------------------

def route_min_clearance_to_obstacles(points: Sequence[Point3D], obstacles: Iterable[dict]) -> float:
    """Smallest Euclidean distance from ANY point of the route to ANY obstacle box.

    This is the assignment's min_clearance_m metric.

    We compute it using full-segment-to-AABB minimum distances (exact/reliable), not
    by sampling only. If there are no obstacles, returns +inf.
    """
    obs_list = list(obstacles)
    if len(points) < 2 or not obs_list:
        return float("inf")

    best = float("inf")
    for i in range(len(points) - 1):
        p0 = points[i]
        p1 = points[i + 1]
        for obs in obs_list:
            d = segment_to_aabb_min_distance(p0, p1, obs["min"], obs["max"])
            if d < best:
                best = d
    return best
