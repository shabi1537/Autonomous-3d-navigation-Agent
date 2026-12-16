"""
Deterministic tool functions for the navigation agent.

IMPORTANT (assignment rules):
- The LLM must never calculate route lengths, obstacle clearance, geometric validity,
  or ranking values. These are deterministic Python operations.
- Every route included as "valid" in final output must have passed validation here.
- Validation checks the ENTIRE segment (not only waypoints). Clearance uses the
  reliable segment-to-AABB minimum-distance function from geometry.py.

This module will grow in later steps (route generation, distinctness, ranking).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from geometry import (
    EPS,
    point_in_bounds,
    polyline_length,
    route_min_clearance_to_obstacles,
    sample_polyline_points,
    segment_in_bounds,
    segment_max_altitude,
    segment_to_aabb_min_distance,
)


# The schema allows only these failed-check names.
ALLOWED_FAILED_CHECKS = ("obstacle_clearance", "bounds", "altitude", "distance")

# Assignment rules for distinctness/ranking.
DISTINCTNESS_SAMPLE_STEP_M = 0.02
DISTINCTNESS_MIN_SEPARATION_M = 1.5
RANKING_PRIMARY_TIE_EPS_M = 0.001

# When there are no obstacles, "distance to any obstacle box" is undefined.
# The result schema requires min_clearance_m to be a finite number >= 0, so we use a
# documented finite sentinel for the no-obstacle case. Real assignment scenes have
# obstacles; this keeps output schema-compliant if a no-obstacle scene is used.
NO_OBSTACLE_CLEARANCE_M = 999999.0


def _is_finite_number(value: Any) -> bool:
    """True for finite int/float numbers (rejects bool, NaN, Inf)."""
    # bool is a subclass of int in Python, so reject it explicitly.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_close_point(a: Sequence[float], b: Sequence[float], tol: float = EPS) -> bool:
    """Return True if two 3D points are equal within tolerance."""
    return (
        abs(float(a[0]) - float(b[0])) <= tol
        and abs(float(a[1]) - float(b[1])) <= tol
        and abs(float(a[2]) - float(b[2])) <= tol
    )


def _coerce_point3d(value: Any, label: str) -> tuple[float, float, float]:
    """Validate/coerce a 3D point [x,y,z] with finite numeric values (no bool)."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-item list [x,y,z], got: {value!r}")
    coords: list[float] = []
    for item in value:
        if not _is_finite_number(item):
            raise ValueError(f"{label} contains a non-finite/non-numeric value: {value!r}")
        coords.append(float(item))
    return (coords[0], coords[1], coords[2])


def _normalize_obstacles(obstacles: Any) -> list[dict[str, Any]]:
    """Normalize obstacle dicts and validate numeric corners and AABB ordering."""
    if obstacles is None:
        return []
    if not isinstance(obstacles, list):
        raise ValueError("obstacles must be a list")
    normalized: list[dict[str, Any]] = []
    for obs in obstacles:
        if not isinstance(obs, dict) or "min" not in obs or "max" not in obs:
            raise ValueError(f"Obstacle missing min/max: {obs!r}")
        min_corner = _coerce_point3d(obs["min"], "obstacle.min")
        max_corner = _coerce_point3d(obs["max"], "obstacle.max")
        axis_names = ("x", "y", "z")
        for i, axis_name in enumerate(axis_names):
            if min_corner[i] > max_corner[i] + EPS:
                obs_id = obs.get("id", "?")
                raise ValueError(
                    f"Obstacle '{obs_id}' has inverted {axis_name} bounds: "
                    f"min {min_corner[i]} > max {max_corner[i]}"
                )
        normalized.append({"id": obs.get("id", ""), "min": list(min_corner), "max": list(max_corner)})
    return normalized


def _validate_constraints(constraints: Any) -> dict[str, Any]:
    """Validate constraint structure and numeric values."""
    if not isinstance(constraints, dict):
        raise ValueError("constraints must be a dict")

    for key in ("start", "goal", "bounds", "max_altitude", "max_distance", "clearance"):
        if key not in constraints:
            raise ValueError(f"constraints missing required key: {key}")

    start = _coerce_point3d(constraints["start"], "start")
    goal = _coerce_point3d(constraints["goal"], "goal")

    bounds = constraints["bounds"]
    if not isinstance(bounds, dict) or "min" not in bounds or "max" not in bounds:
        raise ValueError("bounds must be a dict with 'min' and 'max'")
    bounds_min = _coerce_point3d(bounds["min"], "bounds.min")
    bounds_max = _coerce_point3d(bounds["max"], "bounds.max")
    for axis, name in enumerate(("x", "y", "z")):
        if bounds_min[axis] > bounds_max[axis] + EPS:
            raise ValueError(f"bounds.min {name} is greater than bounds.max {name}")

    numeric: dict[str, float] = {}
    for key in ("max_altitude", "max_distance", "clearance"):
        value = constraints[key]
        if not _is_finite_number(value):
            raise ValueError(f"{key} must be a finite number, got: {value!r}")
        numeric[key] = float(value)
    if numeric["max_distance"] <= 0:
        raise ValueError("max_distance must be > 0")
    if numeric["clearance"] < 0:
        raise ValueError("clearance must be >= 0")

    obstacles = _normalize_obstacles(constraints.get("obstacles", []))
    return {
        "start": start,
        "goal": goal,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
        "max_altitude": numeric["max_altitude"],
        "max_distance": numeric["max_distance"],
        "clearance": numeric["clearance"],
        "obstacles": obstacles,
    }


def round_metric(value: float, decimals: int = 3) -> float:
    """Round a metric for reporting (assignment examples use 3 decimals).

    Note: validation decisions use tolerances (EPS), not rounded display values.
    """
    return round(float(value), decimals)


def build_schema_rejected_route(
    *,
    waypoints: Any,
    failed_checks: Any,
    route_id: str | None = None,
) -> dict[str, Any] | None:
    """Build a schema-compatible rejected_routes entry, or return None.

    Assignment schema constraints (result.schema.json):
    - rejected_routes[].waypoints must be schema-valid (2..30 points, each 3 numbers)
    - rejected_routes[].failed_checks must contain >=1 item and only allowed enum values

    Therefore malformed/structural-only candidates (e.g. endpoint mismatch, >30 points,
    malformed coords, or no schema-allowed failed check) must NOT be serialized into the
    final result rejected_routes. Keep them in internal logs/agent trace instead.
    """
    if not isinstance(waypoints, (list, tuple)) or not (2 <= len(waypoints) <= 30):
        return None

    normalized_wps: list[list[float]] = []
    for idx, wp in enumerate(waypoints):
        if not isinstance(wp, (list, tuple)) or len(wp) != 3:
            return None
        coords: list[float] = []
        for v in wp:
            if not _is_finite_number(v):
                return None
            coords.append(float(v))
        normalized_wps.append(coords)

    if not isinstance(failed_checks, (list, tuple)) or len(failed_checks) < 1:
        return None

    allowed: list[str] = []
    for check in failed_checks:
        if check not in ALLOWED_FAILED_CHECKS:
            return None
        if check not in allowed:
            allowed.append(check)
    if not allowed:
        return None

    entry: dict[str, Any] = {"waypoints": normalized_wps, "failed_checks": allowed}
    if route_id is not None:
        entry["id"] = str(route_id)
    return entry


def _structural_failure(
    *,
    length_m: float,
    min_clearance_m: float,
    issues: list[str],
    structural_checks: dict[str, bool | None],
) -> dict[str, Any]:
    """Return a non-valid result for structural/format errors.

    Schema note: failed_checks items are limited to the 4 validation checks.
    Structural issues (malformed coords, endpoint mismatch, >30 waypoints) are
    therefore reported as valid=False with issues and structural_checks, but we do
    NOT invent schema failed_check names.

    The 4 geometric checks are set to None here because they were NOT evaluated for
    this structural rejection. This avoids falsely reporting a geometric failure.
    """
    return {
        "valid": False,
        "failed_checks": [],
        "checks": {
            "obstacle_clearance": None,
            "bounds": None,
            "altitude": None,
            "distance": None,
        },
        "structural_checks": structural_checks,
        "length_m": length_m,
        "min_clearance_m": min_clearance_m,
        "issues": issues,
    }


def validate_route(
    waypoints: Sequence[Sequence[float]],
    constraints: dict[str, Any],
) -> dict[str, Any]:
    """Validate a candidate route against all assignment rules.

    Returns a structured deterministic dict:
    - valid: bool
    - failed_checks: list[str] (only schema-allowed check names)
    - checks: dict with the 4 schema check booleans
    - structural_checks: endpoint/waypoint-shape/count checks (not schema failed_checks)
    - length_m, min_clearance_m: raw computed metrics
    - issues: human-readable debug/log details
    """
    issues: list[str] = []
    failed: list[str] = []

    # --- Constraints (must be valid; invalid constraints are caller/input errors) ---
    c = _validate_constraints(constraints)

    # --- Basic waypoint structure ---
    if not isinstance(waypoints, (list, tuple)) or len(waypoints) < 2:
        # Waypoint shape/count prevents geometric evaluation. Endpoint match is only
        # computable when there are at least 2 well-formed points; otherwise unknown.
        start_end: bool | None = None
        waypoint_shape_ok = False
        waypoint_count_ok = isinstance(waypoints, (list, tuple)) and len(waypoints) <= 30
        if isinstance(waypoints, (list, tuple)) and len(waypoints) >= 2:
            try:
                first = _coerce_point3d(waypoints[0], "waypoint[0]")
                last = _coerce_point3d(waypoints[-1], f"waypoint[{len(waypoints)-1}]")
                start_end = _is_close_point(first, c["start"]) and _is_close_point(last, c["goal"])
                waypoint_shape_ok = True
            except ValueError:
                start_end = None
                waypoint_shape_ok = False
        return _structural_failure(
            length_m=0.0,
            min_clearance_m=NO_OBSTACLE_CLEARANCE_M if not c["obstacles"] else 0.0,
            issues=["Route must contain at least 2 waypoints (start and goal)."],
            structural_checks={"waypoint_shape": waypoint_shape_ok, "start_end": start_end, "waypoint_count": waypoint_count_ok},
        )

    waypoint_count_ok = len(waypoints) <= 30

    coords: list[tuple[float, float, float]] = []
    for idx, wp in enumerate(waypoints):
        try:
            coords.append(_coerce_point3d(wp, f"waypoint[{idx}]"))
        except ValueError as exc:
            # Compute start_end independently when endpoint coordinates are available.
            start_end: bool | None = None
            if len(waypoints) >= 2:
                try:
                    first = _coerce_point3d(waypoints[0], "waypoint[0]")
                    last = _coerce_point3d(waypoints[-1], f"waypoint[{len(waypoints)-1}]")
                    start_end = _is_close_point(first, c["start"]) and _is_close_point(last, c["goal"])
                except ValueError:
                    start_end = None
            return _structural_failure(
                length_m=0.0,
                min_clearance_m=NO_OBSTACLE_CLEARANCE_M if not c["obstacles"] else 0.0,
                issues=[str(exc)],
                structural_checks={"waypoint_shape": False, "start_end": start_end, "waypoint_count": waypoint_count_ok},
            )

    if not waypoint_count_ok:
        endpoint_ok = _is_close_point(coords[0], c["start"]) and _is_close_point(coords[-1], c["goal"])
        issues = [f"Route has {len(coords)} waypoints; maximum allowed is 30."]
        if not endpoint_ok:
            issues.append(
                "Route endpoints do not match constraints start/goal "
                f"(first={coords[0]}, expected_start={c['start']}, "
                f"last={coords[-1]}, expected_goal={c['goal']})."
            )
        return _structural_failure(
            length_m=polyline_length(coords),
            min_clearance_m=(
                NO_OBSTACLE_CLEARANCE_M
                if not c["obstacles"]
                else route_min_clearance_to_obstacles(coords, c["obstacles"])
            ),
            issues=issues,
            structural_checks={"waypoint_shape": True, "start_end": endpoint_ok, "waypoint_count": False},
        )

    # --- Endpoint rule (assignment: first=start, last=goal) ---
    endpoint_ok = _is_close_point(coords[0], c["start"]) and _is_close_point(coords[-1], c["goal"])
    if not endpoint_ok:
        issues.append(
            "Route endpoints do not match constraints start/goal "
            f"(first={coords[0]}, expected_start={c['start']}, "
            f"last={coords[-1]}, expected_goal={c['goal']})."
        )

    # --- Metrics (deterministic) ---
    length_m = polyline_length(coords)
    min_clearance_m = route_min_clearance_to_obstacles(coords, c["obstacles"])
    if min_clearance_m == float("inf"):
        # No obstacles present: no obstacle-clearance violation possible.
        # Use a finite, documented sentinel for schema compliance (number >= 0).
        min_clearance_m = NO_OBSTACLE_CLEARANCE_M

    # --- Check 1: bounds (entire segment) ---
    bounds_ok = True
    for i, p in enumerate(coords):
        if not point_in_bounds(p, c["bounds_min"], c["bounds_max"], tol=EPS):
            bounds_ok = False
            issues.append(
                f"Waypoint {i} {p} is outside bounds min={c['bounds_min']} max={c['bounds_max']}."
            )
            break
    if bounds_ok:
        for i in range(len(coords) - 1):
            # Convex AABB: endpoint inclusion is sufficient for the whole straight segment,
            # but we keep the explicit segment check for clarity/defense.
            if not segment_in_bounds(coords[i], coords[i + 1], c["bounds_min"], c["bounds_max"], tol=EPS):
                bounds_ok = False
                issues.append(f"Segment {i}->{i+1} goes outside bounds.")
                break
    if not bounds_ok:
        failed.append("bounds")

    # --- Check 2: altitude (entire segment) ---
    altitude_ok = True
    for i in range(len(coords) - 1):
        seg_max_z = segment_max_altitude(coords[i], coords[i + 1])
        if seg_max_z > c["max_altitude"] + EPS:
            altitude_ok = False
            issues.append(
                f"Segment {i}->{i+1} exceeds max_altitude: max_z={seg_max_z:.6f} > {c['max_altitude']:.6f}."
            )
            break
    if not altitude_ok:
        failed.append("altitude")

    # --- Check 3: obstacle clearance (entire segment, Euclidean distance to AABB) ---
    obstacle_ok = True
    for i in range(len(coords) - 1):
        p0 = coords[i]
        p1 = coords[i + 1]
        for obs in c["obstacles"]:
            dmin = segment_to_aabb_min_distance(p0, p1, obs["min"], obs["max"])
            if dmin < c["clearance"] - EPS:
                obstacle_ok = False
                obs_id = obs.get("id", "?")
                issues.append(
                    f"Segment {i}->{i+1} violates obstacle clearance for obstacle '{obs_id}': "
                    f"min_distance={dmin:.6f} m < clearance={c['clearance']:.6f} m."
                )
                break
        if not obstacle_ok:
            break
    if not obstacle_ok:
        failed.append("obstacle_clearance")

    # --- Check 4: max distance ---
    distance_ok = length_m <= c["max_distance"] + EPS
    if not distance_ok:
        failed.append("distance")
        issues.append(
            f"Route length {length_m:.6f} m exceeds max_distance {c['max_distance']:.6f} m."
        )

    checks = {
        "obstacle_clearance": obstacle_ok,
        "bounds": bounds_ok,
        "altitude": altitude_ok,
        "distance": distance_ok,
    }
    structural_checks = {
        "waypoint_shape": True,
        "start_end": endpoint_ok,
        "waypoint_count": waypoint_count_ok,
    }

    # Final validity: all 4 schema checks pass AND structural rules pass.
    is_valid = all(checks.values()) and all(structural_checks.values())

    failed_unique: list[str] = [name for name in ALLOWED_FAILED_CHECKS if name in failed]

    return {
        "valid": is_valid,
        "failed_checks": failed_unique,
        "checks": checks,
        "structural_checks": structural_checks,
        "length_m": length_m,
        "min_clearance_m": min_clearance_m,
        "issues": issues,
    }


# -----------------------------
# Route distinctness (0.02 m sampling, both directions)
# -----------------------------

def _validate_sample_step(step_m: Any) -> float:
    if not _is_finite_number(step_m) or float(step_m) <= 0:
        raise ValueError(f"sample_step_m must be a finite number > 0, got: {step_m!r}")
    return float(step_m)


def _validate_min_separation(min_separation_m: Any) -> float:
    if not _is_finite_number(min_separation_m) or float(min_separation_m) < 0:
        raise ValueError(f"min_separation_m must be a finite number >= 0, got: {min_separation_m!r}")
    return float(min_separation_m)


def _validate_route_waypoints_for_sampling(waypoints: Any, label: str) -> list[tuple[float, float, float]]:
    if not isinstance(waypoints, (list, tuple)) or len(waypoints) < 2:
        raise ValueError(f"{label} must contain at least 2 waypoints")
    return [_coerce_point3d(wp, f"{label}[{i}]") for i, wp in enumerate(waypoints)]


def _nearest_distance(point: Sequence[float], other_samples: Sequence[Sequence[float]]) -> float:
    """Distance from point to the nearest point in other_samples."""
    best = float("inf")
    px, py, pz = float(point[0]), float(point[1]), float(point[2])
    for q in other_samples:
        dx = px - float(q[0])
        dy = py - float(q[1])
        dz = pz - float(q[2])
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d < best:
            best = d
            # Early exit: can't be "far from every point" if already very close.
            if best <= 1e-12:
                return 0.0
    return best


def _directed_max_min_distance(samples_a: Sequence[Sequence[float]], samples_b: Sequence[Sequence[float]]) -> float:
    """Directed separation: max_{p in A} min_{q in B} distance(p,q).

    This answers: "is there some point on A that is far from EVERY point on B?"
    The value is that farthest-nearest distance (a sampled Hausdorff direction).
    """
    worst = 0.0
    for p in samples_a:
        d = _nearest_distance(p, samples_b)
        if d > worst:
            worst = d
    return worst


def check_routes_distinct(
    waypoints_a: Sequence[Sequence[float]],
    waypoints_b: Sequence[Sequence[float]],
    *,
    sample_step_m: float = DISTINCTNESS_SAMPLE_STEP_M,
    min_separation_m: float = DISTINCTNESS_MIN_SEPARATION_M,
) -> dict[str, Any]:
    """Check whether two routes are distinct per assignment rule.

    Assignment rule:
    "Two routes are distinct if some point of one is at least 1.5 m away from every
    point of the other (checked in both directions, on points sampled every 0.02 m).
    A route that only wiggles around another does not count, so aim clearly above 1.5 m."

    Explicit interpretation (documented, preserved):
    - Sample actual route geometry (polylines) every 0.02 m.
    - Compute directed separation A->B = max_{p in A} min_{q in B} dist(p,q).
    - Compute directed separation B->A.
    - Routes are DISTINCT only if BOTH directions satisfy >= min_separation_m.
      (Mutual/both-direction check prevents a tiny wiggle/near-duplicate from counting
      as a genuinely distinct route.)
    """
    step = _validate_sample_step(sample_step_m)
    threshold = _validate_min_separation(min_separation_m)
    route_a = _validate_route_waypoints_for_sampling(waypoints_a, "route_a")
    route_b = _validate_route_waypoints_for_sampling(waypoints_b, "route_b")

    samples_a = sample_polyline_points(route_a, step_m=step)
    samples_b = sample_polyline_points(route_b, step_m=step)

    sep_a_to_b = _directed_max_min_distance(samples_a, samples_b)
    sep_b_to_a = _directed_max_min_distance(samples_b, samples_a)

    # Tiny epsilon only for float noise; threshold remains 1.5 m by default.
    distinct = (sep_a_to_b + 1e-9 >= threshold) and (sep_b_to_a + 1e-9 >= threshold)

    return {
        "distinct": distinct,
        "min_separation_m_required": threshold,
        "sample_step_m": step,
        "directed_separation_a_to_b_m": sep_a_to_b,
        "directed_separation_b_to_a_m": sep_b_to_a,
        "sample_count_a": len(samples_a),
        "sample_count_b": len(samples_b),
        "reason": (
            "Distinct: each route has some sampled point >= required separation from every sampled point of the other (both directions)."
            if distinct
            else "Not distinct: at least one direction lacks a sampled point >= required separation from every point of the other route."
        ),
    }


# -----------------------------
# Ranking (deterministic, assignment tie-break rules)
# -----------------------------

def _waypoint_sort_key(waypoints: Sequence[Sequence[float]]) -> tuple:
    """Lexicographic waypoint order for tie-breaking."""
    return tuple((float(p[0]), float(p[1]), float(p[2])) for p in waypoints)


def _is_primary_tie(a: float, b: float, eps_m: float = RANKING_PRIMARY_TIE_EPS_M) -> bool:
    """Assignment rule: primary values within 0.001 m are a tie."""
    return abs(float(a) - float(b)) <= eps_m + 1e-12


def _metric_value(route: dict[str, Any], key: str) -> float:
    value = route.get(key)
    if not _is_finite_number(value):
        raise ValueError(f"route {route.get('id', '?')!r} has invalid {key}: {value!r}")
    return float(value)


def _route_waypoints(route: dict[str, Any]) -> list[tuple[float, float, float]]:
    waypoints = route.get("waypoints")
    if not isinstance(waypoints, list) or len(waypoints) < 2:
        raise ValueError(f"route {route.get('id', '?')!r} has invalid waypoints")
    return [_coerce_point3d(wp, f"route[{route.get('id', '?')}].waypoints[{i}]") for i, wp in enumerate(waypoints)]


def rank_routes(
    routes: Sequence[dict[str, Any]],
    preference: str = "shortest",
) -> list[dict[str, Any]]:
    """Rank valid routes deterministically per assignment rules.

    Expected route dict fields (minimum): 'id', 'waypoints', 'length_m', 'min_clearance_m'.
    Returns a NEW list of route dicts with 'rank' set (1 = best) and sorted by rank.

    Assignment rules:
    - shortest: ascending length. clearance: descending min clearance.
    - Primary values within 0.001 m are a tie: then the other metric
      (more clearance for shortest, shorter length for clearance),
      then fewer waypoints, then lexicographic waypoint order.

    Deterministic grouping policy (important):
    - The 0.001 m primary-tie rule is pairwise by definition. Pairwise "within 0.001 m"
      can be non-transitive in theory (A~B, B~C, but A!~C). A naive global sort key or
      fixed rounding buckets can accidentally hide/reorder this.
    - We therefore rank by (1) grouping routes into primary-tie connected components
      using the pairwise rule (union of routes that are within 0.001 m of any route in
      the same group), then (2) ordering groups by their best primary metric for the
      preference, then (3) ordering routes inside each group by secondary metric,
      fewer waypoints, then lexicographic waypoint order.
    - This keeps pairwise-near routes from being separated by a bucket boundary and makes
      the outcome deterministic and documented. Limitation: if a true non-transitive
      chain appears, group-internal order falls back to secondary/tie-break rules rather
      than claiming a strict primary total order.
    """
    if preference not in ("shortest", "clearance"):
        raise ValueError("preference must be 'shortest' or 'clearance'")

    items = [dict(r) for r in routes]
    if not items:
        return []

    # Validate required fields early (deterministic errors).
    for r in items:
        _metric_value(r, "length_m")
        _metric_value(r, "min_clearance_m")
        _route_waypoints(r)

    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Build connected components by primary pairwise tie.
    for i in range(n):
        for j in range(i + 1, n):
            a_primary = _metric_value(items[i], "min_clearance_m" if preference == "clearance" else "length_m")
            b_primary = _metric_value(items[j], "min_clearance_m" if preference == "clearance" else "length_m")
            if _is_primary_tie(a_primary, b_primary):
                union(i, j)

    groups: dict[int, list[int]] = {}
    for idx in range(n):
        groups.setdefault(find(idx), []).append(idx)

    def primary_group_key(indices: list[int]) -> tuple[float, float, int]:
        # Order groups by best primary value for this preference.
        # Tie on that (rare/float) falls back to the other metric, then index for stability.
        if preference == "shortest":
            best_len = min(_metric_value(items[i], "length_m") for i in indices)
            best_clear = max(_metric_value(items[i], "min_clearance_m") for i in indices)
            return (best_len, -best_clear, min(indices))
        best_clear = max(_metric_value(items[i], "min_clearance_m") for i in indices)
        best_len = min(_metric_value(items[i], "length_m") for i in indices)
        return (-best_clear, best_len, min(indices))

    def within_group_key(idx: int) -> tuple:
        route = items[idx]
        length = _metric_value(route, "length_m")
        clearance = _metric_value(route, "min_clearance_m")
        wps = _route_waypoints(route)
        wp_key = _waypoint_sort_key(wps)
        if preference == "shortest":
            # Primary tie already established by grouping; use secondary then tie-breakers.
            return (-clearance, len(wps), wp_key, length)
        return (length, len(wps), wp_key, -clearance)

    ordered_indices: list[int] = []
    for _, indices in sorted(((primary_group_key(v), v) for v in groups.values()), key=lambda x: x[0]):
        ordered_indices.extend(sorted(indices, key=within_group_key))

    ranked: list[dict[str, Any]] = []
    for rank, idx in enumerate(ordered_indices, start=1):
        route = dict(items[idx])
        route["rank"] = rank
        ranked.append(route)
    return ranked
