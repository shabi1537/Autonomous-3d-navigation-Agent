"""
Deterministic tool functions for the navigation agent.

IMPORTANT (assignment rules):
- The LLM must never calculate route lengths, obstacle clearance, geometric validity,
  or ranking values. These are deterministic Python operations.
- Every route included as "valid" in final output must have passed validation here.
- Validation checks the ENTIRE segment (not only waypoints). Clearance uses the
  reliable segment-to-AABB minimum-distance function from geometry.py.

This module will grow in later steps (route generation, distinctness, ranking).
For Step 3 we implement validation + metric extraction only.
"""

from __future__ import annotations

from typing import Any, Sequence

from geometry import (
    EPS,
    distance,
    point_in_bounds,
    polyline_length,
    route_min_clearance_to_obstacles,
    segment_in_bounds,
    segment_max_altitude,
    segment_to_aabb_min_distance,
)


# The schema allows only these failed-check names.
ALLOWED_FAILED_CHECKS = ("obstacle_clearance", "bounds", "altitude", "distance")


def _is_close_point(a: Sequence[float], b: Sequence[float], tol: float = EPS) -> bool:
    """Return True if two 3D points are equal within tolerance."""
    return (
        abs(float(a[0]) - float(b[0])) <= tol
        and abs(float(a[1]) - float(b[1])) <= tol
        and abs(float(a[2]) - float(b[2])) <= tol
    )


def _normalize_obstacles(obstacles: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize obstacle dicts so geometry functions can read 'min' and 'max'."""
    normalized: list[dict[str, Any]] = []
    for obs in obstacles:
        if "min" not in obs or "max" not in obs:
            raise ValueError(f"Obstacle missing min/max: {obs!r}")
        normalized.append(
            {
                "id": obs.get("id", ""),
                "min": obs["min"],
                "max": obs["max"],
            }
        )
    return normalized


def round_metric(value: float, decimals: int = 3) -> float:
    """Round a metric for reporting (assignment examples use 3 decimals).

    Note: validation decisions use tolerances (EPS), not rounded display values.
    """
    return round(float(value), decimals)


def validate_route(
    waypoints: Sequence[Sequence[float]],
    constraints: dict[str, Any],
) -> dict[str, Any]:
    """Validate a candidate route against all assignment rules.

    Args:
        waypoints: Candidate route as [[x,y,z], ...].
        constraints: Effective constraints dict. Expected keys:
            - start, goal: [x,y,z]
            - bounds: {"min":[...], "max":[...]}
            - max_altitude: number
            - max_distance: number
            - clearance: number
            - obstacles: list of {"id", "min", "max"}

    Returns:
        A structured dict (deterministic) with:
            - valid: bool
            - failed_checks: list[str] (only schema-allowed names)
            - checks: dict with the 4 schema check booleans
            - length_m: float (raw computed value)
            - min_clearance_m: float (raw computed value)
            - issues: list[str] (human-readable internal details for logs/debug)

    This function NEVER asks an LLM. It is pure Python logic.
    """
    issues: list[str] = []
    failed: list[str] = []

    # --- Basic shape checks (internal safety) ---
    if not isinstance(waypoints, (list, tuple)) or len(waypoints) < 2:
        # Not enough points to form a route.
        return {
            "valid": False,
            "failed_checks": ["bounds"],  # closest schema-allowed bucket
            "checks": {
                "obstacle_clearance": False,
                "bounds": False,
                "altitude": False,
                "distance": False,
            },
            "length_m": 0.0,
            "min_clearance_m": 0.0,
            "issues": ["Route must contain at least 2 waypoints (start and goal)."],
        }

    if len(waypoints) > 30:
        # Assignment rule: at most 30 waypoints. No dedicated schema failed_check name,
        # so we report as bounds-like structural invalidity in logs; caller/agent should
        # avoid generating such routes.
        issues.append(f"Route has {len(waypoints)} waypoints; maximum allowed is 30.")

    # Validate each waypoint is a 3-number coordinate.
    coords: list[tuple[float, float, float]] = []
    for idx, wp in enumerate(waypoints):
        if not isinstance(wp, (list, tuple)) or len(wp) != 3:
            return {
                "valid": False,
                "failed_checks": ["bounds"],
                "checks": {
                    "obstacle_clearance": False,
                    "bounds": False,
                    "altitude": False,
                    "distance": False,
                },
                "length_m": 0.0,
                "min_clearance_m": 0.0,
                "issues": [f"Waypoint {idx} is not a 3D coordinate [x,y,z]: {wp!r}"],
            }
        try:
            coords.append((float(wp[0]), float(wp[1]), float(wp[2])))
        except (TypeError, ValueError) as exc:
            return {
                "valid": False,
                "failed_checks": ["bounds"],
                "checks": {
                    "obstacle_clearance": False,
                    "bounds": False,
                    "altitude": False,
                    "distance": False,
                },
                "length_m": 0.0,
                "min_clearance_m": 0.0,
                "issues": [f"Waypoint {idx} has non-numeric coordinate: {wp!r} ({exc})"],
            }

    # --- Read constraints ---
    start = constraints["start"]
    goal = constraints["goal"]
    bounds = constraints["bounds"]
    bounds_min = bounds["min"]
    bounds_max = bounds["max"]
    max_altitude = float(constraints["max_altitude"])
    max_distance = float(constraints["max_distance"])
    clearance = float(constraints["clearance"])
    obstacles = _normalize_obstacles(constraints.get("obstacles", []))

    # --- Endpoint rule (assignment: first=start, last=goal) ---
    # The schema's failed_checks enum has no "endpoints" code; endpoint errors are a
    # structural route error. We treat them as a bounds/start-goal validity issue and
    # report clearly in issues. The agent/generator must always set endpoints correctly.
    endpoint_ok = _is_close_point(coords[0], start) and _is_close_point(coords[-1], goal)
    if not endpoint_ok:
        issues.append(
            "Route endpoints do not match constraints start/goal "
            f"(first={coords[0]}, expected_start={tuple(start)}, "
            f"last={coords[-1]}, expected_goal={tuple(goal)})."
        )

    # --- Compute metrics (deterministic) ---
    length_m = polyline_length(coords)

    # If there are no obstacles, "distance to any obstacle box" is undefined.
    # Real assignment scenes have obstacles. For a general no-obstacle case we use +inf.
    min_clearance_m = route_min_clearance_to_obstacles(coords, obstacles)
    if min_clearance_m == float("inf"):
        # No obstacles present: there is no obstacle clearance violation possible.
        # Keep a finite JSON-safe number for reporting; 1e9 means "no obstacles".
        min_clearance_m = 1_000_000_000.0

    # --- Check 1: bounds (entire segment) ---
    bounds_ok = True
    for i, p in enumerate(coords):
        if not point_in_bounds(p, bounds_min, bounds_max, tol=EPS):
            bounds_ok = False
            issues.append(
                f"Waypoint {i} {p} is outside bounds min={tuple(bounds_min)} max={tuple(bounds_max)}."
            )
            break
    if bounds_ok:
        for i in range(len(coords) - 1):
            # Convex AABB: endpoint inclusion is sufficient for the whole straight segment,
            # but we keep the explicit segment check for clarity/defense.
            if not segment_in_bounds(coords[i], coords[i + 1], bounds_min, bounds_max, tol=EPS):
                bounds_ok = False
                issues.append(f"Segment {i}->{i+1} goes outside bounds.")
                break
    if not bounds_ok:
        failed.append("bounds")

    # --- Check 2: altitude (entire segment) ---
    # z varies linearly on a straight segment, so max over segment is max(endpoint z).
    altitude_ok = True
    for i in range(len(coords) - 1):
        seg_max_z = segment_max_altitude(coords[i], coords[i + 1])
        if seg_max_z > max_altitude + EPS:
            altitude_ok = False
            issues.append(
                f"Segment {i}->{i+1} exceeds max_altitude: max_z={seg_max_z:.6f} > {max_altitude:.6f}."
            )
            break
    if not altitude_ok:
        failed.append("altitude")

    # --- Check 3: obstacle clearance (entire segment, Euclidean distance to AABB) ---
    # Assignment: "at Euclidean distance >= clearance from every obstacle box;
    # total length ... Tolerance 1e-6 m: touching the clearance exactly is valid."
    obstacle_ok = True
    for i in range(len(coords) - 1):
        p0 = coords[i]
        p1 = coords[i + 1]
        for obs in obstacles:
            dmin = segment_to_aabb_min_distance(p0, p1, obs["min"], obs["max"])
            if dmin < clearance - EPS:
                obstacle_ok = False
                obs_id = obs.get("id", "?")
                issues.append(
                    f"Segment {i}->{i+1} violates obstacle clearance for obstacle '{obs_id}': "
                    f"min_distance={dmin:.6f} m < clearance={clearance:.6f} m."
                )
                # Keep scanning? No need; one failure is enough to reject.
                break
        if not obstacle_ok:
            break
    if not obstacle_ok:
        failed.append("obstacle_clearance")

    # --- Check 4: max distance ---
    distance_ok = length_m <= max_distance + EPS
    if not distance_ok:
        failed.append("distance")
        issues.append(
            f"Route length {length_m:.6f} m exceeds max_distance {max_distance:.6f} m."
        )

    # --- Structural route rules (endpoints / waypoint count) ---
    # These are assignment rules. They are not part of the 4 schema "checks" booleans,
    # but they still make the route invalid.
    structural_ok = endpoint_ok and (len(coords) <= 30)
    if len(coords) > 30:
        # already recorded in issues
        pass

    # The 4 schema checks are only true when that specific check passes.
    checks = {
        "obstacle_clearance": obstacle_ok,
        "bounds": bounds_ok,
        "altitude": altitude_ok,
        "distance": distance_ok,
    }

    # Final validity: all 4 checks pass AND structural rules pass.
    is_valid = all(checks.values()) and structural_ok

    # If structural endpoint issue exists, we must not claim "valid".
    # We also add "bounds" as failed check only if bounds were actually bad; endpoint mismatch
    # is handled as invalid with issue details (and the agent should never produce it).
    # For safety, if endpoint mismatch happened but no schema check failed, mark bounds=False
    # in returned checks? No, that would be misleading. Instead keep checks honest and rely on
    # is_valid=False + issues.
    if not endpoint_ok and "bounds" not in failed:
        # Keep checks as computed; route is still invalid via structural_ok.
        # We do not invent a schema failed_check.
        pass

    # Ensure failed checks are unique and only allowed names.
    failed_unique: list[str] = []
    for name in ALLOWED_FAILED_CHECKS:
        if name in failed:
            failed_unique.append(name)

    return {
        "valid": is_valid,
        "failed_checks": failed_unique,
        "checks": checks,
        "length_m": length_m,
        "min_clearance_m": min_clearance_m,
        "issues": issues,
    }
