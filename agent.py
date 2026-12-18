"""LLM-directed route planning with deterministic Python validation."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from geometry import EPS, distance, point_in_bounds, point_to_aabb_distance
from llm import LLMClientError, LLMResponse, OpenAICompatibleClient, get_llm_client
from session import apply_updates, build_initial_session_from_scene, load_session, parse_request_updates, save_session
from tools import (
    build_schema_rejected_route,
    check_routes_distinct,
    generate_route_candidates,
    rank_routes,
    round_metric,
    validate_route,
)

MAX_ATTEMPTS = 12
MAX_TOOL_FAILURE_RETRIES = 3
MAX_LLM_TURNS = 18
LOG_PATH = Path(__file__).resolve().parent / "logs" / "agent.jsonl"


def _log(event: dict[str, Any]) -> None:
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, default=str) + "\n")
    except OSError:
        pass


def _safe_log_arguments(tool_name: str, arguments: Any) -> dict[str, Any]:
    """Keep tool failure logs short and exclude unrelated model output."""
    if tool_name != "generate_route_candidates" or not isinstance(arguments, dict):
        return {}
    safe = {}
    for key in ("strategy_index", "max_candidates", "_raw", "_value"):
        if key not in arguments:
            continue
        value = arguments[key]
        if isinstance(value, str):
            safe[key] = value[:80]
        elif isinstance(value, float) and not math.isfinite(value):
            safe[key] = str(value)
        elif isinstance(value, (int, float, bool)) or value is None:
            safe[key] = value
        else:
            safe[key] = f"<{type(value).__name__}>"
    return safe


def load_scene(scene_path: str | Path) -> dict[str, Any]:
    scene = json.loads(Path(scene_path).read_text(encoding="utf-8"))
    if not isinstance(scene, dict):
        raise ValueError("Scene must be a JSON object")
    required = {"id", "bounds", "start", "goal", "max_altitude", "max_distance",
                "clearance", "obstacles", "preference"}
    missing = sorted(required - scene.keys())
    if missing:
        raise ValueError(f"Scene is missing required keys: {missing}")
    return scene


def _error(scene_id: str, request: str, code: str, message: str, attempts: int = 0) -> dict[str, Any]:
    return {
        "schema_version": "1.0", "scene_id": scene_id, "request": request,
        "status": "error", "preference": None, "constraints_applied": None,
        "routes": [], "recommended_route_id": None, "attempts": attempts,
        "max_attempts": MAX_ATTEMPTS, "error": {"code": code, "message": message},
        "explanation": message,
    }


def _tools() -> list[dict[str, Any]]:
    return [
        {"type": "function", "function": {
            "name": "generate_route_candidates",
            "description": "Explore a numbered deterministic route batch. Python validates every candidate and stores distinct valid routes. One completed call is one planning attempt.",
            "parameters": {"type": "object", "properties": {
                "strategy_index": {"type": "integer", "description": "Batch number 0 through 11. Choose an unused number."}
            }, "required": ["strategy_index"]}}},
        {"type": "function", "function": {
            "name": "finish",
            "description": "Request completion after three valid distinct routes or all 12 attempts.",
            "parameters": {"type": "object", "properties": {
                "explanation": {"type": "string"}
            }, "required": []}}},
    ]


def _proof(constraints: dict[str, Any]) -> tuple[str, str] | None:
    """Return a proof only for supported necessary conditions or a separating wall."""
    start, goal = constraints["start"], constraints["goal"]
    bounds = constraints["bounds"]
    for label, point in (("start", start), ("goal", goal)):
        if not point_in_bounds(point, bounds["min"], bounds["max"]):
            return "START_OR_GOAL_INVALID", f"{label} is outside the bounds."
        if point[2] > constraints["max_altitude"] + EPS:
            return "START_OR_GOAL_INVALID", f"{label} exceeds the altitude limit."
        for obstacle in constraints["obstacles"]:
            gap = point_to_aabb_distance(point, obstacle["min"], obstacle["max"])
            if gap < constraints["clearance"] - EPS or gap <= EPS:
                return "START_OR_GOAL_INVALID", f"{label} violates obstacle {obstacle.get('id', '?')}."
    if distance(start, goal) > constraints["max_distance"] + EPS:
        return "DISTANCE_LIMIT", "The straight-line distance exceeds the maximum route distance."
    low_z = bounds["min"][2]
    high_z = min(bounds["max"][2], constraints["max_altitude"])
    for obstacle in constraints["obstacles"]:
        lower_x = min(start[0], goal[0])
        upper_x = max(start[0], goal[0])
        if (lower_x < obstacle["min"][0] and obstacle["max"][0] < upper_x
                and obstacle["min"][1] <= bounds["min"][1]
                and obstacle["max"][1] >= bounds["max"][1]
                and obstacle["min"][2] <= low_z and obstacle["max"][2] >= high_z):
            return "WALL_SEPARATES_START_GOAL", f"Obstacle {obstacle.get('id', '?')} spans the entire allowed cross-section between start and goal."
    return None


def _result(scene_id: str, request: str, preference: str, applied: dict[str, Any],
            routes: list[dict[str, Any]], rejected: list[dict[str, Any]],
            attempts: int, proof: tuple[str, str] | None = None) -> dict[str, Any]:
    """Let Python rank validated routes and choose the schema status."""
    ranked = rank_routes(routes, preference)[:3]
    output_routes = []
    for route in ranked:
        output_routes.append({
            "id": route["id"], "rank": route["rank"], "waypoints": route["waypoints"],
            "length_m": round_metric(route["length_m"]),
            "min_clearance_m": round_metric(route["min_clearance_m"]),
            "validation": {"status": "valid", "checks": {
                "obstacle_clearance": True, "bounds": True, "altitude": True, "distance": True}},
        })
    count = len(output_routes)
    status = "ok" if count == 3 else "partial" if count else "infeasible" if proof else "not_found"
    recommendation = output_routes[0]["id"] if count else None
    if count:
        best = output_routes[0]
        explanation = (f"Recommended {recommendation} by {preference}: length {best['length_m']} m, "
                       f"minimum clearance {best['min_clearance_m']} m. Found {count} distinct valid route(s).")
    elif proof:
        explanation = proof[1]
    else:
        explanation = "No valid route found after 12 completed planning attempts; infeasibility is unproven."
    result = {
        "schema_version": "1.0", "scene_id": scene_id, "request": request,
        "status": status, "preference": preference, "constraints_applied": applied,
        "routes": output_routes, "recommended_route_id": recommendation,
        "attempts": attempts, "max_attempts": MAX_ATTEMPTS,
        "explanation": explanation,
    }
    if rejected:
        result["rejected_routes"] = rejected[:20]
    if status in ("partial", "not_found"):
        result["shortfall"] = {"kind": "budget_exhausted", "code": "SEARCH_BUDGET_EXHAUSTED",
                               "reason": "Twelve planning attempts completed without finding three distinct valid routes."}
    elif status == "infeasible":
        result["shortfall"] = {"kind": "proven", "code": proof[0], "reason": proof[1]}
    return result


def _assistant_message(response: LLMResponse, turn: int, openai_format: bool) -> tuple[dict[str, Any], list[str]]:
    """Keep the model's tool calls so each later tool reply can match its ID."""
    calls = []
    ids = []
    for index, call in enumerate(response.tool_calls):
        call_id = call.call_id or f"local_{turn}_{index}"
        ids.append(call_id)
        arguments = call.arguments
        if openai_format:
            arguments = json.dumps(arguments)
        calls.append({"id": call_id, "type": "function",
                      "function": {"name": call.name, "arguments": arguments}})
    return {"role": "assistant", "content": response.content or "", "tool_calls": calls}, ids


def solve(*, scene_path: str | Path, request: str, session_path: str | Path | None = None,
          llm_client: Any = None) -> dict[str, Any]:
    """Run one request. The LLM chooses tools; Python owns route safety and status."""
    scene = load_scene(scene_path)
    scene_id = str(scene["id"])
    try:
        state = load_session(session_path) if session_path else None
        if state is None:
            state = build_initial_session_from_scene(scene)
        state = apply_updates(state, parse_request_updates(request, scene_path))
        preference = state["preference"]
        if preference not in ("shortest", "clearance"):
            raise ValueError("preference must be shortest or clearance")
        constraints = {key: state[key] for key in
                       ("start", "goal", "bounds", "max_altitude", "max_distance", "clearance", "obstacles")}
    # Check the effective constraints before persisting the session.
        validate_route([constraints["start"], constraints["goal"]], constraints)
        applied = {key: constraints[key] for key in
                   ("start", "goal", "max_altitude", "max_distance", "clearance")}
        applied["obstacle_ids"] = [str(item.get("id", "")) for item in constraints["obstacles"]]
        if session_path:
            save_session(session_path, state)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return _error(scene_id, request, "MALFORMED_INPUT", str(exc))

    proof = _proof(constraints)
    if proof:
        _log({"event": "infeasibility_proof", "scene_id": scene_id, "reason": proof[1]})
        return _result(scene_id, request, preference, applied, [], [], 0, proof)

    try:
        client = llm_client if llm_client is not None else get_llm_client()
    except Exception as exc:
        return _error(scene_id, request, "LLM_FAILURE", f"LLM initialization failed: {exc}")

    messages = [
        {"role": "system", "content": (
            "Find 3 distinct valid routes using generate_route_candidates. Start with strategy_index 0; "
            "then use next_strategy_index from each tool result. Python validates the whole batch, "
            "computes metrics and ranks routes. Do not reply in text or call finish while attempts remain "
            "and fewer than 3 routes exist. Keep responses brief.")},
        {"role": "user", "content": json.dumps({
            "request": request, "scene_id": scene_id, "preference": preference,
            "constraints": constraints}, separators=(",", ":"))},
    ]
    routes: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    generated: dict[str, dict[str, Any]] = {}
    # A turn is one model response; an attempt is one generated and validated batch.
    # Invalid or repeated tool calls count as failures, not planning attempts.
    attempts = 0
    failures = 0
    used_calls: set[str] = set()
    used_strategies: set[int] = set()
    for turn in range(MAX_LLM_TURNS):
        start_time = time.perf_counter()
        try:
            response = client.chat(messages, tools=_tools())
            if not isinstance(response, LLMResponse) or response.kind not in ("final", "tool_calls"):
                raise LLMClientError("Malformed LLM response")
        except Exception as exc:
            _log({"event": "llm_error", "turn": turn, "error": str(exc), "attempts": attempts})
            return _error(scene_id, request, "LLM_FAILURE", str(exc), attempts)
        _log({"event": "llm_response", "turn": turn, "duration_s": round(time.perf_counter() - start_time, 3),
              "kind": response.kind, "tools": [call.name for call in response.tool_calls]})

        if response.kind == "final":
            if len(routes) >= 3 or attempts == MAX_ATTEMPTS:
                return _result(scene_id, request, preference, applied, routes, rejected, attempts)
            messages.append({"role": "assistant", "content": response.content or ""})
            next_strategy = next(index for index in range(MAX_ATTEMPTS) if index not in used_strategies)
            messages.append({"role": "user", "content": f"Continue: {len(routes)}/3 routes, {MAX_ATTEMPTS-attempts} attempts remain. Call generate_route_candidates with strategy_index={next_strategy}."})
            continue
        if not response.tool_calls:
            return _error(scene_id, request, "LLM_FAILURE", "LLM returned an empty tool-call response", attempts)

        assistant_message, ids = _assistant_message(response, turn, isinstance(client, OpenAICompatibleClient))
        messages.append(assistant_message)
        finish_requested = False
        for call, call_id in zip(response.tool_calls, ids):
            args = call.arguments
            try:
                if not isinstance(args, dict) or "_raw" in args or "_value" in args:
                    raise ValueError("Tool arguments must be a JSON object")
                if call.name not in ("generate_route_candidates", "validate_route", "finish"):
                    raise ValueError(f"Unknown tool: {call.name}")
                signature = json.dumps([call.name, args], sort_keys=True, default=str)
                if signature in used_calls and call.name != "finish":
                    raise ValueError("Repeated identical tool call")
                used_calls.add(signature)

                if call.name == "generate_route_candidates":
                    strategy = args.get("strategy_index")
                    count = args.get("max_candidates", 12)
                    if (not isinstance(strategy, int) or isinstance(strategy, bool)
                            or not 0 <= strategy < MAX_ATTEMPTS):
                        raise ValueError("strategy_index must be an integer from 0 to 11")
                    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 24:
                        raise ValueError("max_candidates must be an integer from 1 to 24")
                    if strategy in used_strategies:
                        raise ValueError("Strategy already used; choose a new strategy_index")
                    if attempts >= MAX_ATTEMPTS:
                        raise ValueError("Planning attempt limit reached")
                    candidates = generate_route_candidates(constraints, max_candidates=count, strategy_index=strategy)
                    summaries = {"generated": len(candidates), "valid": 0, "new_distinct": 0, "rejected": 0}
                    # Only Python-validated, distinct routes enter the final result.
                    for candidate in candidates:
                        candidate_key = json.dumps(candidate)
                        if candidate_key in generated:
                            continue
                        validation = validate_route(candidate, constraints)
                        generated[candidate_key] = validation
                        if validation["valid"]:
                            summaries["valid"] += 1
                            distinct = all(check_routes_distinct(candidate, old["waypoints"])["distinct"] for old in routes)
                            if distinct:
                                route = {"id": f"R{len(routes)+1}", "waypoints": candidate,
                                         "length_m": validation["length_m"],
                                         "min_clearance_m": validation["min_clearance_m"]}
                                routes.append(route)
                                summaries["new_distinct"] += 1
                        else:
                            summaries["rejected"] += 1
                            entry = build_schema_rejected_route(waypoints=candidate,
                                                               failed_checks=validation["failed_checks"])
                            if entry:
                                rejected.append(entry)
                    attempts += 1  # Count only completed generation and validation.
                    used_strategies.add(strategy)
                    answer = {**summaries, "attempts_used": attempts, "attempts_remaining": MAX_ATTEMPTS-attempts,
                              "routes": [{"id": route["id"], "length_m": round_metric(route["length_m"]),
                                          "min_clearance_m": round_metric(route["min_clearance_m"])}
                                         for route in routes[:3]]}
                    if attempts < MAX_ATTEMPTS:
                        answer["next_strategy_index"] = next(index for index in range(MAX_ATTEMPTS)
                                                                if index not in used_strategies)
                    _log({"event": "planning_attempt", "turn": turn, "strategy_index": strategy, **answer})
                elif call.name == "validate_route":
                    waypoints = args.get("waypoints")
                    if not isinstance(waypoints, list):
                        raise ValueError("waypoints must be a generated route list")
                    validation = generated.get(json.dumps(waypoints))
                    if validation is None:
                        raise ValueError("Route was not generated in this request")
                    answer = {"valid": validation["valid"], "failed_checks": validation["failed_checks"],
                              "length_m": round_metric(validation["length_m"]),
                              "min_clearance_m": round_metric(validation["min_clearance_m"])}
                    _log({"event": "validation_inspection", "turn": turn, "valid": answer["valid"]})
                else:
                    if len(routes) >= 3 or attempts == MAX_ATTEMPTS:
                        finish_requested = True
                        answer = {"ok": True}
                    else:
                        answer = {"ok": False, "reason": "Continue planning",
                                  "routes_found": len(routes), "attempts_remaining": MAX_ATTEMPTS-attempts}
                    _log({"event": "finish_request", "turn": turn, **answer})
            except Exception as exc:
                failures += 1
                answer = {"error": str(exc), "failed_tool_calls": failures,
                          "retries_remaining": max(0, MAX_TOOL_FAILURE_RETRIES-failures)}
                available = [index for index in range(MAX_ATTEMPTS) if index not in used_strategies]
                if available:
                    answer["next_strategy_index"] = available[0]
                _log({"event": "tool_failure", "turn": turn, "tool": call.name,
                      "arguments": _safe_log_arguments(call.name, args), **answer})
            messages.append({"role": "tool", "tool_call_id": call_id,
                             "content": json.dumps(answer, separators=(",", ":"))})
        # Reply to every tool call before evaluating whether planning can finish.
        if failures > MAX_TOOL_FAILURE_RETRIES:
            return _error(scene_id, request, "TOOL_FAILURE", "More than three failed tool calls", attempts)
        if len(routes) >= 3 or attempts == MAX_ATTEMPTS or finish_requested:
            return _result(scene_id, request, preference, applied, routes, rejected, attempts)
    return _error(scene_id, request, "LLM_FAILURE", "LLM turn limit reached before planning completed", attempts)
