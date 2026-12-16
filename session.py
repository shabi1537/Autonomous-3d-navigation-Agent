"""
Session state persistence and deterministic request parsing for the navigation agent.

Responsibilities:
- Load/save session JSON (preserves constraints across CLI calls via --session).
- Deterministic parsing of explicit request phrases (hybrid approach):
  - "limit altitude to X m", "max altitude X m"
  - "max distance to X m", "limit distance to X m"
  - "clearance to X m", "minimum clearance X m"
  - "greatest clearance" / "highest clearance" => preference clearance
  - "shortest" => preference shortest
  - "use case B obstacles..." / "case b obstacles..." => load obstacles (and sometimes
    altitude change) from datasets/case_b.json relative to the scene file's directory.
- Only apply changes explicitly requested; everything else remains unchanged.

This module does NOT call the LLM. It provides deterministic updates to merge into
the current effective constraints/state.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


# Session file stores the effective constraints/state.
SESSION_KEYS = (
    "scene_id",
    "bounds",
    "start",
    "goal",
    "max_altitude",
    "max_distance",
    "clearance",
    "obstacles",
    "preference",
)


def load_session(path: str | Path) -> dict[str, Any] | None:
    """Load a session JSON file.

    Returns None if the file does not exist.
    Raises ValueError if the file exists but is invalid JSON/structure.
    """
    p = Path(path)
    if not p.exists():
        return None
    try:
        raw = p.read_text(encoding="utf-8")
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Session file is not valid JSON: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Could not read session file: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Session file must be a JSON object")
    return data


def save_session(path: str | Path, state: dict[str, Any]) -> None:
    """Save session JSON to disk (creates parent folders if needed)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_initial_session_from_scene(scene: dict[str, Any]) -> dict[str, Any]:
    """Create initial session state from a loaded scene dict."""
    return {
        "scene_id": scene.get("id"),
        "bounds": scene["bounds"],
        "start": scene["start"],
        "goal": scene["goal"],
        "max_altitude": float(scene["max_altitude"]),
        "max_distance": float(scene["max_distance"]),
        "clearance": float(scene["clearance"]),
        "obstacles": scene.get("obstacles", []),
        "preference": scene.get("preference", "shortest"),
    }


def _resolve_case_file_path(scene_path: str | Path, case_token: str) -> Path:
    """Resolve a case file like 'case_b.json' relative to the scene file directory."""
    scene_dir = Path(scene_path).resolve().parent
    # Normalize token: allow "case_b", "case B", "case_b.json", "b" (loose).
    token = case_token.strip().lower()
    token = token.replace(" ", "_")
    if not token.startswith("case_") and token in ("a", "b", "c"):
        token = f"case_{token}"
    if not token.endswith(".json"):
        token = f"{token}.json"
    return (scene_dir / token).resolve()


def parse_request_updates(request: str, scene_path: str | Path) -> dict[str, Any]:
    """Parse explicit constraint/preference updates from a natural-language request.

    Returns a dict of updates to apply (only keys present are changes):
    - "max_altitude": float
    - "max_distance": float
    - "clearance": float
    - "preference": "shortest" | "clearance"
    - "obstacles": list (loaded from a case file)
    - "applied_case_file": str (for logging/debug)
    """
    updates: dict[str, Any] = {}
    text = request.strip().lower()

    # --- Altitude ---
    # e.g. "limit altitude to 4 m", "limit altitude to 4m", "max altitude 4"
    m = re.search(r"(?:limit|set|max(?:imum)?)\s+altitude\s+(?:to\s+)?([0-9]+(?:\.[0-9]+)?)\s*m?", text)
    if m:
        updates["max_altitude"] = float(m.group(1))

    # --- Max distance ---
    m = re.search(r"(?:limit|set|max(?:imum)?)\s+(?:travel\s+)?distance\s+(?:to\s+)?([0-9]+(?:\.[0-9]+)?)\s*m?", text)
    if m:
        updates["max_distance"] = float(m.group(1))

    # --- Clearance ---
    m = re.search(r"(?:set|use)\s+(?:minimum\s+)?clearance\s+(?:to\s+)?([0-9]+(?:\.[0-9]+)?)\s*m?", text)
    if m:
        updates["clearance"] = float(m.group(1))

    # --- Preference ---
    if "greatest clearance" in text or "highest clearance" in text or "prefer clearance" in text:
        updates["preference"] = "clearance"
    elif "shortest" in text:
        updates["preference"] = "shortest"
    # Special case from assignment: "find the route with the greatest clearance ..."
    if "greatest clearance among" in text or "route with the greatest clearance" in text:
        updates["preference"] = "clearance"

    # --- Case B/obstacles changes ---
    # "Use case B obstacles..." or "case b obstacles..." or "use obstacles from case_b.json"
    if "case b" in text or "case_b" in text or "obstacles from case b" in text or "obstacles from case_b" in text:
        case_path = _resolve_case_file_path(scene_path, "case_b")
        if not case_path.exists():
            raise ValueError(f"Requested case file not found: {case_path}")
        case_data = json.loads(case_path.read_text(encoding="utf-8"))
        updates["obstacles"] = case_data.get("obstacles", [])
        updates["applied_case_file"] = str(case_path)
        # If the request also says "limit altitude to 4 m" in the same sentence, we already
        # parsed it above; otherwise, do not change altitude here.

    # "Use case C obstacles..." (generalized, if mentioned)
    if "case c" in text or "case_c" in text:
        case_path = _resolve_case_file_path(scene_path, "case_c")
        if not case_path.exists():
            raise ValueError(f"Requested case file not found: {case_path}")
        case_data = json.loads(case_path.read_text(encoding="utf-8"))
        updates["obstacles"] = case_data.get("obstacles", [])
        updates["applied_case_file"] = str(case_path)

    return updates


def apply_updates(base_state: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Apply parsed updates to a base session state. Returns a NEW dict (does not mutate base)."""
    new_state = dict(base_state)
    for key, value in updates.items():
        if key == "applied_case_file":
            continue  # debug/log only
        new_state[key] = value
    return new_state
