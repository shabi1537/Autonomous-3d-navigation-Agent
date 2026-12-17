"""Persist navigation state and parse supported request updates.

Explicit altitude, distance, clearance, preference, and Case B/C obstacle
requests update only the corresponding fields. Other session values remain.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


# These fields make up the persisted navigation state.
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
    """Load session state, or return None if the file does not exist.

    Raise ValueError for invalid JSON or session structure.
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
    """Save session JSON, creating parent directories as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_initial_session_from_scene(scene: dict[str, Any]) -> dict[str, Any]:
    """Copy scene constraints and preference into the initial session state."""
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
    # Accept common spellings of the case name.
    token = case_token.strip().lower()
    token = token.replace(" ", "_")
    if not token.startswith("case_") and token in ("a", "b", "c"):
        token = f"case_{token}"
    if not token.endswith(".json"):
        token = f"{token}.json"
    return (scene_dir / token).resolve()


def parse_request_updates(request: str, scene_path: str | Path) -> dict[str, Any]:
    """Return only the constraint and preference changes named in the request.

    Case obstacle references are resolved relative to the scene file. The
    optional applied_case_file entry records the source for diagnostics.
    """
    updates: dict[str, Any] = {}
    text = request.strip().lower()

    # Accept phrases such as "limit altitude to 4 m" and "max altitude 4".
    m = re.search(r"(?:limit|set|max(?:imum)?)\s+altitude\s+(?:to\s+)?([0-9]+(?:\.[0-9]+)?)\s*m?", text)
    if m:
        updates["max_altitude"] = float(m.group(1))

    m = re.search(r"(?:limit|set|max(?:imum)?)\s+(?:travel\s+)?distance\s+(?:to\s+)?([0-9]+(?:\.[0-9]+)?)\s*m?", text)
    if m:
        updates["max_distance"] = float(m.group(1))

    m = re.search(r"(?:set|use)\s+(?:minimum\s+)?clearance\s+(?:to\s+)?([0-9]+(?:\.[0-9]+)?)\s*m?", text)
    if m:
        updates["clearance"] = float(m.group(1))

    if "greatest clearance" in text or "highest clearance" in text or "prefer clearance" in text:
        updates["preference"] = "clearance"
    elif "shortest" in text:
        updates["preference"] = "shortest"
    # Include the clearance phrasing used by the assignment follow-up.
    if "greatest clearance among" in text or "route with the greatest clearance" in text:
        updates["preference"] = "clearance"

    # Load Case B obstacles when the request names that case.
    if "case b" in text or "case_b" in text or "obstacles from case b" in text or "obstacles from case_b" in text:
        case_path = _resolve_case_file_path(scene_path, "case_b")
        if not case_path.exists():
            raise ValueError(f"Requested case file not found: {case_path}")
        case_data = json.loads(case_path.read_text(encoding="utf-8"))
        updates["obstacles"] = case_data.get("obstacles", [])
        updates["applied_case_file"] = str(case_path)
        # Altitude changes only when explicitly requested.

    # Apply the same obstacle lookup for Case C.
    if "case c" in text or "case_c" in text:
        case_path = _resolve_case_file_path(scene_path, "case_c")
        if not case_path.exists():
            raise ValueError(f"Requested case file not found: {case_path}")
        case_data = json.loads(case_path.read_text(encoding="utf-8"))
        updates["obstacles"] = case_data.get("obstacles", [])
        updates["applied_case_file"] = str(case_path)

    return updates


def apply_updates(base_state: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Return updated session state without mutating the input dictionary."""
    new_state = dict(base_state)
    for key, value in updates.items():
        if key == "applied_case_file":
            continue  # Diagnostic metadata is not part of the session state.
        new_state[key] = value
    return new_state
