"""
CLI entry point for the VAVETEK Autonomous 3D Navigation AI Agent.

Required command shape (from assignment):
    python run.py --scene datasets/case_a.json --request "..." --out result.json [--session session.json]

Rules we must respect from the start:
- Exit code 0 whenever a result file was written (including infeasible/error results).
- The result JSON must follow schema/result.schema.json.
- --session keeps state between calls (implemented in a later step).

This file is intentionally small right now (Step 1 scaffolding). It only proves the
CLI works and writes a schema-compliant placeholder error result. Real agent logic
will be added in later steps.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "1.0"
MAX_ATTEMPTS = 12


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments.

    argparse is Python's built-in CLI parser (similar to Node's `process.argv`
    parsing libraries like yargs/commander, but built into Python).
    """
    parser = argparse.ArgumentParser(
        description="Autonomous 3D Navigation AI Agent (VAVETEK assignment)"
    )
    parser.add_argument("--scene", required=True, help="Path to scene JSON file")
    parser.add_argument("--request", required=True, help="Natural-language request")
    parser.add_argument("--out", required=True, help="Path to output result JSON file")
    parser.add_argument(
        "--session",
        required=False,
        help="Optional session JSON file for keeping constraints across calls",
    )
    return parser.parse_args(argv)


def load_scene(scene_path: Path) -> dict[str, Any]:
    """Load and minimally validate the scene JSON.

    We keep this small for now. Full validation and error handling will be
    improved as the project grows.
    """
    # Path.read_text() reads a file as text (like fs.readFileSync in Node.js).
    raw = scene_path.read_text(encoding="utf-8")
    data = json.loads(raw)  # json.loads parses a JSON string into Python dict/list.

    # Minimal shape checks so we can report a clear malformed-input error later.
    required_keys = {
        "id",
        "bounds",
        "start",
        "goal",
        "max_altitude",
        "max_distance",
        "clearance",
        "obstacles",
        "preference",
    }
    missing = sorted(required_keys - set(data.keys()))
    if missing:
        raise ValueError(f"Scene is missing required keys: {missing}")

    return data


def build_error_result(
    *,
    scene_id: str,
    request: str,
    preference: str | None,
    error_code: str,
    message: str,
    attempts: int = 0,
) -> dict[str, Any]:
    """Build a schema-compliant result object for status='error'.

    We follow schema/result.schema.json:
    - status is "error"
    - error object is required
    - routes must be empty
    - recommended_route_id must be null
    - constraints_applied may be null (only when status is error)
    - attempts is integer 0..12, max_attempts is 12
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "scene_id": scene_id,
        "request": request,
        "status": "error",
        "preference": preference,
        "constraints_applied": None,
        "routes": [],
        "recommended_route_id": None,
        "attempts": attempts,
        "max_attempts": MAX_ATTEMPTS,
        "error": {
            "code": error_code,
            "message": message,
        },
        "explanation": message,
    }


def write_result(out_path: Path, result: dict[str, Any]) -> None:
    """Write result JSON to disk, creating parent folders if needed.

    indent=2 makes it readable (pretty-printed). ensure_ascii=False keeps unicode
    readable if it appears.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str]) -> int:
    """Program entry point. Returns process exit code (like process.exitCode)."""
    args = parse_args(argv)

    scene_path = Path(args.scene)
    out_path = Path(args.out)
    request_text = args.request

    # Default values in case scene loading fails before we know scene details.
    scene_id = "unknown"
    preference: str | None = None

    try:
        scene = load_scene(scene_path)
        scene_id = str(scene.get("id", "unknown"))
        pref = scene.get("preference")
        # preference in schema can be "shortest", "clearance", or null.
        if pref in ("shortest", "clearance", None):
            preference = pref
        else:
            preference = None

        # Placeholder for Step 1: we have not implemented the agent yet.
        # We still write a valid result file so the CLI contract is testable now.
        result = build_error_result(
            scene_id=scene_id,
            request=request_text,
            preference=preference,
            error_code="OTHER",
            message=(
                "CLI scaffolding is working, but the navigation agent is not implemented yet. "
                "This placeholder result confirms argument parsing, scene loading, and result writing."
            ),
            attempts=0,
        )
        write_result(out_path, result)
        print(f"Wrote result: {out_path}")
        print(f"Status: {result['status']} (placeholder)")
        return 0

    except FileNotFoundError as exc:
        # Missing scene file: report as malformed/missing input from the CLI perspective.
        result = build_error_result(
            scene_id=scene_id,
            request=request_text,
            preference=preference,
            error_code="MALFORMED_INPUT",
            message=f"Input file not found: {exc.filename}",
            attempts=0,
        )
        write_result(out_path, result)
        print(f"Wrote error result: {out_path}")
        return 0

    except (json.JSONDecodeError, ValueError, OSError) as exc:
        # Invalid JSON / missing keys / unreadable file -> malformed input.
        result = build_error_result(
            scene_id=scene_id,
            request=request_text,
            preference=preference,
            error_code="MALFORMED_INPUT",
            message=f"Malformed or unreadable scene input: {exc}",
            attempts=0,
        )
        write_result(out_path, result)
        print(f"Wrote error result: {out_path}")
        return 0

    except Exception as exc:  # noqa: BLE001 - top-level safety net for CLI
        # Last-resort safety net: still try to write a result file (exit code 0 rule).
        result = build_error_result(
            scene_id=scene_id,
            request=request_text,
            preference=preference,
            error_code="OTHER",
            message=f"Unexpected error: {exc}",
            attempts=0,
        )
        try:
            write_result(out_path, result)
            print(f"Wrote error result: {out_path}")
        except Exception:
            # If we cannot even write the file, we cannot satisfy the "result written" rule.
            print(f"Fatal: could not write result file: {exc}", file=sys.stderr)
            return 1
        return 0


if __name__ == "__main__":
    # This is the Python equivalent of a "main" entry guard.
    # In Node.js you'd check `require.main === module` (CommonJS) or run directly in ESM.
    raise SystemExit(main(sys.argv[1:]))
