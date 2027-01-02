"""Stdlib-only Python wrapper for the ``rastr`` command-line interface.

The wrapper shells out to the ``rastr`` binary and parses its deterministic
JSON output. It has no third-party dependencies and never raises a bare
exception on a failed CLI invocation: every failing command raises
``RuntimeError`` with the command, exit code, and stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Union

SCHEMA_KINDS = ("scene", "plan", "scopes", "all")


class RastrClient:
    """Thin subprocess client for the ``rastr`` CLI.

    Parameters
    ----------
    rastr_bin:
        Path or name of the ``rastr`` executable.
    timeout:
        Optional per-command timeout in seconds (``None`` disables the
        timeout). Defaults to 120 seconds.
    """

    def __init__(
        self,
        rastr_bin: str = "rastr",
        timeout: Optional[float] = 120.0,
    ) -> None:
        if not rastr_bin:
            raise ValueError("rastr_bin must be a non-empty string")
        self.rastr_bin = rastr_bin
        self.timeout = timeout

    def _run(self, args: Sequence[str]) -> str:
        command: List[str] = [self.rastr_bin] + [str(arg) for arg in args]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "rastr binary not found: {!r} (pass rastr_bin=...)".format(
                    self.rastr_bin
                )
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                "rastr command timed out after {}s: {}".format(
                    self.timeout, " ".join(command)
                )
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                "failed to execute rastr command {}: {}".format(
                    " ".join(command), exc
                )
            ) from exc
        if completed.returncode != 0:
            stderr = completed.stderr.strip()
            raise RuntimeError(
                "rastr failed with exit code {}: {}: {}".format(
                    completed.returncode, " ".join(command), stderr
                )
            )
        return completed.stdout

    def run_json(self, args: Sequence[str]) -> Dict[str, Any]:
        """Runs ``rastr <args>`` and parses stdout as a JSON object."""

        stdout = self._run(args)
        try:
            value = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "rastr produced invalid JSON for {}: {}".format(
                    " ".join(str(arg) for arg in args), exc
                )
            ) from exc
        if not isinstance(value, dict):
            raise RuntimeError(
                "rastr JSON output must be an object for {}; got {}".format(
                    " ".join(str(arg) for arg in args), type(value).__name__
                )
            )
        return value

    def schema(self, kind: str = "all") -> Dict[str, Any]:
        """Returns the JSON Schema document for ``kind``.

        ``kind`` must be one of ``scene``, ``plan``, ``scopes``, or ``all``.
        """

        if kind not in SCHEMA_KINDS:
            raise ValueError(
                "invalid schema kind {!r}; expected one of {}".format(
                    kind, ", ".join(SCHEMA_KINDS)
                )
            )
        return self.run_json(["schema", "--kind", kind])

    def scopes(
        self,
        input_path: Union[str, os.PathLike[str]],
        frame: Optional[int] = None,
        compact: bool = False,
    ) -> Dict[str, Any]:
        """Returns the color scopes JSON report for an image or IR frame."""

        args: List[str] = ["scopes", os.fspath(input_path)]
        if frame is not None:
            args.extend(["--frame", str(frame)])
        if compact:
            args.append("--compact")
        return self.run_json(args)

    def plan(self, scene_yaml_path: Union[str, os.PathLike[str]]) -> str:
        """Returns the deterministic plain-text ``--plan`` summary."""

        return self._run(["compile", os.fspath(scene_yaml_path), "--plan"])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rastr_client",
        description="Stdlib-only CLI wrapper for rastr schema/scopes/plan.",
    )
    parser.add_argument(
        "--rastr-bin",
        default="rastr",
        help="Path or name of the rastr executable (default: rastr).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-command timeout in seconds (default: 120).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    schema_parser = subparsers.add_parser("schema", help="Print a schema document.")
    schema_parser.add_argument(
        "--kind",
        choices=SCHEMA_KINDS,
        default="all",
        help="Schema kind to print (default: all).",
    )

    scopes_parser = subparsers.add_parser("scopes", help="Compute color scopes.")
    scopes_parser.add_argument("input_path", help="Image or IR input path.")
    scopes_parser.add_argument(
        "--frame", type=int, default=None, help="Zero-based frame index."
    )
    scopes_parser.add_argument(
        "--compact", action="store_true", help="Emit compact single-line JSON."
    )

    plan_parser = subparsers.add_parser("plan", help="Print a scene plan summary.")
    plan_parser.add_argument("scene_yaml_path", help="Scene YAML path.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    parsed = parser.parse_args(argv)
    client = RastrClient(rastr_bin=parsed.rastr_bin, timeout=parsed.timeout)
    try:
        if parsed.command == "schema":
            payload = client.schema(kind=parsed.kind)
            print(json.dumps(payload, indent=2, sort_keys=True))
        elif parsed.command == "scopes":
            payload = client.scopes(
                parsed.input_path, frame=parsed.frame, compact=parsed.compact
            )
            print(json.dumps(payload, indent=2, sort_keys=True))
        elif parsed.command == "plan":
            sys.stdout.write(client.plan(parsed.scene_yaml_path))
        else:
            parser.error("unknown command")
            return 2
    except (RuntimeError, ValueError) as error:
        sys.stderr.write("rastr_client: error: {}\n".format(error))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
