"""Unit tests for the stdlib-only ``rastr_client`` Python binding."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rastr_client import RastrClient

CLIENT_SCRIPT = Path(__file__).with_name("rastr_client.py")

FAKE_RASTR = """\
#!{python}
import json
import sys

args = sys.argv[1:]
if not args:
    sys.stderr.write("missing command\\n")
    sys.exit(2)
command = args[0]
if command == "schema":
    kind = "all"
    if "--kind" in args:
        index = args.index("--kind")
        if index + 1 >= len(args):
            sys.stderr.write("missing --kind value\\n")
            sys.exit(2)
        kind = args[index + 1]
    if kind == "bogus":
        sys.stderr.write("unknown schema kind: bogus\\n")
        sys.exit(2)
    print(json.dumps({{"kind": kind, "args": args}}, sort_keys=True))
elif command == "scopes":
    if len(args) < 2:
        sys.stderr.write("missing input\\n")
        sys.exit(2)
    path = args[1]
    frame = None
    if "--frame" in args:
        frame = int(args[args.index("--frame") + 1])
    compact = "--compact" in args
    if path == "fail":
        sys.stderr.write("failed to decode input\\n")
        sys.exit(3)
    if path == "bad-json":
        print("not json")
        sys.exit(0)
    if path == "array-json":
        print("[1, 2, 3]")
        sys.exit(0)
    print(
        json.dumps(
            {{
                "path": path,
                "frame": frame,
                "compact": compact,
                "args": args,
            }},
            sort_keys=True,
        )
    )
elif command == "compile":
    if len(args) >= 2 and args[1] == "missing.yaml":
        sys.stderr.write("failed to read missing.yaml\\n")
        sys.exit(1)
    sys.stdout.write("canvas 2x2\\nfps 30/1\\nframes 1\\nbackground #000000\\n")
else:
    sys.stderr.write("unknown command\\n")
    sys.exit(2)
"""


class RastrClientTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tempdir.cleanup)
        self.fake_rastr = Path(self._tempdir.name) / "rastr"
        script = FAKE_RASTR.format(python=sys.executable)
        self.fake_rastr.write_text(script, encoding="utf-8")
        self.fake_rastr.chmod(
            self.fake_rastr.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )
        self.client = RastrClient(rastr_bin=str(self.fake_rastr), timeout=30.0)

    def test_schema_defaults_to_all(self) -> None:
        result = self.client.schema()
        self.assertEqual(result["kind"], "all")
        self.assertEqual(result["args"], ["schema", "--kind", "all"])

    def test_schema_accepts_each_kind(self) -> None:
        for kind in ("scene", "plan", "scopes", "all"):
            result = self.client.schema(kind)
            self.assertEqual(result["kind"], kind)
            self.assertEqual(result["args"], ["schema", "--kind", kind])

    def test_schema_rejects_invalid_kind_client_side(self) -> None:
        with self.assertRaises(ValueError):
            self.client.schema("bogus")

    def test_scopes_defaults(self) -> None:
        result = self.client.scopes("frame.ppm")
        self.assertEqual(result["path"], "frame.ppm")
        self.assertIsNone(result["frame"])
        self.assertFalse(result["compact"])
        self.assertEqual(result["args"], ["scopes", "frame.ppm"])

    def test_scopes_passes_frame_and_compact(self) -> None:
        result = self.client.scopes("frame.ppm", frame=2, compact=True)
        self.assertEqual(result["frame"], 2)
        self.assertTrue(result["compact"])
        self.assertEqual(
            result["args"], ["scopes", "frame.ppm", "--frame", "2", "--compact"]
        )

    def test_scopes_accepts_pathlike(self) -> None:
        result = self.client.scopes(Path("dir/frame.rseq"), frame=0)
        self.assertEqual(result["path"], "dir/frame.rseq")
        self.assertEqual(result["frame"], 0)

    def test_plan_returns_plain_text(self) -> None:
        result = self.client.plan("scene.yaml")
        self.assertEqual(
            result,
            "canvas 2x2\nfps 30/1\nframes 1\nbackground #000000\n",
        )

    def test_run_json_returns_object(self) -> None:
        result = self.client.run_json(["schema", "--kind", "plan"])
        self.assertIsInstance(result, dict)
        self.assertEqual(result["kind"], "plan")

    def test_non_zero_exit_raises_runtime_error_with_stderr(self) -> None:
        with self.assertRaises(RuntimeError) as context:
            self.client.scopes("fail")
        message = str(context.exception)
        self.assertIn("exit code 3", message)
        self.assertIn("failed to decode input", message)

    def test_plan_non_zero_exit_raises_runtime_error(self) -> None:
        with self.assertRaises(RuntimeError) as context:
            self.client.plan("missing.yaml")
        self.assertIn("exit code 1", str(context.exception))

    def test_unknown_subcommand_raises_runtime_error(self) -> None:
        with self.assertRaises(RuntimeError) as context:
            self.client.run_json(["nope"])
        self.assertIn("exit code 2", str(context.exception))

    def test_invalid_json_raises_runtime_error(self) -> None:
        with self.assertRaises(RuntimeError) as context:
            self.client.scopes("bad-json")
        self.assertIn("invalid JSON", str(context.exception))

    def test_non_object_json_raises_runtime_error(self) -> None:
        with self.assertRaises(RuntimeError) as context:
            self.client.scopes("array-json")
        self.assertIn("must be an object", str(context.exception))

    def test_missing_binary_raises_runtime_error(self) -> None:
        missing = os.path.join(self._tempdir.name, "does-not-exist")
        client = RastrClient(rastr_bin=missing, timeout=5.0)
        with self.assertRaises(RuntimeError) as context:
            client.schema()
        self.assertIn("not found", str(context.exception))

    def test_empty_binary_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RastrClient(rastr_bin="")

    def _run_client_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(CLIENT_SCRIPT),
                "--rastr-bin",
                str(self.fake_rastr),
                *args,
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cli_schema(self) -> None:
        completed = self._run_client_cli("schema", "--kind", "plan")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["kind"], "plan")

    def test_cli_scopes(self) -> None:
        completed = self._run_client_cli(
            "scopes", "frame.ppm", "--frame", "1", "--compact"
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["path"], "frame.ppm")
        self.assertEqual(payload["frame"], 1)
        self.assertTrue(payload["compact"])

    def test_cli_plan(self) -> None:
        completed = self._run_client_cli("plan", "scene.yaml")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            completed.stdout,
            "canvas 2x2\nfps 30/1\nframes 1\nbackground #000000\n",
        )

    def test_cli_error_returns_non_zero(self) -> None:
        completed = self._run_client_cli("scopes", "fail")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("rastr_client: error:", completed.stderr)


if __name__ == "__main__":
    unittest.main()
