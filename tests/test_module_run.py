"""`python -m wikivectors` runs the CLI, for when pip's Scripts folder is not on PATH."""

import os
import subprocess
import sys
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def run(*args, **env):
    e = dict(os.environ, PYTHONPATH=SRC, PYTHONIOENCODING="utf-8", **env)
    e.pop("WIKIVECTORS_KEY", None)
    return subprocess.run([sys.executable, "-m", "wikivectors", *args], capture_output=True,
                          text=True, encoding="utf-8", env=e, timeout=60)


class ModuleRunTest(unittest.TestCase):
    def test_version(self):
        import wikivectors
        r = run("--version")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(wikivectors.__version__, r.stdout + r.stderr)

    def test_help_names_the_command_not_main_py(self):
        r = run("--help")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("wikivectors", r.stdout)
        self.assertNotIn("__main__", r.stdout)

    def test_exit_code_passes_through(self):
        r = run("search", "Tokyo", WIKIVECTORS_BASE_URL="http://127.0.0.1:59999")
        self.assertEqual(r.returncode, 1)
        self.assertIn("Could not connect", r.stderr)


if __name__ == "__main__":
    unittest.main()
