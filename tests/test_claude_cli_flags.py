# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The claude_cli proposer channel runs with a tool allowlist, never with permissions skipped.

The session reads its context and edits only context/harness/, the folder `harvest` copies out.
"""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness2.core import proposer
from harness2.core.proposer import Proposer, claude_cli_argv
from harness2.core.spec import ChannelSpec


class ClaudeCliFlagsTest(unittest.TestCase):
    def test_the_command_has_an_allowlist_and_no_skip(self) -> None:
        cmd = claude_cli_argv("claude", "high")

        self.assertNotIn("--dangerously-skip-permissions", cmd)
        self.assertEqual(cmd[cmd.index("--permission-mode") + 1], "dontAsk")
        self.assertEqual(cmd[cmd.index("--tools") + 1], "Read,Grep,Glob,Edit,Write")
        allowed = cmd[cmd.index("--allowedTools") + 1].split(",")
        self.assertIn("Edit(./context/harness/**)", allowed)
        self.assertTrue(all("(" in tool for tool in allowed), "every allowed tool names the paths it may reach")
        self.assertNotIn("Bash", allowed)
        self.assertFalse(any(tool.startswith(("Web", "mcp__")) for tool in allowed))
        for flag in ("--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands"):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[cmd.index("--setting-sources") + 1], "project")

    def test_a_forbidden_flag_is_refused(self) -> None:
        with patch.object(proposer, "CLAUDE_FIXED_FLAGS", (*proposer.CLAUDE_FIXED_FLAGS, "--add-dir")):
            with self.assertRaisesRegex(ValueError, "--add-dir"):
                claude_cli_argv("claude", "high")

    def test_the_session_is_started_with_that_command(self) -> None:
        seen: list[list[str]] = []

        def run(cmd, **kwargs):
            seen.append(cmd)
            reply = {"type": "result", "subtype": "success", "result": "done", "total_cost_usd": 0.1}
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(reply), stderr="")

        prop = Proposer.__new__(Proposer)
        prop.spec = ChannelSpec("claude_cli", "claude-opus-5-5", effort="medium")
        with tempfile.TemporaryDirectory() as cwd, patch.object(subprocess, "run", run), patch.object(Proposer, "env", lambda self: {}):
            text, cost, err = prop._claude_cli(Path(cwd), "mission", "", 60)

        self.assertEqual((text, cost, err), ("done", 0.1, ""))
        self.assertEqual(seen[0][1:], claude_cli_argv("claude", "medium")[1:])


if __name__ == "__main__":
    unittest.main()
