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

"""claude_project is a known install mode, and the substrates that do not install it refuse it.

The mode stages a tree onto the .claude/ folder of a git worktree of the task's repository; the
substrate that does so is not part of this change, so OpenCode and Codex must not take it.
"""

import tempfile
import unittest
from pathlib import Path

from harness2.core.spec import INSTALL_MODES, BenchPrompts, BenchSpec, ChannelSpec
from harness2.substrate.codex import CodexSubstrate
from harness2.substrate.opencode import OpencodeSubstrate


def spec(mode: str, root: Path) -> BenchSpec:
    channel = ChannelSpec("claude_cli", "claude-opus-5-5")
    return BenchSpec(
        name="stage-8",
        runs_root=root,
        install_mode=mode,
        prompts=BenchPrompts(work="write manual test cases for an approved checklist"),
        channels={"proposer": channel, "selector": channel},
    )


class InstallModeTest(unittest.TestCase):
    def test_claude_project_is_a_known_mode(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            self.assertIn("claude_project", INSTALL_MODES)
            self.assertEqual(spec("claude_project", Path(root)).install_mode, "claude_project")

    def test_an_unknown_mode_is_still_refused(self) -> None:
        with tempfile.TemporaryDirectory() as root, self.assertRaisesRegex(ValueError, "unknown install_mode"):
            spec("claude_user", Path(root))

    def test_opencode_and_codex_refuse_claude_project(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            for substrate, said in ((OpencodeSubstrate(), "not an opencode mode"), (CodexSubstrate(), "not the codex mode")):
                with self.subTest(substrate=type(substrate).__name__), self.assertRaisesRegex(ValueError, said):
                    substrate.materialise(Path(root), spec("claude_project", Path(root)), {})


if __name__ == "__main__":
    unittest.main()
