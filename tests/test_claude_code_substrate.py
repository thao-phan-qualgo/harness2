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

"""ClaudeCodeSubstrate, offline: staging a tree, installing it into a project, reading a run."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness2.core import tree as HT
from harness2.core.spec import BenchPrompts, BenchSpec, ChannelSpec
from harness2.substrate import Substrate
from harness2.substrate.base import Install
from harness2.substrate.claude_code import CLAUDE_SURFACE, ClaudeCodeSubstrate, render_stream

FRONTMATTER = "---\nname: designer\ntools: Read, Grep, Glob\nskills: [write-cases]\n---\n"
SKILL = "---\nname: write-cases\ndescription: write one case per approved line\n---\nSteps.\n"


def spec(root: Path, mode: str = "claude_project") -> BenchSpec:
    channel = ChannelSpec("claude_cli", "claude-opus-5-5")
    prompts = BenchPrompts(work="write manual test cases for an approved checklist")
    return BenchSpec("cases", root, mode, prompts, {"proposer": channel, "selector": channel})


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    return root


class ClaudeCodeSubstrateTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tree = write(self.root / "tree", {
            "AGENT.md": "Write one case per line. Use the `write-cases` skill.\n",
            "RULES.md": "- Cite the scope item.\n",
            "skills/write-cases/SKILL.md": SKILL,
        })
        self.project = write(self.root / "project", {
            ".claude/agents/designer.md": FRONTMATTER + "The old body.\n",
            ".claude/skills/write-cases/SKILL.md": "old skill\n",
            ".claude/settings.json": '{"hooks": {}}\n',
        })
        self.substrate = ClaudeCodeSubstrate()

    def test_it_is_a_substrate_whose_surface_validates_the_tree(self) -> None:
        self.assertIsInstance(self.substrate, Substrate)
        census = HT.validate(CLAUDE_SURFACE, HT.read_tree(CLAUDE_SURFACE, self.tree), allow_subagents=False)
        self.assertEqual(census["always_on_chars"] > 0, True)

    def test_install_keeps_the_project_frontmatter_and_touches_nothing_else(self) -> None:
        install = self.substrate.materialise(self.tree, spec(self.root), {"agent": "designer", "rules_file": "pilot.md"})
        written = self.substrate.install_into(install, self.project)

        claude = self.project / ".claude"
        self.assertEqual(sorted(written), [".claude/agents/designer.md", ".claude/rules/pilot.md", ".claude/skills/write-cases/SKILL.md"])
        self.assertEqual((claude / "agents/designer.md").read_text(), FRONTMATTER + "Write one case per line. Use the `write-cases` skill.\n")
        self.assertEqual((claude / "rules/pilot.md").read_text(), "- Cite the scope item.\n")
        self.assertEqual((claude / "settings.json").read_text(), '{"hooks": {}}\n')
        self.assertEqual(install.extras["install_mode"], "claude_project")

    def test_a_skill_the_project_does_not_have_is_refused(self) -> None:
        write(self.tree, {"skills/new-skill/SKILL.md": SKILL.replace("write-cases", "new-skill")})
        install = self.substrate.materialise(self.tree, spec(self.root), {"agent": "designer"})
        with self.assertRaisesRegex(ValueError, "'new-skill' is not one the project has"):
            self.substrate.install_into(install, self.project)

    def test_what_the_mode_does_not_install_is_refused(self) -> None:
        cases = {
            "frontmatter": ({"AGENT.md": FRONTMATTER + "body"}, {"agent": "designer"}, "body only"),
            "script": ({"scripts/run.py": "print(1)\n"}, {"agent": "designer"}, "remove \\['scripts/run.py'\\]"),
            "subagent": ({"sub_agents/helper/AGENT.md": "---\ndescription: x\n---\n"}, {"agent": "designer"}, "sub_agents/helper"),
            "no agent": ({}, {}, "must name the project agent"),
            "rules path": ({}, {"agent": "designer", "rules_file": "../x.md"}, "bare <name>.md"),
        }
        for label, (extra, ctx, said) in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as other:
                tree = write(Path(other), {"AGENT.md": "body\n", "RULES.md": "", **extra})
                with self.assertRaisesRegex(ValueError, said):
                    self.substrate.materialise(tree, spec(self.root), ctx)
        with self.assertRaisesRegex(ValueError, "not the Claude Code mode"):
            self.substrate.materialise(self.tree, spec(self.root, "codex_root"), {"agent": "designer"})

    def test_a_missing_agent_in_the_project_is_refused(self) -> None:
        install = self.substrate.materialise(self.tree, spec(self.root), {"agent": "other"})
        with self.assertRaisesRegex(ValueError, "has no such agent"):
            self.substrate.install_into(install, self.project)

    def test_stream_json_renders_into_the_shared_grammar(self) -> None:
        events = [
            {"type": "system", "subtype": "init"},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "Reading."}, {"type": "tool_use", "name": "Read", "input": {"file_path": "a.md"}}]}},
            {"type": "user", "message": {"content": [{"type": "tool_result", "content": "line one", "is_error": False}]}},
            {"type": "user", "message": {"content": [{"type": "tool_result", "content": [{"type": "text", "text": "no such file"}], "is_error": True}]}},
            {"type": "result", "subtype": "success", "num_turns": 3, "total_cost_usd": 0.4, "permission_denials": [{"tool_name": "Bash"}]},
        ]
        stream = write(self.root, {"stream.jsonl": "\n".join(json.dumps(e) for e in events) + "\nnot json\n"}) / "stream.jsonl"

        rendered = render_stream(stream, obs_trunc=50_000, max_chars=100_000).splitlines()

        self.assertEqual(rendered, [
            "[ASSISTANT] Reading.", '[ACTION] Read: {"file_path": "a.md"}', "[OBSERVATION] line one",
            "[OBSERVATION ERROR] no such file", "[ERROR] Bash was denied by the permission rules",
            "[HARNESS] success after 3 turn(s), cost_usd=0.4",
        ])

    def test_cleaned_steps_render_without_observations(self) -> None:
        steps = [
            {"kind": "verbose", "msg": "Reading the scope.", "ref": None},
            {"kind": "verbose", "msg": "Read docs/scope.yaml", "ref": "docs/scope.yaml"},
            {"kind": "heartbeat", "msg": "still running", "ref": None},
            {"kind": "verbose", "msg": "1 tool call(s) were refused by the guard", "ref": None},
        ]
        path = write(self.root, {"steps.jsonl": "\n".join(json.dumps(s) for s in steps)}) / "steps.jsonl"

        rendered = self.substrate.read_trajectory(path, obs_trunc=50_000, max_chars=100_000).splitlines()

        self.assertEqual(rendered, ["[ASSISTANT] Reading the scope.", "[ACTION] Read docs/scope.yaml", "[ERROR] 1 tool call(s) were refused by the guard"])
        self.assertIn("render truncation", render_stream(path, obs_trunc=50_000, max_chars=10))

    def test_execute_needs_a_launcher_and_hands_it_the_request(self) -> None:
        install = Install(self.root, "fp", {"agent": "designer"})
        with self.assertRaisesRegex(RuntimeError, "without a launcher body"):
            self.substrate.execute("task", install, ["r1"], 60)
        seen = []
        launched = ClaudeCodeSubstrate(lambda request, given: seen.append((request, given)) or [self.root])
        self.assertEqual(launched.execute("task", install, ["r1", "r2"], 60), [self.root])
        self.assertEqual(seen[0][0].run_ids, ("r1", "r2"))

    def test_preflight_names_a_missing_cli(self) -> None:
        with patch("shutil.which", return_value=None), self.assertRaisesRegex(RuntimeError, "not installed"):
            self.substrate.preflight()


if __name__ == "__main__":
    unittest.main()
