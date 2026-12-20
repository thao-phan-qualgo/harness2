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

"""ClaudeCodeSubstrate: a project agent of Claude Code as a solver substrate.

The claude_project mode edits the `.claude/` folder of a checkout of the task's repository: the
body of one project agent (AGENT.md, c1 and c4), one rules file (RULES.md, c2) and that agent's
skills (c6). The agent's frontmatter, settings, hooks, scripts and subagents stay as the project
has them, so tools and permissions are never part of the tree. The benchmark adapter supplies
the launcher, which makes the checkout, calls `install_into` and runs the agent.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping

from ..core import runmark as RM
from ..core import tree as HT
from ..core.tree import SurfaceSpec
from .base import Install, Launcher, RunRequest

MODE = "claude_project"
AGENT, RULES = "AGENT.md", "RULES.md"
DEFAULT_RULES_FILE = "harness.md"
_AGENT_NAME = re.compile(r"[a-z0-9][a-z0-9_\-]*")
_RULES_NAME = re.compile(r"[a-z0-9][a-z0-9_\-]*\.md")
_REFUSAL = re.compile(r"\b(refused|denied)\b", re.I)
_TRUNC_FMT = "…(+{n} chars — render truncation)"

CLAUDE_SURFACE = SurfaceSpec(
    name="claude_code",
    always_on=(AGENT, RULES),
    always_on_max=24_000,
    always_on_cap_reason=(
        "the agent body is its system prompt and the rules file is loaded with it, so both "
        "are read on every turn"
    ),
    skill_dir="skills",
    skill_name_rule="must_match",
    trigger_hint=(
        'Fix it by adding a trigger line naming `{name}` to AGENT.md, e.g. "When <the '
        'situation this skill handles>, use the `{name}` skill."'
    ),
    autotrigger_file=AGENT,
    trigger_line="- When {desc}, use the `{name}` skill.\n",
    subagent_requires_mode=False,
    plugin_dir=None,
    hooks_file=None,
    stubs=(
        (
            "skills/README.md",
            "<!-- c6: the agent's skills, each as skills/<name>/SKILL.md with frontmatter "
            "`name:` matching the directory and a `description:`. Only skills the project "
            "agent already lists can be installed. -->\n",
        ),
    ),
)


def _split_frontmatter(text: str) -> tuple[str, str]:
    """(frontmatter block with its two `---` lines, body); no frontmatter gives ("", text)."""
    if not text.startswith("---\n"):
        return "", text
    end = text.find("\n---\n", 4)
    if end < 0:
        return "", text
    return text[: end + 5], text[end + 5 :]


class ClaudeCodeSubstrate:
    """A Claude Code project agent behind the one Substrate interface."""

    name = "cc"

    def __init__(self, launcher: Launcher | None = None):
        self._launcher = launcher

    def surface(self) -> SurfaceSpec:
        return CLAUDE_SURFACE

    def materialise(self, tree_dir: Path, spec, ctx: Mapping[str, str]) -> Install:
        """Stage the tree as files relative to `.claude/`; `ctx["agent"]` names the agent.

        `ctx["rules_file"]` names the rules file under `.claude/rules/` (default harness.md).
        Scripts and subagents are refused: the mode installs neither.
        """
        if spec.install_mode != MODE:
            raise ValueError(
                f"install_mode {spec.install_mode!r} is not the Claude Code mode; this "
                f"substrate has exactly one: {MODE!r}"
            )
        agent = str(ctx.get("agent", ""))
        rules_file = str(ctx.get("rules_file", DEFAULT_RULES_FILE))
        if not _AGENT_NAME.fullmatch(agent):
            raise ValueError(f"ctx['agent'] must name the project agent, got {agent!r}")
        if not _RULES_NAME.fullmatch(rules_file):
            raise ValueError(f"ctx['rules_file'] must be a bare <name>.md, got {rules_file!r}")
        tree_dir = Path(tree_dir)
        if not HT.is_tree(CLAUDE_SURFACE, tree_dir):
            raise ValueError(
                f"{tree_dir} is not a Claude Code harness tree (no {AGENT} or {RULES})"
            )
        rejected: list[str] = []
        tree = HT.read_tree(CLAUDE_SURFACE, tree_dir, rejected=rejected)
        locked = sorted(rel for rel in tree if rel.startswith(("scripts/", "sub_agents/")))
        locked += sorted(rel for rel in tree if "/scripts/" in rel and rel.startswith("skills/"))
        if locked or rejected:
            raise ValueError(
                f"the claude_project mode installs the agent body, one rules file and skills "
                f"only; remove {sorted(set(locked + rejected))}"
            )
        if _split_frontmatter(tree.get(AGENT, ""))[0]:
            raise ValueError(
                f"{AGENT} is the agent's body only; its frontmatter (tools, model, skills) is "
                f"kept from the project and must not be in the tree"
            )
        staged = Path(tempfile.mkdtemp(prefix="harness2-cc-"))
        files = {
            f"agents/{agent}.md": tree.get(AGENT, ""),
            f"rules/{rules_file}": tree.get(RULES, ""),
        }
        files |= {rel: text for rel, text in tree.items() if rel.startswith("skills/")}
        for rel, text in files.items():
            dest = staged / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
        extras = {"install_mode": MODE, "agent": agent, "rules_file": rules_file}
        extras |= {k: v for k, v in ctx.items() if not k.startswith("file:") and k not in extras}
        return Install(staging_dir=staged, fingerprint=RM.fingerprint(tree_dir), extras=extras)

    def install_into(
        self, install: Install, project: Path, *, new_skills: bool = False
    ) -> list[str]:
        """Copy a staged tree onto `<project>/.claude/`; returns the paths written.

        The agent file keeps the project's frontmatter. A skill the project does not have is
        refused unless `new_skills` is set, so the agent's tool and skill lists stay its own.
        """
        claude = Path(project) / ".claude"
        agent_file = claude / "agents" / f"{install.extras['agent']}.md"
        if not agent_file.is_file():
            raise ValueError(f"{agent_file} does not exist; the project has no such agent")
        frontmatter, _ = _split_frontmatter(agent_file.read_text(encoding="utf-8"))
        if not frontmatter:
            raise ValueError(f"{agent_file} has no frontmatter to keep")
        staged = Path(install.staging_dir)
        written: list[str] = []
        for src in sorted(p for p in staged.rglob("*") if p.is_file()):
            rel = src.relative_to(staged).as_posix()
            if rel.startswith("skills/") and not new_skills:
                folder = claude / "skills" / rel.split("/")[1]
                if not folder.is_dir():
                    raise ValueError(f"skill {rel.split('/')[1]!r} is not one the project has")
            dest = claude / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            text = src.read_text(encoding="utf-8")
            dest.write_text(frontmatter + text if dest == agent_file else text, encoding="utf-8")
            written.append(f".claude/{rel}")
        return written

    def execute(
        self, task_ref: str, install: Install, run_ids: list[str], timeout: int
    ) -> list[Path]:
        if self._launcher is None:
            raise RuntimeError(
                "ClaudeCodeSubstrate was constructed without a launcher body; the benchmark "
                "adapter must supply one (it owns the checkout, install_into and the run)"
            )
        return self._launcher(
            RunRequest(task_ref=task_ref, run_ids=tuple(run_ids), timeout=int(timeout)), install
        )

    def read_trajectory(
        self, stream_path: Path, *, obs_trunc: int, max_chars: int, args_trunc: int = 2000
    ) -> str:
        return render_stream(
            Path(stream_path), obs_trunc=obs_trunc, max_chars=max_chars, args_trunc=args_trunc
        )

    def preflight(self) -> None:
        """`claude --version` answers; no model is called."""
        cli = shutil.which("claude")
        if cli is None:
            raise RuntimeError(
                "Claude Code is not installed; install it and run `claude --version`"
            )
        done = subprocess.run([cli, "--version"], capture_output=True, text=True, timeout=60)
        if done.returncode != 0:
            raise RuntimeError(f"`claude --version` failed: {(done.stderr or done.stdout)[-300:]}")


def _clip(s, n: int) -> str:
    s = "" if s is None else str(s).replace("\x00", "")
    return s if n <= 0 or len(s) <= n else s[:n] + _TRUNC_FMT.format(n=len(s) - n)


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


def _render_event(ev: dict, lines: list[str], obs_trunc: int, args_trunc: int) -> None:
    """One line of Claude Code's stream-json output."""
    kind, message = ev.get("type"), ev.get("message") if isinstance(ev.get("message"), dict) else {}
    blocks = message.get("content") if isinstance(message.get("content"), list) else []
    if kind == "assistant":
        for block in blocks:
            if block.get("type") == "text" and str(block.get("text", "")).strip():
                lines.append(f"[ASSISTANT] {_clip(block['text'], obs_trunc)}")
            elif block.get("type") == "tool_use":
                args = json.dumps(block.get("input", {}), ensure_ascii=False)
                lines.append(f"[ACTION] {block.get('name')}: {_clip(args, args_trunc)}")
    elif kind == "user":
        for block in blocks:
            if block.get("type") == "tool_result":
                tag = "OBSERVATION ERROR" if block.get("is_error") else "OBSERVATION"
                lines.append(f"[{tag}] {_clip(_content_text(block.get('content')), obs_trunc)}")
    elif kind == "result":
        for denied in ev.get("permission_denials") or []:
            lines.append(f"[ERROR] {denied.get('tool_name')} was denied by the permission rules")
        lines.append(
            f"[HARNESS] {ev.get('subtype')} after {ev.get('num_turns')} turn(s), "
            f"cost_usd={ev.get('total_cost_usd')}"
        )


def _render_step(step: dict, lines: list[str], obs_trunc: int) -> None:
    """One step a launcher already cleaned: {"kind", "msg", "ref"}; heartbeats are dropped."""
    if step.get("kind") == "heartbeat":
        return
    msg = _clip(step.get("msg"), obs_trunc)
    if _REFUSAL.search(msg):
        lines.append(f"[ERROR] {msg}")
    elif step.get("ref"):
        lines.append(f"[ACTION] {msg}")
    else:
        lines.append(f"[ASSISTANT] {msg}")


def render_stream(path: Path, *, obs_trunc: int, max_chars: int, args_trunc: int = 2000) -> str:
    """Claude Code stream-json, or cleaned steps, in the shared grammar.

    A launcher that must not keep raw tool output may write cleaned steps instead; that
    trajectory has no [OBSERVATION] lines.
    """
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return f"(failed to read trajectory: {e})"
    lines: list[str] = []
    for ln in raw.splitlines():
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        if "type" in ev:
            _render_event(ev, lines, obs_trunc, args_trunc)
        elif "kind" in ev and "msg" in ev:
            _render_step(ev, lines, obs_trunc)
    rendered = "\n".join(lines).strip()
    if not rendered:
        return "(no parseable events in trajectory)"
    if len(rendered) > max_chars:
        rendered = rendered[:max_chars] + "\n" + _TRUNC_FMT.format(n=len(rendered) - max_chars)
    return rendered
