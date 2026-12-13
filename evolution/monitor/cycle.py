"""One cycle of the continuous improvement loop.

    signals -> triage -> evolve each job in its own clone -> verify -> local branch + report

Each job runs the matching phase (1 skills, 2 tool descriptions, 3 prompt
sections, 4 tool code) with all of that phase's own gates, inside a
``git clone --shared`` of the hermes-agent checkout. An accepted result is
committed there on a new branch, checked with ``verify_command`` if one is
set, and described in ``report.md`` with a ready PR description and the
commands to push it. The loop never pushes, opens a PR or merges: a person
reviews every change. The user's checkout is never written.

Run it by hand or from cron (see README):

    python -m evolution.monitor.cycle --config evolution-monitor.json
    python -m evolution.monitor.cycle --config evolution-monitor.json --dry-run
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import click
from rich.console import Console

from evolution.core.sandbox import Sandbox
from evolution.monitor.signals import Signals, read_events, read_sessions
from evolution.monitor.triage import Job, Thresholds, triage

console = Console()
_LOCK_STALE = timedelta(hours=6)


@dataclass
class MonitorConfig:
    hermes_repo: str
    sessions_dir: str = "~/.hermes/sessions"
    events: list[str] = field(default_factory=list)
    output_dir: str = "output/monitor"
    window_days: float = 7
    cooldown_days: float = 7
    max_jobs: int = 2
    max_llm_calls: int = 300
    optimizer: str = "gepa"
    optimizer_model: str = "openai/gpt-4.1"
    eval_model: str = "openai/gpt-4.1-mini"
    iterations: int = 6
    thresholds: Thresholds = field(default_factory=Thresholds)
    tool_descriptions: dict = field(default_factory=lambda: {"eval_source": "synthetic"})
    prompt_sections: dict = field(default_factory=dict)
    tool_code: dict = field(default_factory=dict)
    skills: dict = field(default_factory=lambda: {"eval_source": "synthetic"})
    verify_command: Optional[str] = None
    verify_timeout: float = 1800
    branch_prefix: str = "evolution/"
    git_author: Optional[dict] = None

    @classmethod
    def load(cls, path: Path) -> "MonitorConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["thresholds"] = Thresholds(**data.get("thresholds", {}))
        base = Path(path).resolve().parent
        cfg = cls(**data)
        cfg.hermes_repo = str((base / Path(cfg.hermes_repo).expanduser()).resolve())
        cfg.events = [str((base / Path(e).expanduser()).resolve()) for e in cfg.events]
        if not Path(cfg.output_dir).expanduser().is_absolute():
            cfg.output_dir = str(base / cfg.output_dir)
        for tool, spec in cfg.tool_code.items():
            spec["objective_tests"] = [_objective_test_path(p, base, Path(cfg.hermes_repo))
                                       for p in spec.get("objective_tests", [])]
        for section in (cfg.tool_descriptions, cfg.prompt_sections, cfg.skills):
            if section.get("dataset_path"):
                section["dataset_path"] = str((base / section["dataset_path"]).resolve())
        return cfg


def _objective_test_path(raw: str, config_dir: Path, hermes_repo: Path) -> str:
    """Absolute path of an objective test named in the config: relative to the config file if it
    exists there, else to the hermes-agent checkout (jobs run in a clone that lacks untracked files)."""
    path = Path(raw).expanduser()
    if path.is_absolute():
        return str(path)
    for base in (config_dir, hermes_repo):
        if (base / path).is_file():
            return str((base / path).resolve())
    return str((config_dir / path).resolve())  # missing: the job reports it


@dataclass
class JobResult:
    job: Job
    status: str  # accepted, rejected, error
    reason: str = ""
    branch: Optional[str] = None
    workdir: Optional[str] = None
    commit: Optional[str] = None
    metrics: Optional[dict] = None
    llm_calls: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["job"] = asdict(self.job)
        d["metrics"] = {k: v for k, v in (self.metrics or {}).items()
                        if k in ("accepted", "rejection_reasons", "changed_tools", "changed_sections", "file", "best",
                                 "stop_reason")}
        if self.metrics:
            d["metrics"]["baseline_score"], d["metrics"]["evolved_score"] = job_scores(self.metrics)
        return d


# ── state and locking ────────────────────────────────────────────────────


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"last_cycle": None, "history": {}}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, path)


class CycleLock:
    """Stops two cycles (say, an overlapping cron run) from working at once."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and time.time() - self.path.stat().st_mtime > _LOCK_STALE.total_seconds():
            self.path.unlink()
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as e:
            raise click.ClickException(f"another cycle is running (lock {self.path}); remove it if it is stale") from e
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


# ── workspace ────────────────────────────────────────────────────────────


def _git(cwd: Path, *args: str, author: Optional[dict] = None) -> str:
    cmd = ["git"]
    if author:
        cmd += ["-c", f"user.name={author['name']}", "-c", f"user.email={author['email']}"]
    return subprocess.run(cmd + list(args), cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def make_workspace(repo: Path, dest: Path, branch: str) -> bool:
    """A private clone on a new branch. Returns False (plain copy, no branch) when ``repo`` is not git."""
    if (repo / ".git").exists():
        subprocess.run(["git", "clone", "--quiet", "--shared", str(repo), str(dest)], check=True,
                       capture_output=True, text=True)
        _git(dest, "checkout", "-q", "-b", branch)
        return True
    shutil.copytree(repo, dest, ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv", "venv", "node_modules"))
    return False


# ── one job ──────────────────────────────────────────────────────────────


def _run_phase(job: Job, cfg: MonitorConfig, work: Path, out: Path, calls: int) -> dict:
    common = dict(optimizer_model=cfg.optimizer_model, max_llm_calls=calls, output_dir=str(out))
    if job.kind == "tool_description":
        from evolution.tools.evolve_tool_descriptions import evolve
        spec = cfg.tool_descriptions
        return evolve(tool_names=job.options.get("tools"), hermes_repo=str(work),
                      eval_source=spec.get("eval_source", "synthetic"), dataset_path=spec.get("dataset_path"),
                      optimizer=cfg.optimizer, iterations=cfg.iterations, eval_model=cfg.eval_model, apply=True,
                      **common)
    if job.kind == "prompt_section":
        from evolution.prompts.evolve_prompt_sections import evolve
        spec = cfg.prompt_sections
        return evolve(section_keys=job.options["sections"], hermes_repo=str(work),
                      eval_source=spec.get("eval_source", "synthetic"), dataset_path=spec.get("dataset_path"),
                      eval_size=spec.get("eval_size"), test_command=spec.get("test_command"),
                      optimizer=cfg.optimizer, iterations=cfg.iterations, eval_model=cfg.eval_model, apply=True,
                      **common)
    if job.kind == "tool_code":
        from evolution.code.evolve_tool_code import CodeRunSettings, evolve
        spec = job.options
        settings = CodeRunSettings(engine=spec.get("engine", "builtin"), iterations=spec.get("iterations", 6),
                                   optimizer_model=cfg.optimizer_model, max_llm_calls=calls,
                                   **({"python": os.path.expanduser(spec["python"])} if spec.get("python") else {}))
        return evolve(tool=job.name, hermes_repo=str(work), tests=spec.get("tests"),
                      objective_tests=spec.get("objective_tests"), score_command=spec.get("score_command"),
                      allow_imports=tuple(spec.get("allow_imports", ())), settings=settings, output_dir=str(out),
                      apply=True)
    if job.kind == "skill":
        from evolution.skills.evolve_skill import evolve
        from evolution.skills.skill_module import find_skill
        spec = cfg.skills
        metrics = evolve(skill_name=job.name, hermes_repo=str(work), eval_source=spec.get("eval_source", "synthetic"),
                         dataset_path=spec.get("dataset_path"), optimizer=cfg.optimizer, iterations=cfg.iterations,
                         eval_model=cfg.eval_model, **common)
        if metrics:
            metrics["accepted"] = metrics.get("improvement", 0) > 0 and bool(metrics.get("constraints_passed"))
            if metrics["accepted"]:
                find_skill(job.name, work).write_text((out / "evolved_skill.md").read_text())
            else:
                metrics["rejection_reasons"] = ["holdout score did not rise or a constraint failed"]
        return metrics
    raise ValueError(f"unknown job kind {job.kind}")


def job_calls(metrics: dict) -> int:
    """Every LLM call a phase reports: search, holdout scoring and dataset generation."""
    total = 0
    for budget in (metrics.get("budget"), (metrics.get("optimization") or {}).get("budget"),
                   metrics.get("holdout_budget"), metrics.get("dataset_budget")):
        if isinstance(budget, dict):
            total += int(budget.get("llm_calls") or 0)
    return total


def job_scores(metrics: dict) -> tuple[float, float]:
    if "baseline_score" in metrics:
        return float(metrics["baseline_score"]), float(metrics.get("evolved_score", metrics["baseline_score"]))
    before = (metrics.get("holdout_baseline") or {}).get("mean_score", 0.0)
    return float(before), float((metrics.get("holdout_evolved") or {}).get("mean_score", before))


def pr_body(job: Job, metrics: dict, verify: Optional[str]) -> str:
    what = {"tool_description": "tool descriptions", "prompt_section": "system prompt sections",
            "tool_code": "tool code", "skill": "a skill"}[job.kind]
    before, after = job_scores(metrics)
    lines = [
        f"Before: {job.reason} (usage signal for `{job.name}`).",
        "",
        f"After: evolved {what} that scored {before:.3f} -> {after:.3f} on held-out cases and passed every gate "
        "of its phase.",
        "",
        "How: produced by the self-evolution improvement loop "
        f"({job.kind}, optimizer budget {metrics.get('max_llm_calls', 'n/a')} calls). "
        + (f"Verified with `{verify}`." if verify else "No extra verification command was configured."),
    ]
    changed = metrics.get("changed_tools") or metrics.get("changed_sections") or (
        [metrics["file"]] if metrics.get("file") else [])
    if changed:
        lines += ["", "Changed: " + ", ".join(f"`{c}`" for c in changed)]
    return "\n".join(lines) + "\n"


def run_job(job: Job, cfg: MonitorConfig, cycle_dir: Path, calls: int, stamp: str) -> JobResult:
    name = slug(f"{job.kind}-{job.name}")
    work, out = cycle_dir / "work" / name, cycle_dir / "jobs" / name
    out.mkdir(parents=True, exist_ok=True)
    branch = f"{cfg.branch_prefix}{stamp}-{name}"
    result = JobResult(job, "error", workdir=str(work))
    try:
        is_git = make_workspace(Path(cfg.hermes_repo), work, branch)
        metrics = _run_phase(job, cfg, work, out, calls)
    except SystemExit as e:
        result.reason = f"the phase stopped early (exit {e.code}); see {out}"
        return result
    except Exception as e:  # one broken job must not stop the cycle
        result.reason = f"{type(e).__name__}: {e}"
        (out / "error.txt").write_text(traceback.format_exc())
        return result
    result.metrics = metrics or {}
    result.llm_calls = job_calls(metrics or {})
    if not metrics:
        result.status, result.reason = "rejected", "nothing to do (the phase found nothing to change)"
        return result
    if not metrics.get("accepted"):
        result.status, result.reason = "rejected", "; ".join(metrics.get("rejection_reasons") or ["not accepted"])
        return result
    if not is_git:
        result.status, result.reason = "accepted", f"target is not a git checkout; patch in {out}"
        return result
    _git(work, "add", "-A", "--", ".")
    if not _git(work, "status", "--porcelain"):
        result.status, result.reason = "rejected", "accepted, but no file changed"
        return result
    body = pr_body(job, metrics, cfg.verify_command)
    (out / "pr_body.md").write_text(body)
    _git(work, "commit", "-q", "-m", f"evolution: improve {job.kind.replace('_', ' ')} for {job.name}", "-m", body,
         author=cfg.git_author)
    result.commit = _git(work, "rev-parse", "HEAD")
    if cfg.verify_command:
        with Sandbox(work) as box:  # clones HEAD of the job's branch
            run = box.run(cfg.verify_command, timeout=cfg.verify_timeout)
        (out / "verify.log").write_text(run.stdout + "\n" + run.stderr)
        if not run.ok:
            result.status = "rejected"
            result.reason = f"verify command failed (exit {run.returncode}); branch {branch} kept for inspection"
            return result
    result.status, result.branch = "accepted", branch
    return result


# ── the cycle ────────────────────────────────────────────────────────────


def collect(cfg: MonitorConfig, since: datetime) -> Signals:
    from evolution.tools.tool_catalog import extract_tools
    known = [t.name for t in extract_tools(Path(cfg.hermes_repo))[0]]
    signals = read_sessions(Path(cfg.sessions_dir), known, since)
    read_events([Path(p) for p in cfg.events], since, signals)
    signals.since = since.isoformat()
    return signals


def write_report(path: Path, cfg: MonitorConfig, signals: Signals, jobs: list[Job], notes: list[str],
                 results: list[JobResult], dry_run: bool) -> None:
    lines = [f"# Improvement cycle {path.parent.name}" + (" (dry run)" if dry_run else ""), ""]
    lines += [f"Signals since {signals.since}: {signals.sessions} sessions, {signals.user_turns} user turns, "
              f"{signals.corrections} corrections, {sum(signals.tool_calls.values())} tool calls, "
              f"{len(signals.events)} events.", ""]
    worst = sorted(signals.tool_calls, key=lambda t: -signals.error_rate(t))[:5]
    if worst:
        lines += ["| Tool | Calls | Errors | Look-alike calls |", "|---|---:|---:|---:|"]
        lines += [f"| {t} | {signals.tool_calls[t]} | {signals.tool_errors[t]} | {signals.confusions[t]} |"
                  for t in worst]
        lines.append("")
    lines += ["## Jobs", ""]
    if not jobs:
        lines.append("No target crossed a threshold.")
    for job in jobs:
        res = next((r for r in results if r.job is job), None)
        status = "planned" if res is None else res.status
        lines.append(f"- **{job.key}** ({status}): {job.reason}" + (f". {res.reason}" if res and res.reason else ""))
    ready = [r for r in results if r.status == "accepted" and r.branch]
    if ready:
        lines += ["", "## Ready for review", "",
                  "Nothing was pushed. To open a pull request for a branch, review it, then run:", ""]
        for r in ready:
            out = path.parent / "jobs" / slug(f"{r.job.kind}-{r.job.name}")
            lines += [f"### {r.branch}", "", "```",
                      f"git -C {cfg.hermes_repo} fetch {r.workdir} {r.branch}:{r.branch}",
                      f"git -C {cfg.hermes_repo} log -p -1 {r.branch}",
                      f"git -C {cfg.hermes_repo} push -u origin {r.branch}",
                      f'gh pr create --head {r.branch} --title "evolution: {r.job.kind.replace("_", " ")} for '
                      f'{r.job.name}" --body-file {out / "pr_body.md"}',
                      "```", ""]
    if notes:
        lines += ["", "## Not run", ""] + [f"- {n}" for n in notes]
    path.write_text("\n".join(lines) + "\n")


def run_cycle(cfg: MonitorConfig, dry_run: bool = False, now: Optional[datetime] = None) -> dict:
    now = now or datetime.now(timezone.utc)
    root = Path(cfg.output_dir).expanduser()
    state_path = root / "state.json"
    with CycleLock(root / ".lock"):
        state = load_state(state_path)
        window = now - timedelta(days=cfg.window_days)
        last = datetime.fromisoformat(state["last_cycle"]) if state.get("last_cycle") else None
        since = max(window, last) if last else window
        signals = collect(cfg, since)
        jobs, notes = triage(signals, thresholds=cfg.thresholds, tool_code=cfg.tool_code,
                             prompt_sections=cfg.prompt_sections.get("sections", []),
                             description_tools=cfg.tool_descriptions.get("tools"), history=state["history"],
                             now=now, cooldown_days=cfg.cooldown_days, max_jobs=cfg.max_jobs)
        stamp = now.strftime("%Y%m%d-%H%M%S")
        cycle_dir = root / "cycles" / stamp
        cycle_dir.mkdir(parents=True, exist_ok=True)
        console.print(f"[bold cyan]Improvement cycle {stamp}[/bold cyan]: {len(jobs)} job(s)")
        for job in jobs:
            console.print(f"  {job.key}: {job.reason}")
        results: list[JobResult] = []
        spent = 0
        if not dry_run:
            for i, job in enumerate(jobs):
                left = cfg.max_llm_calls - spent
                share = left // (len(jobs) - i)
                if share < 10:
                    notes.append(f"{job.key}: skipped, the cycle's LLM-call budget is spent")
                    continue
                console.print(f"\n[bold]{job.key}[/bold] (up to {share} LLM calls)")
                res = run_job(job, cfg, cycle_dir, share, stamp)
                spent += res.llm_calls if res.llm_calls else share
                results.append(res)
                state["history"][job.key] = {"time": now.isoformat(), "status": res.status, "branch": res.branch}
            state["last_cycle"] = now.isoformat()
            save_state(state_path, state)
        write_report(cycle_dir / "report.md", cfg, signals, jobs, notes, results, dry_run)
        summary = {"cycle": stamp, "dry_run": dry_run, "signals": signals.to_dict(),
                   "jobs": [asdict(j) for j in jobs], "results": [r.to_dict() for r in results], "notes": notes,
                   "llm_calls_budget": cfg.max_llm_calls, "llm_calls_charged": spent}
        (cycle_dir / "cycle.json").write_text(json.dumps(summary, indent=2))
        console.print(f"\nReport: {cycle_dir / 'report.md'}")
        return summary


@click.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--dry-run", is_flag=True, help="Read signals and plan jobs; no LLM calls, clones or state changes")
@click.option("--max-jobs", default=None, type=int)
@click.option("--max-llm-calls", default=None, type=int)
def main(config_path, dry_run, max_jobs, max_llm_calls):
    """Run one cycle of the continuous improvement loop."""
    cfg = MonitorConfig.load(Path(config_path))
    if max_jobs is not None:
        cfg.max_jobs = max_jobs
    if max_llm_calls is not None:
        cfg.max_llm_calls = max_llm_calls
    run_cycle(cfg, dry_run=dry_run)


if __name__ == "__main__":
    main()
