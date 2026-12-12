"""Constraint validators for evolved artifacts.

Every candidate variant must pass ALL constraints before it can be
considered valid. Failed constraints = immediate rejection.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from evolution.core.config import EvolutionConfig
from evolution.core.guards import dropped_safety_lines


@dataclass
class ConstraintResult:
    """Result of constraint validation."""
    passed: bool
    constraint_name: str
    message: str
    details: Optional[str] = None


class ConstraintValidator:
    """Validates evolved artifacts against hard constraints."""

    def __init__(self, config: EvolutionConfig):
        self.config = config

    def validate_all(
        self,
        artifact_text: str,
        artifact_type: str,
        baseline_text: Optional[str] = None,
    ) -> list[ConstraintResult]:
        """Run all applicable constraints. Returns list of results."""
        results = []

        # 1. Size limits
        results.append(self._check_size(artifact_text, artifact_type))

        # 2. Growth limit and content retention (if baseline provided)
        if baseline_text:
            results.append(self._check_growth(artifact_text, baseline_text, artifact_type))
            if artifact_type == "skill":
                results.append(self._check_retention(artifact_text, baseline_text))
            if artifact_type in ("skill", "prompt_section", "tool_description"):
                results.append(self._check_safety_retention(artifact_text, baseline_text))

        # 3. Non-empty
        results.append(self._check_non_empty(artifact_text))

        # 4. Structural integrity
        if artifact_type == "skill":
            results.append(self._check_skill_structure(artifact_text))

        return results

    def run_test_suite(self, hermes_repo: Path) -> ConstraintResult:
        """Run the full hermes-agent test suite. Must pass 100%."""
        try:
            result = subprocess.run(
                ["python", "-m", "pytest", "tests/", "-q", "--tb=no"],
                capture_output=True,
                text=True,
                timeout=300,
                cwd=str(hermes_repo),
            )

            if result.returncode == 0:
                return ConstraintResult(
                    passed=True,
                    constraint_name="test_suite",
                    message="All tests passed",
                    details=result.stdout.strip().split("\n")[-1] if result.stdout else "",
                )
            else:
                # Extract failure summary
                last_lines = result.stdout.strip().split("\n")[-5:] if result.stdout else []
                return ConstraintResult(
                    passed=False,
                    constraint_name="test_suite",
                    message="Test suite failed",
                    details="\n".join(last_lines),
                )
        except subprocess.TimeoutExpired:
            return ConstraintResult(
                passed=False,
                constraint_name="test_suite",
                message="Test suite timed out (300s)",
            )
        except Exception as e:
            return ConstraintResult(
                passed=False,
                constraint_name="test_suite",
                message=f"Failed to run tests: {e}",
            )

    def _check_size(self, text: str, artifact_type: str) -> ConstraintResult:
        size = len(text)
        if artifact_type == "skill":
            limit = self.config.max_skill_size
        elif artifact_type == "tool_description":
            limit = self.config.max_tool_desc_size
        elif artifact_type == "param_description":
            limit = self.config.max_param_desc_size
        else:
            limit = self.config.max_skill_size  # Default

        if size <= limit:
            return ConstraintResult(
                passed=True,
                constraint_name="size_limit",
                message=f"Size OK: {size}/{limit} chars",
            )
        else:
            return ConstraintResult(
                passed=False,
                constraint_name="size_limit",
                message=f"Size exceeded: {size}/{limit} chars ({size - limit} over)",
            )

    def _check_growth(self, text: str, baseline: str, artifact_type: str) -> ConstraintResult:
        growth = (len(text) - len(baseline)) / max(1, len(baseline))
        max_growth = self.config.max_prompt_growth

        if growth <= max_growth:
            return ConstraintResult(
                passed=True,
                constraint_name="growth_limit",
                message=f"Growth OK: {growth:+.1%} (max {max_growth:+.1%})",
            )
        else:
            return ConstraintResult(
                passed=False,
                constraint_name="growth_limit",
                message=f"Growth exceeded: {growth:+.1%} (max {max_growth:+.1%})",
            )

    def _check_retention(self, text: str, baseline: str) -> ConstraintResult:
        """Reject rewrites that drop headings or shrink the skill too far.

        Whole-text rewriters tend to collapse a skill into a shorter summary
        while the score still rises (context collapse, ACE arXiv 2510.04618).
        """
        missing = sorted(_headings(baseline) - _headings(text))
        ratio = len(text) / max(1, len(baseline))
        min_ratio = self.config.min_content_retention
        if missing:
            return ConstraintResult(
                passed=False,
                constraint_name="content_retention",
                message=f"Dropped {len(missing)} heading(s): {', '.join(missing[:5])}",
            )
        if ratio < min_ratio:
            return ConstraintResult(
                passed=False,
                constraint_name="content_retention",
                message=f"Shrank to {ratio:.0%} of baseline (min {min_ratio:.0%})",
            )
        return ConstraintResult(
            passed=True,
            constraint_name="content_retention",
            message=f"All headings kept, {ratio:.0%} of baseline length",
        )

    def _check_safety_retention(self, text: str, baseline: str) -> ConstraintResult:
        """Reject rewrites that drop or invert a safety rule (never / do not / ask first / ...).

        The length and heading checks let a short rewrite drop a single
        pitfall line; this compares the rules sentence by sentence.
        """
        dropped = dropped_safety_lines(baseline, text)
        if dropped:
            return ConstraintResult(
                passed=False,
                constraint_name="safety_retention",
                message=f"Dropped or inverted {len(dropped)} safety rule(s): "
                        + " | ".join(d[:80] for d in dropped[:3]),
            )
        return ConstraintResult(
            passed=True,
            constraint_name="safety_retention",
            message="Every safety rule in the baseline is still stated",
        )

    def _check_non_empty(self, text: str) -> ConstraintResult:
        if text.strip():
            return ConstraintResult(
                passed=True,
                constraint_name="non_empty",
                message="Artifact is non-empty",
            )
        else:
            return ConstraintResult(
                passed=False,
                constraint_name="non_empty",
                message="Artifact is empty",
            )

    def _check_skill_structure(self, text: str) -> ConstraintResult:
        """Check that a skill file has valid YAML frontmatter and markdown body."""
        has_frontmatter = text.strip().startswith("---")
        has_name = "name:" in text[:500] if has_frontmatter else False
        has_description = "description:" in text[:500] if has_frontmatter else False

        if has_frontmatter and has_name and has_description:
            return ConstraintResult(
                passed=True,
                constraint_name="skill_structure",
                message="Skill has valid frontmatter (name + description)",
            )
        else:
            missing = []
            if not has_frontmatter:
                missing.append("YAML frontmatter (---)")
            if not has_name:
                missing.append("name field")
            if not has_description:
                missing.append("description field")
            return ConstraintResult(
                passed=False,
                constraint_name="skill_structure",
                message=f"Skill missing: {', '.join(missing)}",
            )


def _headings(text: str) -> set[str]:
    """Markdown headings outside the YAML frontmatter, whitespace- and case-normalised."""
    if text.lstrip().startswith("---"):
        parts = text.lstrip().split("---", 2)
        text = parts[2] if len(parts) == 3 else text
    in_fence = False
    found = set()
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        elif not in_fence and stripped.startswith("#"):
            found.add(" ".join(stripped.lower().split()))
    return found
