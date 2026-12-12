"""Judge reply parsing and the content-retention gate."""

from evolution.core.config import EvolutionConfig
from evolution.core.constraints import ConstraintValidator
from evolution.core.judge import parse_judge_reply
from evolution.skills.skill_module import reassemble_skill

FM = "name: demo\ndescription: demo skill\n# yaml comment, not a heading"
BODY = "# Demo\n\n## Procedure\nDo the thing carefully and check it.\n\n## Pitfalls\nDon't skip checks."


def test_judge_reply_with_prose_around_json_is_parsed():
    score = parse_judge_reply('Sure:\n{"correctness": 1, "procedure_following": 0.5, '
                              '"conciseness": 0, "feedback": "add a step"}\nDone.')
    assert score.composite == 0.5 * 1 + 0.3 * 0.5
    assert score.feedback == "add a step"


def test_unparseable_judge_reply_scores_zero():
    assert parse_judge_reply("no json here").composite == 0.0


def _retention(evolved_body):
    validator = ConstraintValidator(EvolutionConfig(hermes_agent_path=None))
    results = validator.validate_all(reassemble_skill(FM, evolved_body), "skill",
                                     baseline_text=reassemble_skill(FM, BODY))
    return {r.constraint_name: r.passed for r in results}


def test_full_file_with_frontmatter_passes_structure_and_retention():
    assert _retention(BODY + "\nAlso log it.") == {
        "size_limit": True, "growth_limit": True, "content_retention": True,
        "non_empty": True, "skill_structure": True,
    }


def test_dropping_a_heading_fails_retention():
    assert _retention(BODY.replace("## Pitfalls\n", ""))["content_retention"] is False


def test_heading_inside_code_fence_does_not_count():
    body = BODY.replace("## Pitfalls", "```\n## Pitfalls\n```")
    assert _retention(body)["content_retention"] is False
