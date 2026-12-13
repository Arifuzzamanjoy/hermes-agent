import click
import pytest

from evolution.code.evolve_tool_code import resolve_objective_tests


@pytest.fixture
def layout(tmp_path):
    repo, elsewhere = tmp_path / "hermes-agent", tmp_path / "cwd"
    (repo / "repro").mkdir(parents=True)
    (elsewhere / "repro").mkdir(parents=True)
    (repo / "repro" / "test_in_repo.py").write_text("def test_x(): pass\n")
    (elsewhere / "repro" / "test_in_cwd.py").write_text("def test_y(): pass\n")
    return repo, elsewhere


def test_relative_paths_are_found_in_the_hermes_repo(layout):
    repo, cwd = layout
    assert resolve_objective_tests(repo, ["repro/test_in_repo.py"], cwd=cwd) == \
        [(repo / "repro" / "test_in_repo.py").resolve()]


def test_relative_paths_fall_back_to_the_current_folder(layout):
    repo, cwd = layout
    assert resolve_objective_tests(repo, ["repro/test_in_cwd.py"], cwd=cwd) == \
        [(cwd / "repro" / "test_in_cwd.py").resolve()]


def test_the_repo_wins_when_both_have_the_file(layout):
    repo, cwd = layout
    (cwd / "repro" / "test_in_repo.py").write_text("def test_other(): pass\n")
    assert resolve_objective_tests(repo, ["repro/test_in_repo.py"], cwd=cwd)[0].parent.parent == repo.resolve()


def test_absolute_paths_are_used_as_given(layout):
    repo, cwd = layout
    target = cwd / "repro" / "test_in_cwd.py"
    assert resolve_objective_tests(repo, [str(target)], cwd=repo) == [target.resolve()]


def test_a_missing_test_names_every_place_tried(layout):
    repo, cwd = layout
    with pytest.raises(click.UsageError) as err:
        resolve_objective_tests(repo, ["repro/nope.py"], cwd=cwd)
    assert str(repo / "repro" / "nope.py") in str(err.value) and str(cwd / "repro" / "nope.py") in str(err.value)
