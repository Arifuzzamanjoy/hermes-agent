from evolution.code.gates import StaticGate

BASE = '''import os
from tools.registry import registry

SCHEMA = {"name": "count_words", "description": "Count words.",
          "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}


def count_words(text: str) -> int:
    try:
        return len(text.split(" "))
    except AttributeError:
        return 0


def _helper(x):
    return x


class Counter:
    def total(self, items):
        return sum(items)


registry.register(name="count_words", schema=SCHEMA, handler=count_words)
'''


def gate(candidate, **kw):
    return StaticGate(BASE, **kw)(candidate)


def test_a_body_only_change_passes():
    assert gate(BASE.replace('text.split(" ")', "text.split()")) == []


def test_private_helpers_may_change_signature():
    assert gate(BASE.replace("def _helper(x):", "def _helper(x, y=1):")) == []


def test_syntax_error():
    assert "does not compile" in gate(BASE.replace("return 0", "return ("))[0]


def test_public_signature_changes_are_rejected():
    errs = gate(BASE.replace("def count_words(text: str) -> int:", "def count_words(text: str, sep=' ') -> int:"))
    assert any("count_words" in e and "signature" in e for e in errs)
    errs = gate(BASE.replace("    def total(self, items):", "    def total(self, items, start=0):"))
    assert any("Counter.total" in e for e in errs)
    assert any("removed" in e for e in gate(BASE.replace("def count_words", "def count_tokens")))


def test_registry_and_schema_are_frozen():
    assert any("register" in e for e in gate(BASE.replace('name="count_words", schema', 'name="words", schema')))
    assert any("schema" in e for e in gate(BASE.replace('"Count words."', '"Count the words."')))


def test_error_handling_cannot_shrink_or_swallow():
    no_try = BASE.replace('''    try:
        return len(text.split(" "))
    except AttributeError:
        return 0''', '''    return len(text.split())''')
    assert any("error handling" in e for e in gate(no_try))
    swallow = BASE.replace("    except AttributeError:\n        return 0",
                           "    except AttributeError:\n        return 0\n    except Exception:\n        pass")
    assert any("swallows" in e for e in gate(swallow))


def test_risky_calls_and_imports():
    assert any("os.system" in e for e in gate(BASE.replace("return len(", "os.system('ls')\n        return len(")))
    assert any("subprocess" in e for e in gate("import subprocess\n" + BASE))
    assert gate("import re\n" + BASE) == []
    assert gate("import yaml\n" + BASE, allowed_imports=["yaml"]) == []
    assert any("yaml" in e for e in gate("import yaml\n" + BASE))


def test_growth_limit():
    big = BASE + "\n".join(f"_X{i} = {i}" for i in range(40)) + "\n"
    assert any("grew" in e for e in gate(big))
