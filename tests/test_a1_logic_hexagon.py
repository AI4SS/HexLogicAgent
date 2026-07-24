import unittest
import importlib.util
import sys
import types
from pathlib import Path


def load_a1_class():
    fake_actions = types.ModuleType("metagpt.actions")
    fake_actions.Action = type("Action", (), {})
    fake_context = types.ModuleType("metagpt.context")
    fake_context.Context = type("Context", (), {})
    fake_logs = types.ModuleType("metagpt.logs")
    fake_logs.logger = types.SimpleNamespace(
        debug=lambda *args, **kwargs: None,
        info=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
        add=lambda *args, **kwargs: None,
    )
    fake_metagpt = types.ModuleType("metagpt")

    sys.modules.setdefault("metagpt", fake_metagpt)
    sys.modules["metagpt.actions"] = fake_actions
    sys.modules["metagpt.context"] = fake_context
    sys.modules["metagpt.logs"] = fake_logs

    module_path = Path(__file__).resolve().parents[1] / "actions" / "A1_construct_logic_hexagon.py"
    spec = importlib.util.spec_from_file_location("a1_module_for_test", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.A1_ConstructLogicHexagon


A1_ConstructLogicHexagon = load_a1_class()


class A1LogicHexagonParsingTest(unittest.TestCase):
    def test_parse_json_composes_u_and_y_deterministically(self):
        payload = {
            "S1": {"statement": "A is just.", "FOL": "Just(a)"},
            "S2": {"statement": "A is unjust.", "FOL": "Unjust(a)"},
            "not_S1": {"statement": "A is not just.", "FOL": "¬Just(a)"},
            "not_S2": {"statement": "A is not unjust.", "FOL": "¬Unjust(a)"},
            "S2_type": "contrary",
            "s2_pattern_id": 2,
        }

        parsed = A1_ConstructLogicHexagon.parse_json(payload)

        self.assertEqual(parsed["U"]["statement"], "A is just. or A is unjust.")
        self.assertEqual(parsed["U"]["FOL"], "(Just(a)) ∨ (Unjust(a))")
        self.assertEqual(parsed["Y"]["statement"], "A is not just. and A is not unjust.")
        self.assertEqual(parsed["Y"]["FOL"], "(¬Just(a)) ∧ (¬Unjust(a))")

    def test_parse_json_accepts_embedded_response_text(self):
        payload = """Sure, here is the answer:
```json
{
  "S1": {"statement": "P", "FOL": "P"},
  "S2": {"statement": "Q", "FOL": "Q"},
  "not_S1": {"statement": "not P", "FOL": "¬P"},
  "not_S2": {"statement": "not Q", "FOL": "¬Q"},
  "S2_type": "subcontrary",
  "s2_pattern_id": 5
}
```"""
        parsed = A1_ConstructLogicHexagon.parse_json(payload)
        self.assertEqual(parsed["S2_type"], "subcontrary")
        self.assertEqual(parsed["s2_pattern_id"], 5)


if __name__ == "__main__":
    unittest.main()
