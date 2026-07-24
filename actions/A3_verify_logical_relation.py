from typing import Any, Dict, Union

from metagpt.actions import Action
from utils.json_utils import extract_json_value


class A3_VerifyLogicalStructure(Action):
    name: str = "A3_VerifyLogicalStructure"

    def __init__(self, context):
        super().__init__(context=context)

    def _extract_input(self, item: Any) -> str:
        if not isinstance(item, dict):
            return str(item)
        return (item.get("statement", "") + " FOL: " + item.get("FOL", "")).strip()

    async def run(
        self,
        inputs: Union[Dict[str, Any], None] = None,
        logic_hexagon: Dict[str, Any] = None,
        square: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        if inputs:
            logic_hexagon = inputs.get("logic_hexagon", logic_hexagon)
            logic_hexagon = inputs.get("semiotic_square", logic_hexagon)
        if logic_hexagon is None:
            logic_hexagon = square or {}

        s1 = self._extract_input(logic_hexagon.get("S1", ""))
        s2 = self._extract_input(logic_hexagon.get("S2", ""))
        not_s1 = self._extract_input(logic_hexagon.get("not_S1", ""))
        not_s2 = self._extract_input(logic_hexagon.get("not_S2", ""))
        u_node = self._extract_input(logic_hexagon.get("U", ""))
        y_node = self._extract_input(logic_hexagon.get("Y", ""))
        s2_type = logic_hexagon.get("S2_type", "contrary")
        construction_mode = logic_hexagon.get("construction_mode", "existence_aware")

        prompt = f"""
You are a formal logic expert specializing in Greimas-style semantic structures.

Determine whether the following six propositions form a valid logic hexagon.

The declared relation type between S1 and S2 is: {s2_type}.
The construction mode is: {construction_mode}.
Interpret the checks with this rule:
- If `S2_type` is `contrary`, S1 and S2 should be contraries.
- If `S2_type` is `contradictory`, S1 and S2 should be contradictions used as the fallback top-edge relation.
- For `¬S1_subcontrary_¬S2`, if `S2_type` is `contradictory`, treat the check as valid when not_S1 and not_S2 are the matching dual negations induced by the fallback construction.
- If `construction_mode` is `existence_aware`, interpret quantified or domain-scoped propositions as whole-formula embeddings, typically of the form `Base(Φ) = (∃x Dom(x)) ∧ Φ`.
- Under `existence_aware` construction, `not_S1` and `not_S2` negate the whole base formula rather than only flipping one inner predicate.
- Do not require extra meta-constraints such as `D ≠ ∅`, `Sat(A)`, or `A=False`; those constraints are considered embedded into the proposition design itself.

Check these relations:
1. S1 and S2 satisfy the declared top-edge relation.
2. S1 implies not_S2.
3. S2 implies not_S1.
4. not_S1 and not_S2 satisfy the declared lower-edge relation.
5. U is exactly S1 OR S2.
6. Y is exactly not_S1 AND not_S2.
7. U and Y are contradictory.
8. S1 implies U.
9. S2 implies U.
10. Y implies not_S1.
11. Y implies not_S2.

Return only JSON:
{{
  "S1⊥S2": true,
  "S1⇒¬S2": true,
  "S2⇒¬S1": true,
  "¬S1_subcontrary_¬S2": true,
  "U_equals_S1_or_S2": true,
  "Y_equals_notS1_and_notS2": true,
  "U_contradicts_Y": true,
  "S1⇒U": true,
  "S2⇒U": true,
  "Y⇒¬S1": true,
  "Y⇒¬S2": true
}}

Propositions:
S1: {s1}
S2: {s2}
not_S1: {not_s1}
not_S2: {not_s2}
U: {u_node}
Y: {y_node}
"""

        rsp = await self._aask(prompt)
        try:
            checks = extract_json_value(rsp)
            if not isinstance(checks, dict):
                raise ValueError("Structured response is not a JSON object")
        except Exception as e:
            return {"HexagonCoreValid": False, "HexagonCompleteValid": False, "error": f"Invalid JSON format: {e}"}

        core_keys = [
            "S1⊥S2",
            "S1⇒¬S2",
            "S2⇒¬S1",
            "U_equals_S1_or_S2",
            "Y_equals_notS1_and_notS2",
            "U_contradicts_Y",
        ]
        complete_keys = core_keys + [
            "S1⇒U",
            "S2⇒U",
            "Y⇒¬S1",
            "Y⇒¬S2",
        ]
        if s2_type != "contradictory":
            complete_keys.append("¬S1_subcontrary_¬S2")
        return {
            **checks,
            "HexagonCoreValid": all(checks.get(k) is True for k in core_keys),
            "HexagonCompleteValid": all(checks.get(k) is True for k in complete_keys),
        }
