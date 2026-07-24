import os
import re
from typing import Optional, Union

from metagpt.actions import Action
from metagpt.context import Context
from metagpt.logs import logger

import utils.global_vars as global_vars
from utils.json_utils import extract_json_value


class A1_ConstructLogicHexagon(Action):
    """Step 1: construct the logic hexagon for the target proposition."""

    name: str = "A1_ConstructLogicHexagon"

    def __init__(self, context: Context):
        super().__init__(context=context)
        self.prompt_file = os.path.join(global_vars.PROMPT_BASE_DIR, "A1_ConstructLogicHexagon.txt")

    async def run(self, question: Union[str, dict], context: Optional[str] = None):
        if isinstance(question, dict):
            logger.debug("[A1] Running in Agent mode (dict input)")
            inputs = question
            question = inputs.get("question", "")
            context = inputs.get("context", "")
        else:
            logger.debug("[A1] Running in manual mode (str input)")
            question = question or ""
            context = context or ""

        prompt_template = self._load_prompt_template()
        prompt = prompt_template.format(question=question, context=context)

        logger.debug(f"[A1] Sending prompt ({len(prompt)} chars)")

        rsp = await self._aask(prompt)
        logic_hexagon = self.parse_json(rsp)

        logger.info(
            "[A1] Parsed logic hexagon "
            f"(S2_type={logic_hexagon.get('S2_type')}, "
            f"pattern={logic_hexagon.get('s2_pattern_id')}, "
            f"mode={logic_hexagon.get('construction_mode')})"
        )

        return logic_hexagon

    def _load_prompt_template(self) -> str:
        try:
            with open(self.prompt_file, "r", encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            raise FileNotFoundError(f"Prompt file not found: {self.prompt_file}")
        except Exception as e:
            raise RuntimeError(f"Failed to load prompt template: {e}")

    @staticmethod
    def _normalize_node(value):
        if isinstance(value, dict):
            return {
                "statement": value.get("statement", ""),
                "FOL": value.get("FOL", ""),
            }
        if isinstance(value, str):
            return {"statement": value, "FOL": value}
        return {"statement": "", "FOL": ""}

    @staticmethod
    def _compose_node(left: dict, right: dict, nl_joiner: str, fol_joiner: str) -> dict:
        left_statement = left.get("statement", "").strip()
        right_statement = right.get("statement", "").strip()
        left_fol = left.get("FOL", "").strip()
        right_fol = right.get("FOL", "").strip()

        statement = ""
        if left_statement and right_statement:
            qualifier = "both can be true." if nl_joiner == "or" else "both must be true."
            statement = f"({left_statement}) {nl_joiner} ({right_statement}); {qualifier}"
        fol = f"({left_fol}) {fol_joiner} ({right_fol})" if left_fol and right_fol else ""
        return {"statement": statement, "FOL": fol}

    @classmethod
    def parse_json(cls, rsp):
        if isinstance(rsp, dict):
            raw = rsp
        else:
            try:
                raw = extract_json_value(rsp)
                payload_preview = re.sub(r",\s*([}\]])", r"\1", str(raw))
                logger.debug(
                    "[A1] Extracted JSON payload "
                    f"({len(payload_preview)} chars)"
                )
            except Exception as e:
                logger.error(f"=== [A1] JSON Parsing Failed: {e} ===")
                return {"error": f"Parsing failed: {str(e)}", "raw_response": rsp}

        logic_hexagon = raw.get("Logic Hexagon", raw.get("Semiotic Hexagon", raw.get("Semiotic Square", raw)))

        key_mapping = {"¬S1": "not_S1", "¬S2": "not_S2"}
        for unicode_key, ascii_key in key_mapping.items():
            if unicode_key in logic_hexagon and ascii_key not in logic_hexagon:
                logic_hexagon[ascii_key] = logic_hexagon[unicode_key]

        result = {
            "S1": cls._normalize_node(logic_hexagon.get("S1", {})),
            "S2": cls._normalize_node(logic_hexagon.get("S2", {})),
            "not_S1": cls._normalize_node(logic_hexagon.get("not_S1", {})),
            "not_S2": cls._normalize_node(logic_hexagon.get("not_S2", {})),
            "S2_type": logic_hexagon.get("S2_type", ""),
            "s2_pattern_id": logic_hexagon.get("s2_pattern_id"),
            "construction_mode": logic_hexagon.get("construction_mode", "existence_aware"),
        }

        # U and Y are deterministic compositions and should not rely on LLM output.
        result["U"] = cls._compose_node(result["S1"], result["S2"], "or", "∨")
        result["Y"] = cls._compose_node(result["not_S1"], result["not_S2"], "and", "∧")

        for field in ("S1", "S2", "not_S1", "not_S2"):
            node = result[field]
            if not node.get("statement") and not node.get("FOL"):
                result.setdefault("missing_fields", []).append(field)

        return result
