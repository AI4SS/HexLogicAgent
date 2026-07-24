import json
import os
import re
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

from metagpt.actions import Action
from metagpt.logs import logger

import utils.global_vars as global_vars
from utils.json_utils import extract_json_value


class A5_ReasoningJudge_Light(Action):
    """
    Lightweight A5 for ProntoQA.
    - Keeps the original binary prompt style
    - Avoids missing A5_Plan / A5_Verify prompt dependencies
    - Uses direct resolution first, then falls back to the S1 verdict on binary conflicts
    """

    name: str = "A5_ReasoningJudge_Light"

    async def run(
        self,
        inputs: Optional[Dict[str, Any]] = None,
        logic_hexagon: dict = None,
        semiotic_square: dict = None,
        context: str = "",
        premises: Any = None,
    ) -> dict:
        if inputs:
            logic_hexagon = inputs.get("logic_hexagon", logic_hexagon)
            semiotic_square = inputs.get("semiotic_square", semiotic_square)
            context = inputs.get("context", context)
            premises = inputs.get("premises", premises)

        self.global_premises = premises
        logic_hexagon = self._normalize_hexagon(logic_hexagon or semiotic_square or {})
        trace = {}

        trace["S1"] = await self._run_reasoning_pipeline("S1", context, logic_hexagon)
        s1_verdict = trace["S1"].get("verdict", "Uncertain")

        trace["not_S1"] = await self._run_reasoning_pipeline("not_S1", context, logic_hexagon)
        not_s1_verdict = trace["not_S1"].get("verdict", "Uncertain")

        return await self._verify_and_return_light(trace, s1_verdict, not_s1_verdict)

    def _normalize_hexagon(self, logic_hexagon: dict) -> dict:
        key_aliases = {"¬S1": "not_S1", "¬S2": "not_S2"}
        logic_hexagon = dict(logic_hexagon)
        for unicode_key, ascii_key in key_aliases.items():
            if unicode_key in logic_hexagon and ascii_key not in logic_hexagon:
                logic_hexagon[ascii_key] = logic_hexagon[unicode_key]
        for key in {"S1", "S2", "not_S1", "not_S2", "U", "Y"}:
            if key in logic_hexagon and not isinstance(logic_hexagon[key], dict):
                logic_hexagon[key] = {"statement": logic_hexagon[key], "FOL": logic_hexagon[key]}
            logic_hexagon.setdefault(key, {"statement": "", "FOL": ""})
        return logic_hexagon

    def _build_prompt_square(self, statement_key: str, logic_hexagon: dict) -> Dict[str, Dict[str, str]]:
        if statement_key == "S1":
            return {
                "S1": logic_hexagon["S1"],
                "S2": logic_hexagon["S2"],
                "not_S1": logic_hexagon["not_S1"],
                "not_S2": logic_hexagon["not_S2"],
            }
        if statement_key == "not_S1":
            return {
                "S1": logic_hexagon["not_S1"],
                "S2": logic_hexagon["not_S2"],
                "not_S1": logic_hexagon["S1"],
                "not_S2": logic_hexagon["S2"],
            }
        if statement_key == "S2":
            return {
                "S1": logic_hexagon["S2"],
                "S2": logic_hexagon["S1"],
                "not_S1": logic_hexagon["not_S2"],
                "not_S2": logic_hexagon["not_S1"],
            }
        return {
            "S1": logic_hexagon["not_S2"],
            "S2": logic_hexagon["not_S1"],
            "not_S1": logic_hexagon["S2"],
            "not_S2": logic_hexagon["S1"],
        }

    async def _run_reasoning_pipeline(self, statement_key: str, context: str, logic_hexagon: dict) -> dict:
        statement = logic_hexagon.get(statement_key, {})
        stmt_text = statement.get("statement", "")
        fol = statement.get("FOL", "")

        premises = self.global_premises
        if premises is None:
            a4_path = os.path.join(global_vars.PROMPT_BASE_DIR, "A4_ContextHandle.txt")
            try:
                with open(a4_path, "r", encoding="utf-8") as f:
                    a4_prompt = f.read()
            except Exception as e:
                logger.error(f"[A5_Light] Failed to load prompt from {a4_path}: {e}")
                return {"error": str(e), "verdict": "Uncertain"}

            a4_filled = a4_prompt.replace("{context}", context.strip()).replace("{target_statement}", stmt_text).replace("{question}", stmt_text)
            a4_rsp = await self._log_and_ask(a4_filled)
            try:
                parsed = extract_json_value(a4_rsp)
                premises = parsed.get("premises", parsed)
            except Exception as e:
                logger.warning(f"[A5_Light] A4 parsing failed: {e}")
                return {"verdict": "Uncertain", "steps": [], "error": f"A4 error: {e}"}

        reasoning_path = os.path.join(global_vars.PROMPT_BASE_DIR, "A5_Reasoning.txt")
        with open(reasoning_path, "r", encoding="utf-8") as f:
            reasoning_prompt = f.read()

        prompt_square = self._build_prompt_square(statement_key, logic_hexagon)
        filled_reasoning = (
            reasoning_prompt.replace("{question}", f"Is the following statement true or false? {stmt_text}")
            .replace("{premises}", self._format_premises(dataset_name=global_vars.DATASET_NAME, premises=premises))
            .replace("{semiotic_square}", json.dumps(prompt_square, indent=2, ensure_ascii=False))
        )
        rsp = await self._log_and_ask(filled_reasoning)

        try:
            reasoning_json = extract_json_value(rsp)
            verdict = reasoning_json.get("s1_truth", reasoning_json.get("verdict", "Uncertain"))
            explanation = reasoning_json.get("explanation", reasoning_json.get("reasoning_steps", reasoning_json.get("steps", [])))
            if isinstance(explanation, str):
                explanation = [explanation]
            if "reason" in reasoning_json and not explanation:
                explanation = [reasoning_json["reason"]]
            conclusion_verdict = self._extract_conclusion_verdict(explanation)
            if conclusion_verdict and conclusion_verdict != verdict:
                logger.info(
                    "[A5_Light] Overriding inconsistent JSON verdict "
                    f"{verdict} with explanation conclusion {conclusion_verdict}"
                )
                verdict = conclusion_verdict
        except Exception as e:
            logger.warning(f"[A5_Light] Reasoning parsing failed: {e}")
            return {"verdict": "Uncertain", "steps": [], "error": f"Reasoning error: {e}"}

        result = OrderedDict()
        result["node"] = statement_key
        result["statement"] = stmt_text
        result["FOL"] = fol
        result["premises"] = premises
        result["reasoning_steps"] = explanation
        result["verdict"] = verdict
        return result

    async def _verify_and_return_light(self, trace, s1_verdict, not_s1_verdict):
        direct_result = self.direct_resolution(s1_verdict, not_s1_verdict)
        if direct_result is not None:
            trace["final_decision"] = {"method": "Direct Resolution", "verdict": direct_result}
            return {"s1_truth": direct_result, "reasoning_trace": trace}

        if s1_verdict == not_s1_verdict and s1_verdict in {"True", "False"}:
            if self._is_qwen32_profile():
                verified_verdict, verification_detail = await self.qwen32_conflict_verification(trace)
                trace["conflict_verification_detail"] = verification_detail
                if verified_verdict in {"True", "False"}:
                    trace["final_decision"] = {
                        "method": "Qwen32 Conflict Verification",
                        "verdict": verified_verdict,
                    }
                    return {"s1_truth": verified_verdict, "reasoning_trace": trace}
            logger.info(f"[A5_Light] Conflict detected (both {s1_verdict}), falling back to S1")
            trace["final_decision"] = {"method": "Conflict Fallback to S1", "verdict": s1_verdict}
            return {"s1_truth": s1_verdict, "reasoning_trace": trace}

        if s1_verdict in {"True", "False"}:
            trace["final_decision"] = {"method": "S1 Fallback", "verdict": s1_verdict}
            return {"s1_truth": s1_verdict, "reasoning_trace": trace}

        if not_s1_verdict in {"True", "False"}:
            mapped = "False" if not_s1_verdict == "True" else "True"
            trace["final_decision"] = {"method": "not_S1 Fallback", "verdict": mapped}
            return {"s1_truth": mapped, "reasoning_trace": trace}

        trace["final_decision"] = {"method": "Fallback", "verdict": "Uncertain"}
        return {"s1_truth": "Uncertain", "reasoning_trace": trace}

    def _is_qwen32_profile(self) -> bool:
        prompt_dir_name = os.path.basename(global_vars.PROMPT_BASE_DIR.rstrip(os.sep)).lower()
        return "qwen32b" in prompt_dir_name

    async def qwen32_conflict_verification(self, trace: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        verify_path = os.path.join(global_vars.PROMPT_BASE_DIR, "A5_Verify.txt")
        try:
            with open(verify_path, "r", encoding="utf-8") as f:
                verify_prompt = f.read()
        except Exception as e:
            logger.warning(f"[A5_Light] Failed to load Qwen32 conflict verifier: {e}")
            return "Uncertain", {"error": str(e)}

        s1 = trace.get("S1", {})
        not_s1 = trace.get("not_S1", {})
        premises = s1.get("premises") or not_s1.get("premises") or {}
        execution = {
            "premises": premises,
            "S1": self._compact_block(s1),
            "not_S1": self._compact_block(not_s1),
            "instruction": (
                "Choose the sounder derivation. Return the truth value of the original S1 statement, "
                "not the truth value of not_S1."
            ),
        }
        prompt_filled = verify_prompt.replace("[[EXECUTION]]", json.dumps(execution, indent=2, ensure_ascii=False))
        rsp = await self._log_and_ask(prompt_filled)
        try:
            verification = extract_json_value(rsp)
        except Exception as e:
            logger.warning(f"[A5_Light] Qwen32 conflict verification parsing failed: {e}")
            return "Uncertain", {"error": str(e), "raw_response": rsp}

        selected = verification.get("selected_source")
        verdict = verification.get("verdict", "Uncertain")
        if selected == "S1":
            verdict = s1.get("verdict", "Uncertain")
        elif selected == "not_S1":
            verdict = "False" if not_s1.get("verdict") == "True" else "True" if not_s1.get("verdict") == "False" else "Uncertain"

        if verdict not in {"True", "False"}:
            verdict = "Uncertain"
        return verdict, verification

    def _compact_block(self, block: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "statement": block.get("statement", ""),
            "FOL": block.get("FOL", ""),
            "reasoning_steps": block.get("reasoning_steps", []),
            "verdict": block.get("verdict", "Uncertain"),
        }

    def direct_resolution(self, s1, not_s1):
        if s1 == "True" and not_s1 == "False":
            return "True"
        if s1 == "False" and not_s1 == "True":
            return "False"
        return None

    def _extract_conclusion_verdict(self, explanation: Any) -> Optional[str]:
        if isinstance(explanation, str):
            explanation = [explanation]
        if not isinstance(explanation, list):
            return None

        text = "\n".join(str(item) for item in explanation[-3:])
        patterns = [
            r"therefore,\s*S1(?:\s*\([^)]*\))?\s+is\s+(True|False)\b",
            r"therefore,\s+S1\s+is\s+(True|False)\b",
            r"\bS1\s+is\s+(True|False)\b",
            r"\b(?:output|conclude)\s+(True|False)\b",
            r"final answer:\s*(True|False)\b",
        ]
        for pattern in patterns:
            matches = re.findall(pattern, text, flags=re.IGNORECASE)
            if matches:
                verdict = matches[-1].capitalize()
                if verdict in {"True", "False"}:
                    return verdict
        return None

    def _format_premises(self, dataset_name: str, premises: Any) -> str:
        if not premises:
            return "No explicit premises provided."
        formatted = []

        def format_line(i, item):
            if isinstance(item, dict):
                stmt = item.get("statement", "").strip()
                fol = item.get("FOL", "").strip()
                return f"{i + 1}. {stmt}\nFOL: {fol}"
            parts = item.split(":::")
            fol = parts[0].strip()
            desc = parts[1].strip() if len(parts) > 1 else ""
            return f"{i + 1}. {fol}\nDescription: {desc}"

        if dataset_name == "ProntoQA":
            if isinstance(premises, list):
                formatted.append("### Premises:")
                for i, item in enumerate(premises):
                    formatted.append(format_line(i, item))
            else:
                for section, items in premises.items():
                    if items:
                        formatted.append(f"### {section}:")
                        for i, item in enumerate(items):
                            formatted.append(format_line(i, item))
                        formatted.append("")
        return "\n".join(formatted)

    async def _log_and_ask(self, prompt: str) -> str:
        logger.debug(f"[A5_Light] Sending prompt ({len(prompt)} chars)")
        rsp = await self._aask(prompt)
        logger.debug(f"[A5_Light] Received response ({len(rsp)} chars)")
        return rsp
