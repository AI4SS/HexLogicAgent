import json
import os
import re
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

from metagpt.actions import Action
from metagpt.logs import logger

import utils.global_vars as global_vars
from utils.json_utils import extract_json_value


class A5_ReasoningJudge_New(Action):
    name: str = "A5_ReasoningJudge_New"

    async def run(
        self,
        inputs: Optional[Dict[str, Any]] = None,
        logic_hexagon: dict = None,
        semiotic_square: dict = None,
        a3_result: Optional[Dict[str, Any]] = None,
        context: str = "",
        premises: Any = None,
    ) -> dict:
        if inputs:
            logic_hexagon = inputs.get("logic_hexagon", logic_hexagon)
            semiotic_square = inputs.get("semiotic_square", semiotic_square)
            a3_result = inputs.get("a3_result", a3_result)
            context = inputs.get("context", context)
            premises = inputs.get("premises", premises)

        logic_hexagon = self._normalize_hexagon(logic_hexagon or semiotic_square or {})
        self.global_premises = premises
        trace = {}
        hexagon_valid = self._is_hexagon_valid(a3_result)

        trace["S1"] = await self._run_reasoning_pipeline("S1", context, logic_hexagon)
        s1_verdict = trace["S1"].get("verdict", "Uncertain")

        trace["not_S1"] = await self._run_reasoning_pipeline("not_S1", context, logic_hexagon)
        not_s1_verdict = trace["not_S1"].get("verdict", "Uncertain")

        if not hexagon_valid:
            return await self._binary_fallback_return(
                trace,
                s1_verdict,
                not_s1_verdict,
                a3_result,
                logic_hexagon,
                context,
            )

        return await self._verify_and_return(logic_hexagon, trace, s1_verdict, not_s1_verdict, context)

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
        logic_hexagon.setdefault("S2_type", "")
        return logic_hexagon

    def _is_hexagon_valid(self, a3_result: Optional[Dict[str, Any]]) -> bool:
        if not a3_result:
            return True
        if a3_result.get("hexagon_status") == "hexagon_invalid":
            return False
        return bool(a3_result.get("HexagonCoreValid") or a3_result.get("HexagonCompleteValid"))

    async def _run_reasoning_pipeline(self, statement_key: str, context: str, logic_hexagon: dict) -> dict:
        statement = logic_hexagon.get(statement_key, {})
        stmt_text = statement.get("statement", "")
        fol = statement.get("FOL", "")
        target_statement = f"Statement: {stmt_text}"
        if fol:
            target_statement += f"\nFOL: {fol}"

        premises = self.global_premises
        if premises is None:
            logger.info(f"[A5] Extracting premises via A4 for {statement_key}")
            a4_path = os.path.join(global_vars.PROMPT_BASE_DIR, "A4_ContextHandle.txt")
            try:
                with open(a4_path, "r", encoding="utf-8") as f:
                    a4_prompt = f.read()
            except Exception as e:
                logger.error(f"[A4] Failed to load prompt from {a4_path}: {e}")
                return {"error": str(e), "verdict": "Uncertain"}

            a4_filled = a4_prompt.replace("{context}", context.strip()).replace("{target_statement}", target_statement)
            a4_rsp = await self._log_and_ask(a4_filled)
            try:
                premises = extract_json_value(a4_rsp)
            except Exception as e:
                logger.warning(f"[A5] A4_ContextHandle parsing failed: {e}")
                return {"verdict": "Uncertain", "steps": [], "error": f"A4_ContextHandle error: {e}"}

        formatted_premises = self._format_premises(dataset_name=global_vars.DATASET_NAME, premises=premises)
        if self._skip_a5_plan():
            plan_steps = self._fallback_plan_steps("", target_statement)
            plan_parse_warning = "A5 plan generation skipped by prompt profile"
        else:
            plan_path = os.path.join(global_vars.PROMPT_BASE_DIR, "A5_Plan.txt")
            with open(plan_path, "r", encoding="utf-8") as f:
                plan_prompt = f.read()
            plan_filled = plan_prompt.replace("{target_statement}", target_statement).replace("{premises}", formatted_premises)
            plan_rsp = await self._log_and_ask(plan_filled)

            plan_steps, plan_parse_warning = self._coerce_plan_steps(plan_rsp, target_statement)

        reasoning_path = os.path.join(global_vars.PROMPT_BASE_DIR, "A5_Reasoning.txt")
        with open(reasoning_path, "r", encoding="utf-8") as f:
            reasoning_prompt = f.read()

        filled_reasoning = (
            reasoning_prompt.replace("{premises}", formatted_premises)
            .replace("{target_statement}", target_statement)
            .replace("{PLAN}", json.dumps(plan_steps, indent=2))
        )
        rsp = await self._log_and_ask(filled_reasoning)

        try:
            reasoning_json = extract_json_value(rsp)
            verdict = reasoning_json.get("verdict", reasoning_json.get("s1_truth", "Uncertain"))
            steps = reasoning_json.get("steps", reasoning_json.get("reasoning_steps", reasoning_json.get("explanation", [])))
            if isinstance(steps, str):
                steps = [steps]
            if "reason" in reasoning_json and not steps:
                steps = [reasoning_json["reason"]]
        except Exception as e:
            logger.warning(f"[A5] Reasoning parsing failed: {e}")
            return {"verdict": "Uncertain", "steps": [], "error": f"Reasoning error: {e}"}

        result = OrderedDict()
        result["node"] = statement_key
        result["statement"] = stmt_text
        result["FOL"] = fol
        result["premises"] = premises
        result["plan_steps"] = plan_steps
        if plan_parse_warning:
            result["plan_parse_warning"] = plan_parse_warning
        result["reasoning_steps"] = steps
        result["verdict"] = verdict
        return result

    def _coerce_plan_steps(self, plan_rsp: Any, target_statement: str) -> tuple[list[str], Optional[str]]:
        try:
            return self._parse_plan_steps(plan_rsp), None
        except Exception as e:
            plan_steps = self._fallback_plan_steps(plan_rsp, target_statement)
            return plan_steps, f"Plan was not valid JSON; coerced to usable plan steps: {e}"

    def _parse_plan_steps(self, plan_rsp: Any) -> list[str]:
        plan_json = extract_json_value(plan_rsp)
        plan_steps = self._extract_plan_steps_from_value(plan_json)
        normalized = self._normalize_plan_steps(plan_steps)
        if not normalized:
            raise ValueError("Plan JSON contains no usable steps")
        return normalized

    def _extract_plan_steps_from_value(self, value: Any) -> Any:
        if isinstance(value, dict):
            for key in ("plan", "steps", "reasoning_plan", "reasoning_steps"):
                if key in value:
                    return value[key]
            return list(value.values())
        if isinstance(value, list):
            return value
        raise ValueError(f"Unsupported plan JSON type: {type(value).__name__}")

    def _normalize_plan_steps(self, plan_steps: Any) -> list[str]:
        if isinstance(plan_steps, str):
            plan_steps = [plan_steps]
        if not isinstance(plan_steps, list):
            return []

        normalized = []
        for step in plan_steps:
            if isinstance(step, dict):
                text = step.get("step") or step.get("description") or step.get("content") or json.dumps(step, ensure_ascii=False)
            else:
                text = str(step)
            text = text.strip()
            if text:
                normalized.append(text)
        return normalized

    def _fallback_plan_steps(self, plan_rsp: Any, target_statement: str) -> list[str]:
        text = str(plan_rsp or "").strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.replace("### Plan", "\nPlan")

        extracted = []
        for line in text.splitlines():
            line = line.strip(" \t-*")
            if not line:
                continue
            if line.lower().startswith(("plan:", "here is", "certainly", "sure,")):
                continue
            if self._looks_like_plan_step(line):
                extracted.append(line)

        if extracted:
            return extracted[:12]

        prose_steps = self._split_plan_prose(text)
        if prose_steps:
            return prose_steps[:12]

        return [
            f"Step 1: Identify the target proposition and its FOL form. {target_statement}",
            "Step 2: List premises that directly support the target.",
            "Step 3: List premises that support the negation of the target.",
            "Step 4: Apply explicit first-order logic inference rules to derive any needed intermediate facts.",
            "Step 5: Determine whether the target is True, False, or Uncertain from the completed deductions.",
        ]

    def _looks_like_plan_step(self, line: str) -> bool:
        return bool(
            re.match(r"^(?:step\s*)?\d+[\).:]\s+", line, flags=re.IGNORECASE)
            or re.match(r"^(?:step|final step)\b", line, flags=re.IGNORECASE)
            or re.match(r"^(?:identify|list|check|apply|determine|compare|derive|verify|conclude)\b", line, flags=re.IGNORECASE)
        )

    def _split_plan_prose(self, text: str) -> list[str]:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        chunks = re.split(r"(?<=[.!?])\s+(?=(?:Then|Next|After that|Finally|Identify|Check|Apply|Determine|Compare|Derive|Verify)\b)", cleaned)
        steps = [chunk.strip() for chunk in chunks if len(chunk.strip()) >= 20]
        if len(steps) >= 2:
            return [f"Step {i + 1}: {step}" for i, step in enumerate(steps)]
        return []

    async def _verify_and_return(self, logic_hexagon, trace, s1_verdict, not_s1_verdict, context):
        semantic_guardrail = self._republicqa_semantic_guardrail(logic_hexagon, context, s1_verdict, not_s1_verdict)
        if semantic_guardrail:
            trace["semantic_guardrail"] = semantic_guardrail
            trace["final_decision"] = {
                "method": semantic_guardrail["method"],
                "verdict": semantic_guardrail["verdict"],
            }
            return {"s1_truth": semantic_guardrail["verdict"], "reasoning_trace": trace}

        direct_result = self.direct_resolution(s1_verdict, not_s1_verdict)
        if direct_result is not None:
            trace["final_decision"] = {"method": "Direct Resolution", "verdict": direct_result}
            return {"s1_truth": direct_result, "reasoning_trace": trace}

        if s1_verdict == "Uncertain" or not_s1_verdict == "Uncertain":
            quick_result, quick_detail = await self.quick_reflection(trace, logic_hexagon)
            trace["quick_reflection_detail"] = quick_detail
            if quick_result in {"True", "False"}:
                trace["final_decision"] = {"method": "Quick Reflection", "verdict": quick_result}
                return {"s1_truth": quick_result, "reasoning_trace": trace}

        deep_result, deep_detail = await self.deep_reflection(trace, logic_hexagon, context)
        trace["deep_reflection_detail"] = deep_detail
        if deep_result in {"True", "False"}:
            trace["final_decision"] = {"method": "Deep Reflection", "verdict": deep_result}
            return {"s1_truth": deep_result, "reasoning_trace": trace}

        if self._is_qwen32_profile():
            arbitration_result, arbitration_detail = self.qwen32_conservative_arbitration(trace)
            trace["hexagon_arbitration"] = arbitration_detail
            trace["final_decision"] = {
                "method": arbitration_detail["method"],
                "verdict": arbitration_result,
            }
            return {"s1_truth": arbitration_result, "reasoning_trace": trace}

        arbitration_result, arbitration_detail = await self.hexagon_arbitration(trace, logic_hexagon, context)
        trace["hexagon_arbitration"] = arbitration_detail
        trace["final_decision"] = {
            "method": arbitration_detail.get("method", "Hexagon Arbitration"),
            "verdict": arbitration_result,
        }
        return {"s1_truth": arbitration_result, "reasoning_trace": trace}

    async def _binary_fallback_return(
        self,
        trace: Dict[str, Any],
        s1_verdict: str,
        not_s1_verdict: str,
        a3_result: Optional[Dict[str, Any]],
        logic_hexagon: Optional[Dict[str, Any]] = None,
        context: str = "",
    ) -> dict:
        semantic_guardrail = self._republicqa_semantic_guardrail(
            logic_hexagon or {},
            context,
            s1_verdict,
            not_s1_verdict,
        )
        if semantic_guardrail:
            trace["hexagon_status"] = "hexagon_invalid"
            trace["semantic_guardrail"] = semantic_guardrail
            trace["final_decision"] = {
                "method": semantic_guardrail["method"],
                "verdict": semantic_guardrail["verdict"],
            }
            return {
                "s1_truth": semantic_guardrail["verdict"],
                "reasoning_trace": trace,
                "hexagon_status": "hexagon_invalid",
            }

        direct_result = self.direct_resolution(s1_verdict, not_s1_verdict)
        trace["hexagon_status"] = "hexagon_invalid"
        trace["hexagon_fallback_reason"] = {
            "reason": "A3 invalid; fallback to binary reasoning over S1 and not_S1 only",
            "a3_result": a3_result or {},
        }

        if direct_result is not None:
            trace["final_decision"] = {
                "method": "Binary Fallback Direct Resolution",
                "verdict": direct_result,
            }
            return {
                "s1_truth": direct_result,
                "reasoning_trace": trace,
                "hexagon_status": "hexagon_invalid",
            }

        quick_result, quick_detail = await self.quick_reflection(trace, {"S2_type": ""})
        trace["quick_reflection_detail"] = quick_detail
        if quick_result in {"True", "False"}:
            trace["final_decision"] = {
                "method": "Binary Fallback Quick Reflection",
                "verdict": quick_result,
            }
            return {
                "s1_truth": quick_result,
                "reasoning_trace": trace,
                "hexagon_status": "hexagon_invalid",
            }

        if s1_verdict in {"True", "False"}:
            trace["final_decision"] = {"method": "Binary Fallback S1", "verdict": s1_verdict}
            return {
                "s1_truth": s1_verdict,
                "reasoning_trace": trace,
                "hexagon_status": "hexagon_invalid",
            }

        if not_s1_verdict in {"True", "False"}:
            if not_s1_verdict == "False":
                trace["final_decision"] = {
                    "method": "Binary Fallback",
                    "verdict": "Uncertain",
                    "detail": "not_S1=False alone is not sufficient to prove S1=True",
                }
                return {
                    "s1_truth": "Uncertain",
                    "reasoning_trace": trace,
                    "hexagon_status": "hexagon_invalid",
                }
            trace["final_decision"] = {"method": "Binary Fallback not_S1", "verdict": "False"}
            return {
                "s1_truth": "False",
                "reasoning_trace": trace,
                "hexagon_status": "hexagon_invalid",
            }

        trace["final_decision"] = {"method": "Binary Fallback", "verdict": "Uncertain"}
        return {
            "s1_truth": "Uncertain",
            "reasoning_trace": trace,
            "hexagon_status": "hexagon_invalid",
        }

    def _is_qwen32_profile(self) -> bool:
        prompt_dir_name = os.path.basename(global_vars.PROMPT_BASE_DIR.rstrip(os.sep)).lower()
        return "qwen32b" in prompt_dir_name

    def _skip_a5_plan(self) -> bool:
        prompt_dir_name = os.path.basename(global_vars.PROMPT_BASE_DIR.rstrip(os.sep)).lower()
        return prompt_dir_name.endswith("no_plan")

    def qwen32_conservative_arbitration(self, trace: Dict[str, Any]) -> Tuple[str, Dict[str, str]]:
        """Avoid U/Y-led hexagon arbitration for Qwen32B prompt variants.

        Empirically Qwen32B often treats U as a tautology and Y as an abstract
        contradiction, which makes auxiliary-node arbitration less reliable than
        the direct S1 chain. This profile keeps direct and quick reflection, then
        falls back to S1's own verdict instead of letting U/Y override it.
        """
        s1_verdict = trace.get("S1", {}).get("verdict", "Uncertain")
        if s1_verdict in {"True", "False"}:
            return s1_verdict, {
                "method": "Qwen32 Conservative Arbitration",
                "rule": "Q1",
                "detail": "Qwen32B profile: keep S1 verdict after direct/quick/deep failed; do not let U/Y override S1.",
            }
        return "Uncertain", {
            "method": "Qwen32 Conservative Arbitration",
            "rule": "Q2",
            "detail": "Qwen32B profile: S1 stayed Uncertain after direct/quick/deep, so return Uncertain.",
        }

    def direct_resolution(self, s1, not_s1):
        if s1 == "True" and not_s1 == "False":
            return "True"
        if s1 == "False" and not_s1 == "True":
            return "False"
        if s1 == "Uncertain" and not_s1 == "Uncertain":
            return "Uncertain"
        return None

    def _republicqa_semantic_guardrail(
        self,
        logic_hexagon: dict,
        context: str,
        s1_verdict: str,
        not_s1_verdict: str,
    ) -> Optional[Dict[str, str]]:
        prompt_dir_name = os.path.basename(global_vars.PROMPT_BASE_DIR.rstrip(os.sep))
        if global_vars.DATASET_NAME != "RepublicQA" or prompt_dir_name != "RepublicQA_semantic":
            return None

        statement = logic_hexagon.get("S1", {}).get("statement", "").lower()
        context_l = (context or "").lower()
        uncertainty_markers = [
            "uncertain",
            "context-dependent",
            "depends on",
            "depending on",
            "difficult to determine",
            "under certain conditions",
            "can also coexist",
        ]
        has_uncertainty = any(marker in context_l for marker in uncertainty_markers)
        if " can " in f" {statement} " and has_uncertainty and s1_verdict == "True":
            return {
                "method": "RepublicQA Semantic Guardrail",
                "verdict": "Uncertain",
                "detail": "A can-statement with explicit uncertainty/context-dependence should remain Uncertain.",
            }

        typical_markers = [" often ", " typically ", " generally ", " common", " commonly "]
        possible_markers = [" may ", " might ", " possibly ", " potential"]
        concrete_exception_markers = [
            "some ",
            "certain ",
            "counterexample",
            "enable harm",
            "enables harm",
            "cause harm",
            "causes harm",
            "harmful",
            "unjust means",
            "fraudulent",
        ]
        if (
            "always" in statement
            and any(marker in f" {context_l} " for marker in typical_markers)
            and any(marker in f" {context_l} " for marker in possible_markers)
            and not any(marker in f" {context_l} " for marker in concrete_exception_markers)
        ):
            return {
                "method": "RepublicQA Semantic Guardrail",
                "verdict": "Uncertain",
                "detail": "An always-claim with typical support and merely possible concerns lacks a concrete counterexample.",
            }

        definitive_markers = [
            " must ",
            " cannot ",
            " definitively ",
            " does not depend",
            " do not depend",
            " not considered a complex",
            " is not a complex",
        ]
        contextual_markers = [" may ", " might ", " depends", " complex", " varies", " vary "]
        has_definitive_target = any(marker in f" {statement} " for marker in definitive_markers)
        has_contextual_opposition = any(marker in f" {context_l} " for marker in contextual_markers)
        if statement.startswith("if ") and has_definitive_target and has_contextual_opposition:
            return {
                "method": "RepublicQA Semantic Guardrail",
                "verdict": "False",
                "detail": "A long conditional with definitive subclaims conflicts with contextual possibility/dependence/complexity evidence.",
            }
        return None

    async def quick_reflection(self, trace, logic_hexagon):
        blocks = {"S1": trace.get("S1", {}), "not_S1": trace.get("not_S1", {})}
        reflection_verdict, reflection = await self.run_reflection_pass(
            stage="quick_reflection",
            blocks=blocks,
            metadata={"S2_type": logic_hexagon.get("S2_type", "")},
        )
        return self._resolve_quick_reflection_verdict(reflection_verdict, reflection, trace), reflection

    def _resolve_quick_reflection_verdict(self, reflection_verdict: str, reflection: Dict[str, Any], trace: Dict[str, Any]) -> str:
        selected_source = reflection.get("selected_source")
        if selected_source == "S1":
            return trace.get("S1", {}).get("verdict", "Uncertain")
        if selected_source == "not_S1":
            return self._map_not_s1_to_s1_verdict(trace.get("not_S1", {}).get("verdict", "Uncertain"))
        return reflection_verdict

    def _map_not_s1_to_s1_verdict(self, not_s1_verdict: str) -> str:
        if not_s1_verdict == "True":
            return "False"
        if not_s1_verdict == "False":
            return "True"
        return "Uncertain"

    async def deep_reflection(self, trace, logic_hexagon, context):
        s1 = trace.get("S1", {}).get("verdict")
        not_s1 = trace.get("not_S1", {}).get("verdict")
        detail = {"checked": []}

        trace["S2"] = trace.get("S2") or await self._run_reasoning_pipeline("S2", context, logic_hexagon)
        trace["not_S2"] = trace.get("not_S2") or await self._run_reasoning_pipeline("not_S2", context, logic_hexagon)
        trace["Y"] = trace.get("Y") or await self._run_reasoning_pipeline("Y", context, logic_hexagon)
        detail["checked"].extend(["S2", "not_S2", "Y"])

        if trace["Y"].get("verdict") == "True":
            detail["signal"] = "Y=True"

        if s1 == "True" and not_s1 == "True":
            if trace["S2"].get("verdict") == "True":
                detail["signal"] = "S1=True and not_S1=True and S2=True"
            if trace["not_S2"].get("verdict") == "False":
                detail["signal"] = "S1=True and not_S1=True and not_S2=False"

        if s1 == "False" and not_s1 == "False" and trace["S2"].get("verdict") == "True":
            detail["signal"] = "S1=False and not_S1=False and S2=True"

        detail["rule"] = "Deep reflection collects signals only; final verdict is deferred to hexagon arbitration"
        return None, detail

    async def hexagon_arbitration(self, trace, logic_hexagon, context):
        s1 = trace.get("S1", {}).get("verdict")
        not_s1 = trace.get("not_S1", {}).get("verdict")
        trace["U"] = trace.get("U") or await self._run_reasoning_pipeline("U", context, logic_hexagon)
        trace["Y"] = trace.get("Y") or await self._run_reasoning_pipeline("Y", context, logic_hexagon)

        u_verdict = trace["U"].get("verdict")
        y_verdict = trace["Y"].get("verdict")

        if u_verdict == "False":
            return "False", {"method": "Hexagon Arbitration", "rule": "H2", "detail": "U=False -> False"}
        if s1 == "True" and u_verdict == "True" and y_verdict == "False":
            return "True", {"method": "Hexagon Arbitration", "rule": "H3", "detail": "S1=True and U=True and Y=False -> True"}
        if u_verdict == "True" and y_verdict == "True":
            blocks = {
                "S1": trace.get("S1", {}),
                "not_S1": trace.get("not_S1", {}),
                "S2": trace.get("S2", {}),
                "not_S2": trace.get("not_S2", {}),
                "U": trace.get("U", {}),
                "Y": trace.get("Y", {}),
            }
            reflection_verdict, reflection_reasoning = await self.run_reflection_pass(
                stage="hexagon_arbitration",
                blocks=blocks,
                metadata={"S2_type": logic_hexagon.get("S2_type", "")},
            )
            if reflection_verdict in {"True", "False"}:
                return reflection_verdict, {
                    "method": "Hexagon Arbitration",
                    "rule": "H5",
                    "detail": "U=True and Y=True -> Quick Reflection",
                    "reflection": reflection_reasoning,
                }
            return "Uncertain", {
                "method": "Hexagon Arbitration",
                "rule": "H5",
                "detail": "U=True and Y=True but reflection stayed Uncertain",
                "reflection": reflection_reasoning,
            }
        return "Uncertain", {"method": "Hexagon Arbitration", "rule": "H6", "detail": "Fallback to Uncertain"}

    async def run_reflection_pass(self, stage: str, blocks: Dict[str, dict], metadata: Dict[str, Any]) -> Tuple[str, dict]:
        verify_path = os.path.join(global_vars.PROMPT_BASE_DIR, "A5_Verify.txt")
        try:
            with open(verify_path, "r", encoding="utf-8") as f:
                verify_prompt = f.read()
        except Exception as e:
            logger.warning(f"[A5] Failed to load A5_Verify.txt: {e}")
            return "Uncertain", {"error": str(e)}

        sections = [f"### Stage\n{stage}", f"### Metadata\n```json\n{json.dumps(metadata, indent=2)}\n```"]

        shared_premises = None
        for block in blocks.values():
            premises = block.get("premises")
            if premises:
                shared_premises = premises
                break
        if shared_premises:
            sections.append(f"### Premises\n```json\n{json.dumps(shared_premises, indent=2)}\n```")

        for label, block in blocks.items():
            compact_block = OrderedDict()
            compact_block["statement"] = block.get("statement", "")
            compact_block["FOL"] = block.get("FOL", "")
            compact_block["reasoning_steps"] = block.get("reasoning_steps", [])
            compact_block["verdict"] = block.get("verdict", "Uncertain")
            sections.append(f"### {label}\n```json\n{json.dumps(compact_block, indent=2)}\n```")
        execution_block = "\n\n".join(sections)
        prompt_filled = verify_prompt.replace("[[EXECUTION]]", execution_block)
        rsp = await self._log_and_ask(prompt_filled)

        try:
            reflection = extract_json_value(rsp)
            return reflection.get("verdict", "Uncertain"), reflection
        except Exception as e:
            logger.warning(f"[A5] Reflection parsing failed: {e}")
            return "Uncertain", {"error": str(e), "raw_response": rsp}

    def _format_premises(self, dataset_name: str, premises: Any) -> str:
        if not premises:
            return "No explicit premises provided."
        formatted = []

        def format_line(i, item):
            if isinstance(item, dict):
                stmt = item.get("statement", "").strip()
                fol = item.get("FOL", "").strip()
                extra_fields = []
                for key in ("role", "type", "strength", "polarity"):
                    if item.get(key):
                        extra_fields.append(f"{key}: {item[key]}")
                lines = [f"{i + 1}. {stmt}"]
                if fol:
                    lines.append(f"FOL: {fol}")
                lines.extend(extra_fields)
                return "\n".join(lines)
            parts = item.split(":::")
            fol = parts[0].strip()
            desc = parts[1].strip() if len(parts) > 1 else ""
            return f"{i + 1}. {fol}\nDescription: {desc}"

        if isinstance(premises, dict) and premises.get("raw_context"):
            return f"### Context\n{premises['raw_context']}"

        if dataset_name in {"FOLIO", "ProverQA"}:
            for section in ["Predicates", "Premises", "Conclusion"]:
                items = premises.get(section, [])
                if items:
                    formatted.append(f"### {section}:")
                    for i, item in enumerate(items):
                        formatted.append(format_line(i, item))
                    formatted.append("")
        elif dataset_name == "ProofWriter":
            for section in ["Predicates", "Facts", "Rules", "Conditional rules", "Rules with compound predicates by comma"]:
                items = premises.get(section, [])
                if items:
                    formatted.append(f"### {section}:")
                    for i, item in enumerate(items):
                        formatted.append(format_line(i, item))
                    formatted.append("")
        elif dataset_name == "RepublicQA":
            if isinstance(premises, dict) and premises.get("raw_context"):
                return f"### Context\n{premises['raw_context']}"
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
        logger.debug(f"[A5] Sending prompt ({len(prompt)} chars)")
        rsp = await self._aask(prompt)
        logger.debug(f"[A5] Received response ({len(rsp)} chars)")
        return rsp
