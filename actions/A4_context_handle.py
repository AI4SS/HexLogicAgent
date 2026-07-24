# PhilAgent/actions/A4_context_handle.py

import os
import json
from typing import ClassVar, Dict, Any, Union
from metagpt.actions import Action
from metagpt.logs import logger

import utils.global_vars as global_vars
from utils.json_utils import extract_json_value


class A4_ContextHandle(Action):
    """
    A4: Convert natural language context into formal logic (FOL) premises,
    for use in downstream reasoning tasks (Step 3).
    """

    name: str = "A4ContextHandle"

    async def run(
        self,
        inputs: Union[Dict[str, Any], None] = None,
        context: str = "",
        question: str = ""
    ) -> dict:
        # Support Agent mode dictionary input
        if inputs:
            question = inputs.get("question", question)
            context = inputs.get("context", context)

        prompt_template = self._load_prompt_template()
        
        # Use .replace() to avoid KeyError when .format() handles JSON braces
        prompt = prompt_template.replace("{context}", context.strip()) \
                                .replace("{target_statement}", question.strip()) \
                                .replace("{question}", question.strip())  # Compatible with different placeholder names

        logger.debug(f"[A4] Sending prompt ({len(prompt)} chars)")

        rsp = await self._aask(prompt)
        return self._parse_json_response(rsp)

    @classmethod
    def _load_prompt_template(cls) -> str:
        path = os.path.join(global_vars.PROMPT_BASE_DIR, "A4_ContextHandle.txt")

        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            raise RuntimeError(f"[A4] Failed to load prompt: {path} | Error: {e}")

    def _parse_json_response(self, rsp: str) -> dict:
        try:
            parsed = extract_json_value(rsp)
            json_str = json.dumps(parsed, ensure_ascii=False)
            logger.debug(f"[A4] Parsed JSON payload ({len(json_str)} chars)")
            return parsed
        except Exception as e:
            logger.error(f"[A4] JSON parse failed: {e}")
            return {
                "error": f"Parsing failed: {str(e)}",
                "raw_response": rsp
            }
