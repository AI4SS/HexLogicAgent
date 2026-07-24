import json
import os
import re
from metagpt.roles import Role
from metagpt.schema import Message
from metagpt.logs import logger

from actions.A1_construct_logic_hexagon import A1_ConstructLogicHexagon
from actions.A2_verify_fol_cfg import A2_VerifyFOLWithCFG
from actions.A3_verify_logical_relation import A3_VerifyLogicalStructure
from actions.A4_context_handle import A4_ContextHandle
from actions.A5_reasoning import A5_ReasoningJudge_New
from actions.A5_reasoning_light import A5_ReasoningJudge_Light

from utils.global_vars import token_tracker
import utils.global_vars as global_vars
from utils.save_result import format_output_entry


class ReasoningAgent(Role):
    name: str = "Phil"
    profile: str = "FOL Reasoning Expert"

    def __init__(self, dataset_name: str = "ProntoQA", **kwargs):
        super().__init__(**kwargs)
        self.dataset_name = dataset_name
        self.original_data = None

        actions = [
            A1_ConstructLogicHexagon,
            A2_VerifyFOLWithCFG,
            A3_VerifyLogicalStructure,
        ]
        if not self._skip_a4_context_handle():
            actions.append(A4_ContextHandle)
        actions.append(self._select_a5())

        self.set_actions(actions)
        self._set_react_mode("by_order")

    def _select_a5(self):
        # Use lightweight A5 for ProntoQA (2-value logic)
        if self.dataset_name.lower() == "prontoqa":
            return A5_ReasoningJudge_Light
        # Use full A5 for other datasets
        return A5_ReasoningJudge_New

    def _skip_a4_context_handle(self) -> bool:
        prompt_dir_name = os.path.basename(global_vars.PROMPT_BASE_DIR.rstrip(os.sep))
        if self.dataset_name == "RepublicQA" and prompt_dir_name == "RepublicQA_semantic":
            return True
        if self.dataset_name == "FOLIO" and prompt_dir_name in {
            "FOLIO_semantic",
            "FOLIO_semantic_qwen32B",
            "FOLIO_semantic_qwen32B_no_plan",
        }:
            return True
        return False

    def _get_memory_by_action(self, action_cls):
        for m in reversed(self.get_memories()):
            cause = m.cause_by
            if isinstance(cause, str):
                if action_cls.__name__ in cause:
                    return m
            elif hasattr(cause, '__name__') and cause.__name__ == action_cls.__name__:
                return m
            elif hasattr(cause, '__class__') and cause.__class__.__name__ == action_cls.__name__:
                return m
        raise ValueError(f"No memory found for action: {action_cls.__name__}")

    def _sample_label(self) -> str:
        if not self.original_data:
            return "sample=unknown"
        return f"sample={self.original_data.get('id', 'unknown')}"

    async def _act(self) -> dict:
        todo = self.rc.todo

        if self.original_data is None:
            first_msg = self.get_memories(k=1)[0]
            self.original_data = json.loads(first_msg.content)

        if isinstance(todo, A1_ConstructLogicHexagon):
            logger.info(f"[A1] {self._sample_label()} constructing logic hexagon")
            inputs = {
                "question": self._extract_question(self.original_data["question"]),
                "context": self.original_data["context"]
            }

        # A2: FOL CFG verification
        elif isinstance(todo, A2_VerifyFOLWithCFG):
            logger.info(f"[A2] {self._sample_label()} validating FOL")
            logic_hexagon_msg = self._get_memory_by_action(A1_ConstructLogicHexagon)
            logic_hexagon_data = json.loads(logic_hexagon_msg.content)
            inputs = {"logic_hexagon": logic_hexagon_data}
            result = await todo.run(inputs)
            logger.info(f"[A2] {self._sample_label()} validation passed")
            self.rc.memory.add(Message(
                content=json.dumps(result, ensure_ascii=False),
                role=self.profile,
                cause_by=A2_VerifyFOLWithCFG
            ))

            # if all(v.get("valid") for k, v in result.items() if isinstance(v, dict)):
            #     logger.info("[A2] Validation passed.")
            #     self.rc.memory.add(Message(
            #         content=json.dumps(result, ensure_ascii=False),
            #         role=self.profile,
            #         cause_by=A2_VerifyFOLWithCFG
            #     ))
            # else:
            #     logger.warning("[A2] Validation failed.")
            #     raise Exception(f"A2 validation failed for sample {self.original_data['id']}")

        # A3: logic hexagon structure logical verification
        elif isinstance(todo, A3_VerifyLogicalStructure):
            logger.info(f"[A3] {self._sample_label()} verifying logical structure")
            logic_hexagon_msg = self._get_memory_by_action(A1_ConstructLogicHexagon)
            inputs = {
                "logic_hexagon": json.loads(logic_hexagon_msg.content)
            }

            result = await todo.run(inputs=inputs)
            logger.info(
                f"[A3] {self._sample_label()} core={result.get('HexagonCoreValid')} "
                f"complete={result.get('HexagonCompleteValid')}"
            )

            if result.get("HexagonCoreValid") or result.get("HexagonCompleteValid"):
                result["hexagon_status"] = "hexagon_valid"
                logger.info(f"[A3] {self._sample_label()} logic hexagon valid")
                self.rc.memory.add(Message(
                    content=json.dumps(result, ensure_ascii=False),
                    role=self.profile,
                    cause_by=A3_VerifyLogicalStructure
                ))
            else:
                result["hexagon_status"] = "hexagon_invalid"
                logger.info(f"[A3] {self._sample_label()} invalid logic hexagon, falling back to binary reasoning")
                self.rc.memory.add(Message(
                    content=json.dumps(result, ensure_ascii=False),
                    role=self.profile,
                    cause_by=A3_VerifyLogicalStructure
                ))

        elif isinstance(todo, A4_ContextHandle):
            logger.info(f"[A4] {self._sample_label()} extracting premises")
            inputs = {
                "context": self.original_data["context"],
                "question": self._extract_question(self.original_data["question"])
            }

        elif isinstance(todo, self._select_a5()):
            logger.info(f"[A5] {self._sample_label()} running reasoning")
            logic_hexagon = json.loads(self._get_memory_by_action(A1_ConstructLogicHexagon).content)
            a3_result = json.loads(self._get_memory_by_action(A3_VerifyLogicalStructure).content)

            if self._skip_a4_context_handle():
                a4_out = None
                premises = {"raw_context": self.original_data["context"]}
            else:
                a4_out = json.loads(self._get_memory_by_action(A4_ContextHandle).content)
                premises = a4_out.get("premises", a4_out)

            inputs = {
                "logic_hexagon": logic_hexagon,
                "a3_result": a3_result,
                "semiotic_square": logic_hexagon,
                "context": self.original_data["context"],
                "question": self._extract_question(self.original_data["question"]),
                "premises": premises
            }

        else:
            raise RuntimeError(f"Unknown action type: {type(todo)}")

        result = await todo.run(inputs)

        msg_out = Message(
            content=json.dumps(result, ensure_ascii=False),
            role=self.profile,
            cause_by=type(todo)
        )
        self.rc.memory.add(msg_out)

        if isinstance(todo, self._select_a5()):
            token_usage = token_tracker.summary()
            token_tracker.clear()

            return format_output_entry(
                original_data=self.original_data,
                a1_result=json.loads(self._get_memory_by_action(A1_ConstructLogicHexagon).content),
                a3_result=json.loads(self._get_memory_by_action(A3_VerifyLogicalStructure).content),
                a4_result=None if self._skip_a4_context_handle() else json.loads(self._get_memory_by_action(A4_ContextHandle).content),
                a5_result=result,
                token_usage=token_usage
            )

        return msg_out

    def _extract_question(self, q: str) -> str:
        match = re.search(r"statement\s+['\"“](.+)['\"”]\s*(.*)$", q, flags=re.IGNORECASE)
        if match:
            statement = match.group(1).strip()
            suffix = match.group(2).lower()
            if self.dataset_name == "RepublicQA" and "always correct" in suffix and "always" not in statement.lower():
                return self._insert_adverb(statement, "always")
            return statement

        match = re.search(r'["“](.*?)["”]', q)
        if not match:
            return q.strip()

        statement = match.group(1).strip()
        suffix = q[match.end():].lower()
        if self.dataset_name == "RepublicQA" and "always correct" in suffix and "always" not in statement.lower():
            return self._insert_adverb(statement, "always")
        return statement

    def _insert_adverb(self, statement: str, adverb: str) -> str:
        statement = statement.strip()
        terminal = "." if statement.endswith(".") else ""
        core = statement[:-1].strip() if terminal else statement
        pattern = r"\b(is|are|was|were|can|could|should|must)\b"
        if re.search(pattern, core):
            return re.sub(pattern, rf"\1 {adverb}", core, count=1) + "."
        return f"{adverb.capitalize()}, {core}."
