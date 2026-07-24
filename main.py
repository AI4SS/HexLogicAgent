from __future__ import annotations

import asyncio
import argparse
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm
import yaml

Message = None
ReasoningAgent = None
ResultTracker = None
global_vars = None


DEFAULT_BASE_URL = "https://openrouter.fans/v1"


KNOWN_MODEL_COSTS_PER_1K = {
    # Unit: USD per 1K tokens. OpenRouter lists Qwen2.5 7B as $0.04/M input and $0.10/M output.
    "Qwen/Qwen2.5-7B-Instruct": {
        "pricing_plan": "qwen2.5-7b-instruct-openrouter",
        "prompt": 0.00004,
        "completion": 0.00010,
    },
    # Existing Qwen32B experiment plan. Keep both exact model and pricing plan available.
    "Qwen/Qwen2.5-32B-Instruct": {
        "pricing_plan": "qwen2.5-32b-instruct-openrouter",
        "prompt": 0.00079,
        "completion": 0.00079,
    },
    # DashScope-compatible qwen32B identifier. Override prices with CLI flags if
    # you need provider-exact cost accounting for a given experiment.
    "qwen2.5-32b-instruct": {
        "pricing_plan": "qwen2.5-32b-instruct-dashscope",
        "prompt": 0.00079,
        "completion": 0.00079,
    },
    "Qwen/Qwen3-30B-A3B-Instruct-2507": {
        "pricing_plan": "qwen3-30b-a3b-instruct-2507-openrouter",
        "prompt": 0.00009,
        "completion": 0.00030,
    },
    "qwen/qwen3-30b-a3b-instruct-2507": {
        "pricing_plan": "qwen3-30b-a3b-instruct-2507-openrouter",
        "prompt": 0.00009,
        "completion": 0.00030,
    },
}


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def _parse_optional_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("expected a boolean value: true/false")


def _update_metagpt_config(
    *,
    config_path: Path,
    model: str | None,
    base_url: str | None,
    api_key: str | None,
    api_type: str | None,
    pricing_plan: str | None,
) -> tuple[str | None, str | None]:
    if not any([model, base_url, api_key, api_type, pricing_plan]):
        return None, None

    config = _load_yaml(config_path)
    llm = config.setdefault("llm", {})

    if api_type:
        llm["api_type"] = api_type
    if model:
        llm["model"] = model
    if base_url or model:
        llm["base_url"] = base_url or DEFAULT_BASE_URL
    if api_key:
        llm["api_key"] = api_key

    effective_model = llm.get("model")
    known_cost = KNOWN_MODEL_COSTS_PER_1K.get(effective_model)
    effective_pricing_plan = pricing_plan or (known_cost or {}).get("pricing_plan")
    if effective_pricing_plan:
        llm["pricing_plan"] = effective_pricing_plan

    _write_yaml(config_path, config)
    return effective_model, llm.get("pricing_plan")


def _install_runtime_token_costs(
    *,
    model: str | None,
    pricing_plan: str | None,
    prompt_cost_per_m: float | None,
    completion_cost_per_m: float | None,
) -> None:
    if not model:
        return

    known_cost = KNOWN_MODEL_COSTS_PER_1K.get(model)
    prompt = prompt_cost_per_m / 1000 if prompt_cost_per_m is not None else (known_cost or {}).get("prompt")
    completion = (
        completion_cost_per_m / 1000
        if completion_cost_per_m is not None
        else (known_cost or {}).get("completion")
    )
    if prompt is None or completion is None:
        return

    from metagpt.utils.token_counter import TOKEN_COSTS

    cost_entry = {"prompt": prompt, "completion": completion}
    TOKEN_COSTS[model] = cost_entry
    if pricing_plan:
        TOKEN_COSTS[pricing_plan] = cost_entry


def _install_runtime_tiktoken_aliases(*aliases: str | None) -> None:
    try:
        import tiktoken.model
    except Exception:
        return

    for alias in aliases:
        if alias:
            tiktoken.model.MODEL_TO_ENCODING.setdefault(alias, "cl100k_base")


def _install_runtime_token_counter_aliases(*aliases: str | None) -> None:
    alias_set = {alias for alias in aliases if alias}
    if not alias_set:
        return

    import metagpt.utils.token_counter as token_counter

    original_count_input_tokens = token_counter.count_input_tokens

    def count_input_tokens_with_aliases(messages, model="gpt-3.5-turbo-0125"):
        if model in alias_set:
            return original_count_input_tokens(messages, model="gpt-4o")
        return original_count_input_tokens(messages, model=model)

    token_counter.count_input_tokens = count_input_tokens_with_aliases

    try:
        import metagpt.provider.openai_api as openai_api

        openai_api.count_input_tokens = count_input_tokens_with_aliases
    except Exception:
        pass


def _install_runtime_openai_extra_body(*, enable_thinking: bool | None) -> None:
    if enable_thinking is None:
        return

    from metagpt.provider.openai_api import OpenAILLM

    original_cons_kwargs = OpenAILLM._cons_kwargs

    def cons_kwargs_with_extra_body(self, messages, timeout=None, **extra_kwargs):
        extra_body = dict(extra_kwargs.get("extra_body") or {})
        extra_body["enable_thinking"] = enable_thinking
        extra_kwargs["extra_body"] = extra_body
        if timeout is None:
            return original_cons_kwargs(self, messages, **extra_kwargs)
        return original_cons_kwargs(self, messages, timeout=timeout, **extra_kwargs)

    OpenAILLM._cons_kwargs = cons_kwargs_with_extra_body


def _install_runtime_disable_streaming(*, disable_streaming: bool) -> None:
    if not disable_streaming:
        return

    from metagpt.provider.base_llm import BaseLLM

    original_aask = BaseLLM.aask

    async def aask_without_stream(self, msg, system_msgs=None, format_msgs=None, images=None, timeout=0, stream=True):
        return await original_aask(
            self,
            msg,
            system_msgs=system_msgs,
            format_msgs=format_msgs,
            images=images,
            timeout=timeout,
            stream=False,
        )

    BaseLLM.aask = aask_without_stream


def _summarize_a3(result: dict) -> str:
    if not isinstance(result, dict):
        return "unknown"
    status = result.get("hexagon_status")
    if status == "hexagon_invalid":
        return "hexagon_invalid"
    if result.get("HexagonCompleteValid"):
        return "complete_valid"
    if result.get("HexagonCoreValid"):
        return "core_valid"
    return "unknown"


def _summarize_a5(result: dict) -> str:
    if not isinstance(result, dict):
        return "unknown"
    trace = result.get("reasoning_trace", {})
    final_decision = trace.get("final_decision", {})
    return final_decision.get("method", "unknown")


def _format_sample_block(sample_id: str, result: dict, status: str) -> str:
    sample_id_text = str(sample_id)
    lines = [f"===== {sample_id_text} ====="]
    lines.append(f"status: {status}")

    if isinstance(result, dict) and "error" in result:
        lines.append(f"error: {result['error']}")
    elif isinstance(result, dict):
        lines.append(f"predicted_answer: {result.get('predicted_answer', result.get('s1_truth', 'Uncertain'))}")
        if result.get("answer", "") != "":
            lines.append(f"gold_answer: {result.get('answer')}")
        lines.append(f"a3: {_summarize_a3(result.get('a3', {}))}")
        lines.append(f"a5: {_summarize_a5(result.get('a5', {}))}")

        token_usage = result.get("token_usage", {})
        if token_usage:
            lines.append(f"tokens: {token_usage.get('total_tokens', 0)}")

        a5 = result.get("a5", {})
        if a5.get("hexagon_status") == "hexagon_invalid":
            lines.append("note: binary fallback used")

    lines.append("=" * (len(sample_id_text) + 12))
    return "\n".join(lines)


async def process_sample(
    sample: dict,
    sample_index: int,
    tracker: ResultTracker,
    semaphore: asyncio.Semaphore,
) -> tuple[str, str, Any]:
    sample_id = str(sample.get("id", f"sample_{sample_index}"))

    if tracker.is_completed(sample_id):
        return sample_id, "skipped", None

    async with semaphore:
        max_retries = 10
        retry_count = 0

        while retry_count <= max_retries:
            agent = ReasoningAgent(dataset_name=global_vars.DATASET_NAME)
            msg = Message(content=json.dumps(sample, ensure_ascii=False))

            try:
                result = await agent.run(msg)
                tracker.record_result(sample_id, result)
                if isinstance(result, dict) and "error" in result:
                    return sample_id, "error", result
                return sample_id, "processed", result
            except Exception as e:
                retry_count += 1
                if retry_count > max_retries:
                    error_result = {
                        "id": sample_id,
                        "error": f"Exception after {max_retries} retries: {type(e).__name__}: {e}"
                    }
                    tracker.record_result(sample_id, error_result)
                    return sample_id, "error", error_result
                await asyncio.sleep(min(retry_count, 3))


async def main():
    parser = argparse.ArgumentParser(description="PhilAgent Runner")
    parser.add_argument("--dataset-name", type=str, default=None,
                        help="Dataset to run: ProntoQA | ProofWriter | FOLIO | RepublicQA | ProverQA")
    parser.add_argument("--data-path", type=str, default=None,
                        help="Use a custom dataset JSON file instead of data/<Dataset>/dev.json")
    parser.add_argument("--resume", action="store_true", default=True,
                        help="Resume from existing results (default: True)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Disable resume (clear existing results)")
    parser.add_argument("--max-concurrency", type=int, default=20,
                        help="Maximum number of samples to process concurrently (default: 20)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N pending samples")
    parser.add_argument("--result-path", type=str, default=None,
                        help="Write results to a custom JSONL path")
    parser.add_argument("--prompt-dir", type=str, default=None,
                        help="Use a custom prompt directory, relative to project root or absolute")
    parser.add_argument("--sample-id-file", type=str, default=None,
                        help="Only run samples whose ids are listed in this file (one id per line)")
    parser.add_argument("--model", type=str, default=None,
                        help="Override ~/.metagpt/config2.yaml llm.model before running")
    parser.add_argument("--base-url", type=str, default=None,
                        help=f"Override ~/.metagpt/config2.yaml llm.base_url before running (default with --model: {DEFAULT_BASE_URL})")
    parser.add_argument("--api-key", type=str, default=None,
                        help="Override ~/.metagpt/config2.yaml llm.api_key before running")
    parser.add_argument("--api-type", type=str, default=None,
                        help="Override ~/.metagpt/config2.yaml llm.api_type before running")
    parser.add_argument("--pricing-plan", type=str, default=None,
                        help="Override ~/.metagpt/config2.yaml llm.pricing_plan for cost accounting")
    parser.add_argument("--enable-thinking", type=_parse_optional_bool, nargs="?", const=True, default=None,
                        help="Pass extra_body.enable_thinking=true/false to OpenAI-compatible providers that support Qwen thinking mode")
    parser.add_argument("--prompt-cost-per-m", type=float, default=None,
                        help="Prompt/input token price in USD per 1M tokens for runtime cost accounting")
    parser.add_argument("--completion-cost-per-m", type=float, default=None,
                        help="Completion/output token price in USD per 1M tokens for runtime cost accounting")
    parser.add_argument("--disable-streaming", action="store_true",
                        help="Force non-streaming chat completions for OpenAI-compatible local providers such as Ollama")
    parser.add_argument("--metagpt-config", type=str, default=str(Path.home() / ".metagpt" / "config2.yaml"),
                        help="Path to MetaGPT config2.yaml (default: ~/.metagpt/config2.yaml)")
    args = parser.parse_args()

    effective_model, effective_pricing_plan = _update_metagpt_config(
        config_path=Path(args.metagpt_config).expanduser(),
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        api_type=args.api_type,
        pricing_plan=args.pricing_plan,
    )

    from metagpt.logs import define_log_level

    define_log_level(print_level="WARNING", logfile_level="DEBUG", name="logicagent")

    _install_runtime_token_costs(
        model=effective_model or args.model,
        pricing_plan=effective_pricing_plan or args.pricing_plan,
        prompt_cost_per_m=args.prompt_cost_per_m,
        completion_cost_per_m=args.completion_cost_per_m,
    )
    _install_runtime_tiktoken_aliases(
        effective_model,
        args.model,
        effective_pricing_plan,
        args.pricing_plan,
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-32B-Instruct",
        "qwen2.5-32b-instruct",
        "qwen2.5-32b-instruct-openrouter",
        "qwen2.5-32b-instruct-dashscope",
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "qwen/qwen3-30b-a3b-instruct-2507",
        "qwen3-30b-a3b-instruct-2507-openrouter",
    )
    _install_runtime_token_counter_aliases(
        effective_model,
        args.model,
        effective_pricing_plan,
        args.pricing_plan,
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-32B-Instruct",
        "qwen2.5-32b-instruct",
        "qwen2.5-32b-instruct-openrouter",
        "qwen2.5-32b-instruct-dashscope",
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "qwen/qwen3-30b-a3b-instruct-2507",
        "qwen3-30b-a3b-instruct-2507-openrouter",
    )
    _install_runtime_openai_extra_body(enable_thinking=args.enable_thinking)
    _install_runtime_disable_streaming(disable_streaming=args.disable_streaming)

    global Message, ReasoningAgent, ResultTracker, global_vars
    from metagpt.schema import Message as _Message
    from role.phil import ReasoningAgent as _ReasoningAgent
    from utils.save_result import ResultTracker as _ResultTracker
    import utils.global_vars as _global_vars

    Message = _Message
    ReasoningAgent = _ReasoningAgent
    ResultTracker = _ResultTracker
    global_vars = _global_vars

    resume_mode = args.resume and not args.no_resume
    global_vars.configure_runtime(
        dataset_name=args.dataset_name or global_vars.DATASET_NAME,
        result_path=args.result_path,
        prompt_dir=args.prompt_dir,
    )
    if args.data_path:
        global_vars.DATASET_PATH = str(Path(args.data_path).expanduser().resolve())

    print(f"[INFO] Running PhilAgent with dataset: {global_vars.DATASET_NAME}")
    print(f"[INFO] Data path: {global_vars.DATASET_PATH}")
    print(f"[INFO] Prompt dir: {global_vars.PROMPT_BASE_DIR}")
    if args.model or args.pricing_plan:
        print(f"[INFO] MetaGPT model: {effective_model or args.model}")
        if args.base_url or args.model:
            print(f"[INFO] MetaGPT base_url: {args.base_url or DEFAULT_BASE_URL}")
        print(f"[INFO] Pricing plan: {effective_pricing_plan or args.pricing_plan or 'model default'}")
        if args.enable_thinking is not None:
            print(f"[INFO] enable_thinking: {args.enable_thinking}")
        if args.disable_streaming:
            print("[INFO] streaming disabled")

    # Load dataset
    with open(global_vars.DATASET_PATH, "r", encoding="utf-8") as f:
        global_vars.dataset = json.load(f)

    allowed_sample_ids = None
    if args.sample_id_file:
        sample_id_path = Path(args.sample_id_file)
        with sample_id_path.open("r", encoding="utf-8") as f:
            allowed_sample_ids = {line.strip() for line in f if line.strip()}
        print(f"[INFO] Loaded {len(allowed_sample_ids)} sample ids from {sample_id_path}")

    print(f"[INFO] Loaded {global_vars.DATASET_NAME} with {len(global_vars.dataset)} samples")
    print(f"[INFO] Max concurrency: {args.max_concurrency}")

    # Initialize result tracker (handles resume + real-time saving)
    tracker = ResultTracker(global_vars.RESULT_JSON_PATH, resume=resume_mode)
    tracker_info = tracker.get_summary()

    if resume_mode and tracker_info["completed_count"] > 0:
        print(f"[INFO] Resume mode: found {tracker_info['completed_count']} existing results, will skip them")
    elif not resume_mode:
        print(f"[INFO] Resume disabled: starting fresh")

    pending_samples = [
        (i, sample)
        for i, sample in enumerate(global_vars.dataset)
        if not tracker.is_completed(str(sample.get("id", f"sample_{i}")))
        and (allowed_sample_ids is None or str(sample.get("id", f"sample_{i}")) in allowed_sample_ids)
    ]
    if args.limit is not None:
        pending_samples = pending_samples[:max(args.limit, 0)]

    if not pending_samples:
        print("[INFO] No pending samples to process")
        return

    semaphore = asyncio.Semaphore(args.max_concurrency)
    tasks = [
        asyncio.create_task(process_sample(sample, i, tracker, semaphore))
        for i, sample in pending_samples
    ]

    progress = tqdm(total=len(tasks), desc="Processing Samples", unit="sample")
    try:
        for task in asyncio.as_completed(tasks):
            sample_id, status, result = await task
            if status == "skipped":
                tqdm.write(f"[→] Sample {sample_id} already processed, skipping")
            elif status == "processed":
                tqdm.write(_format_sample_block(sample_id, result, "processed"))
            else:
                tqdm.write(_format_sample_block(sample_id, result, "error"))
            progress.update(1)
    finally:
        progress.close()



if __name__ == "__main__":
    asyncio.run(main())
