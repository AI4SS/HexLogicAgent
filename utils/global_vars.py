# utils/global_vars.py

import os
from utils.token_logger import TokenCaptureLoguru

# Global token usage tracker (singleton instance)
token_tracker = TokenCaptureLoguru()

# Dataset name (modify here to switch datasets)
# Available options: [ProntoQA | ProofWriter | FOLIO | RepublicQA | ProverQA]
DATASET_NAME = os.getenv("PHILAGENT_DATASET", "RepublicQA")

# Get project root directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _recompute_paths(dataset_name: str, result_path: str = None, prompt_dir: str = None) -> None:
    global DATASET_NAME, DATASET_PATH, RESULT_DIR, RESULT_JSON_PATH, PROMPT_BASE_DIR
    DATASET_NAME = dataset_name
    DATASET_PATH = os.path.join(PROJECT_ROOT, "data", DATASET_NAME, "dev.json")
    RESULT_DIR = os.path.join(PROJECT_ROOT, "result", DATASET_NAME)
    RESULT_JSON_PATH = result_path or os.path.join(RESULT_DIR, f"{DATASET_NAME}_result.jsonl")
    PROMPT_BASE_DIR = prompt_dir or os.path.join(PROJECT_ROOT, "prompts", DATASET_NAME)


def configure_runtime(dataset_name: str = None, result_path: str = None, prompt_dir: str = None) -> None:
    if not dataset_name:
        dataset_name = DATASET_NAME
    if prompt_dir and not os.path.isabs(prompt_dir):
        prompt_dir = os.path.join(PROJECT_ROOT, prompt_dir)
    _recompute_paths(dataset_name=dataset_name, result_path=result_path, prompt_dir=prompt_dir)


_recompute_paths(DATASET_NAME)

# Data buffer (assigned after main program loads)
dataset = None

# Currently processing sample ID (optional for debugging)
current_sample_id = None
