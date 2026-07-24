import os
import json
import threading
from typing import Optional, Set


class ResultTracker:
    """Track processed sample IDs and handle real-time saving with resume support."""

    def __init__(self, save_path: str, resume: bool = True):
        self.save_path = save_path
        self.resume = resume
        self.completed_ids: Set[str] = set()
        self._io_lock = threading.Lock()

        if self.resume and os.path.exists(save_path):
            self._load_completed_ids()
        else:
            # Clear file for fresh run
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "w", encoding="utf-8"):
                pass

    def _load_completed_ids(self) -> None:
        """Load already processed sample IDs from existing result file."""
        try:
            with open(self.save_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        if "id" in record:
                            self.completed_ids.add(str(record["id"]))
                    except json.JSONDecodeError:
                        continue
        except Exception:
            pass

    def is_completed(self, sample_id: str) -> bool:
        """Check if a sample has already been processed."""
        with self._io_lock:
            return sample_id in self.completed_ids

    def mark_completed(self, sample_id: str) -> None:
        """Mark a sample as completed and persist its result immediately."""
        with self._io_lock:
            self.completed_ids.add(str(sample_id))
        # File is already flushed by append(), nothing extra needed here

    def append(self, result: dict) -> None:
        """Append result to file and immediately flush to disk."""
        with self._io_lock:
            with open(self.save_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def record_result(self, sample_id: str, result: dict) -> bool:
        """Atomically append a result and mark the sample as completed."""
        sample_id = str(sample_id)
        with self._io_lock:
            if sample_id in self.completed_ids:
                return False
            with open(self.save_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.completed_ids.add(sample_id)
            return True

    def get_summary(self) -> dict:
        """Return a summary dict of current tracking state."""
        with self._io_lock:
            return {
                "save_path": self.save_path,
                "resume": self.resume,
                "completed_count": len(self.completed_ids),
            }


def format_output_entry(
    original_data: dict,
    a1_result: dict,
    a3_result: dict,
    a4_result: Optional[dict],
    a5_result: dict,
    token_usage: Optional[dict] = None
) -> dict:
    """
    Construct a standard sample result entry for output to unified JSON file.
    """

    # Step 1: Construct basic fields (insert a1 and a3 first)
    output = {
        "id": original_data.get("id", ""),
        "question": original_data.get("question", ""),
        "context": original_data.get("context", ""),
        "a1": a1_result,
        "a3": a3_result,
    }

    # Step 2: Insert a4 (should be after a3, before a5)
    if a4_result is not None:
        output["a4"] = a4_result

    # Step 3: Insert a5 and prediction result
    output["a5"] = a5_result
    output["predicted_answer"] = a5_result.get("s1_truth", "Uncertain")
    output["answer"] = original_data.get("answer", "")

    # Step 4: Insert token usage record
    if token_usage:
        output["token_usage"] = {
            "prompt_tokens": token_usage.get("prompt_tokens", 0),
            "completion_tokens": token_usage.get("completion_tokens", 0),
            "total_tokens": token_usage.get("total_tokens", 0)
        }

    return output
