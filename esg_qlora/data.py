"""Read Alpaca JSONL and use the original VeritasCarbon QA prompt and split."""

import json
import random
from pathlib import Path

Record = dict[str, str]

_PROMPT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{output}"
)
_PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)


def load_jsonl(path: str | Path) -> list[Record]:
    """Load nonempty instruction/output strings and optional input context."""
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON ({error.msg})") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")

            instruction = record.get("instruction")
            output = record.get("output")
            context = record.get("input", "")
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError(f"{path}:{line_number}: 'instruction' must be nonempty text")
            if not isinstance(output, str) or not output.strip():
                raise ValueError(f"{path}:{line_number}: 'output' must be nonempty text")
            if not isinstance(context, str):
                raise ValueError(f"{path}:{line_number}: 'input' must be text when present")
            records.append({"instruction": instruction, "input": context, "output": output})

    if not records:
        raise ValueError(f"{path}: no records found")
    return records


def format_alpaca_prompt(record: Record, *, include_output: bool = True) -> str:
    context = record.get("input", "").strip()
    template = _PROMPT_WITH_INPUT if context else _PROMPT
    return template.format(
        instruction=record["instruction"],
        input=context,
        output=record.get("output", "") if include_output else "",
    )


def train_val_test_split(
    records: list[Record],
    *,
    val_ratio: float = 0.05,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[Record], list[Record], list[Record]]:
    """Reproduce the historical shuffled record split in train/val/test order."""
    if not (0 < val_ratio < 1 and 0 < test_ratio < 1 and val_ratio + test_ratio < 1):
        raise ValueError("Validation and test ratios must be positive and sum to less than 1")

    n_test = max(1, int(len(records) * test_ratio))
    n_val = max(1, int(len(records) * val_ratio))
    if len(records) <= n_test + n_val:
        raise ValueError("The requested split must leave at least one record per split")

    shuffled = records.copy()
    random.Random(seed).shuffle(shuffled)
    val_end = n_test + n_val
    return shuffled[val_end:], shuffled[n_test:val_end], shuffled[:n_test]
