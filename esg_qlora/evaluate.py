"""Compare the base model and its adapter on a held-out Alpaca-format JSONL file."""

import argparse
import json
from pathlib import Path

from .data import load_jsonl
from .infer import add_generation_arguments, attach_adapter, generate_answer, load_base, positive_int


def rouge_l_char_f1(prediction: str, reference: str) -> float:
    """ROUGE-L F1 over Unicode characters after removing whitespace."""
    prediction = "".join(prediction.split())
    reference = "".join(reference.split())
    if not prediction or not reference:
        return 0.0
    if len(prediction) < len(reference):
        prediction, reference = reference, prediction

    row = [0] * (len(reference) + 1)
    for char in prediction:
        diagonal = 0
        for index, reference_char in enumerate(reference, 1):
            previous = row[index]
            if char == reference_char:
                row[index] = diagonal + 1
            else:
                row[index] = max(row[index - 1], previous)
            diagonal = previous
    return 2 * row[-1] / (len(prediction) + len(reference))


def mean_score(model, tokenizer, records: list[dict[str, str]], args: argparse.Namespace) -> float:
    total = 0.0
    for record in records:
        answer = generate_answer(
            model,
            tokenizer,
            record,
            max_new_tokens=args.max_new_tokens,
            max_prompt_tokens=args.max_prompt_tokens,
        )
        total += rouge_l_char_f1(answer, record["output"])
    return total / len(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="This character-level metric and greedy generation differ from the historical evaluation.",
    )
    parser.add_argument("--data", required=True, type=Path, help="Held-out JSONL file.")
    parser.add_argument("--adapter", required=True, help="Local PEFT adapter directory or model ID.")
    parser.add_argument("--limit", type=positive_int, help="Use the first N input records.")
    parser.add_argument("--output", type=Path, help="Optional path for aggregated JSON scores.")
    parser.add_argument("--dry-run", action="store_true", help="Validate the dataset without loading models.")
    add_generation_arguments(parser)
    args = parser.parse_args()

    records = load_jsonl(args.data)[:args.limit]
    if not records:
        parser.error("--data must contain at least one evaluation record")
    if args.dry_run:
        print(json.dumps({"records": len(records), "metric": "rouge_l_char_f1", "mode": "dry-run"}))
        return

    base, tokenizer = load_base(args.model, load_in_4bit=args.load_in_4bit)
    base_score = mean_score(base, tokenizer, records, args)
    adapted = attach_adapter(base, args.adapter)
    adapter_score = mean_score(adapted, tokenizer, records, args)
    report = {
        "records": len(records),
        "model": args.model,
        "adapter": args.adapter,
        "metric": "rouge_l_char_f1",
        "decoding": "greedy",
        "load_in_4bit": args.load_in_4bit,
        "max_new_tokens": args.max_new_tokens,
        "max_prompt_tokens": args.max_prompt_tokens,
        "base_score": base_score,
        "adapter_score": adapter_score,
        "adapter_minus_base": adapter_score - base_score,
    }
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
