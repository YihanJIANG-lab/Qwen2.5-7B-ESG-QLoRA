"""Generate an ESG answer with the base model or a LoRA adapter."""

import argparse

from .data import format_alpaca_prompt

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def add_generation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=BASE_MODEL, help="Base model ID or local directory.")
    parser.add_argument("--max-new-tokens", type=positive_int, default=512)
    parser.add_argument("--max-prompt-tokens", type=positive_int, default=1536)
    parser.add_argument("--load-in-4bit", action="store_true", help="Use NF4 on a CUDA GPU.")


def load_base(model_id: str, *, load_in_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cuda = torch.cuda.is_available()
    if load_in_4bit and not cuda:
        raise ValueError("--load-in-4bit requires a CUDA GPU")

    dtype = torch.float32
    options = {}
    if cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        options["device_map"] = "auto"
    if load_in_4bit:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **options)
    return model.eval(), tokenizer


def attach_adapter(base_model, adapter: str):
    from peft import PeftModel

    # The base is explicit because historical adapter configs may name a local path.
    return PeftModel.from_pretrained(base_model, adapter, is_trainable=False).eval()


def generate_answer(
    model,
    tokenizer,
    record: dict[str, str],
    *,
    max_new_tokens: int,
    max_prompt_tokens: int,
) -> str:
    import torch

    prompt = format_alpaca_prompt(record, include_output=False)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        return_token_type_ids=False,
        truncation=True,
        max_length=max_prompt_tokens,
    ).to(model.device)
    prompt_length = inputs["input_ids"].shape[-1]
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    with torch.inference_mode():
        sequences = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_token_id,
        )
    return tokenizer.decode(sequences[0, prompt_length:], skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction", required=True, help="ESG question or task.")
    parser.add_argument("--context", default="", help="Optional evidence or report excerpt.")
    parser.add_argument("--adapter", help="Local PEFT adapter directory or Hugging Face model ID.")
    parser.add_argument("--dry-run", action="store_true", help="Print the Alpaca prompt only.")
    add_generation_arguments(parser)
    args = parser.parse_args()
    if not args.instruction.strip():
        parser.error("--instruction must contain text")
    record = {"instruction": args.instruction, "input": args.context}
    if args.dry_run:
        print(format_alpaca_prompt(record, include_output=False))
        return
    model, tokenizer = load_base(args.model, load_in_4bit=args.load_in_4bit)
    if args.adapter:
        model = attach_adapter(model, args.adapter)
    answer = generate_answer(
        model,
        tokenizer,
        record,
        max_new_tokens=args.max_new_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
    )
    print(answer)


if __name__ == "__main__":
    main()
