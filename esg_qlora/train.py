"""Train an ESG QLoRA adapter with Transformers, PEFT, and bitsandbytes."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from .data import format_alpaca_prompt, load_jsonl, train_val_test_split


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "qlora.json"


@dataclass(frozen=True)
class TrainingConfig:
    base_model: str
    max_length: int
    seed: int
    validation_ratio: float
    test_ratio: float
    epochs: int
    train_batch_size: int
    eval_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    warmup_steps: int
    logging_steps: int
    checkpoint_steps: int
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: list[str]


def train(config, train_records, val_records, output_dir, resume, summary):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError(
            "Training requires one visible CUDA GPU with native BF16 support. "
            "Select a GPU with CUDA_VISIBLE_DEVICES."
        )

    checkpoint = get_last_checkpoint(str(output_dir)) if resume and output_dir.is_dir() else None
    if resume and checkpoint is None:
        raise ValueError(f"No Trainer checkpoint found in {output_dir}")
    if not resume and output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"Choose an empty output directory or use --resume: {output_dir}")

    set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": torch.cuda.current_device()},
    )
    model.config.use_cache = False
    checkpoint_options = {"use_reentrant": False}
    model = prepare_model_for_kbit_training(
        model,
        gradient_checkpointing_kwargs=checkpoint_options,
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
            bias="none",
        ),
    )

    def tokenize_batch(batch):
        tokens = tokenizer(batch["text"], truncation=True, max_length=config.max_length)
        # Preserve the original full-sequence loss. The collator masks padding.
        tokens["labels"] = [ids.copy() for ids in tokens["input_ids"]]
        return tokens

    train_data = Dataset.from_dict({"text": [format_alpaca_prompt(row) for row in train_records]})
    val_data = Dataset.from_dict({"text": [format_alpaca_prompt(row) for row in val_records]})
    train_data = train_data.map(tokenize_batch, batched=True, remove_columns=["text"])
    val_data = val_data.map(tokenize_batch, batched=True, remove_columns=["text"])
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs=checkpoint_options,
        logging_steps=config.logging_steps,
        eval_strategy="steps",
        eval_steps=config.checkpoint_steps,
        save_steps=config.checkpoint_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        label_names=["labels"],
        seed=config.seed,
        data_seed=config.seed,
        report_to="none",
        dataloader_pin_memory=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
    )
    result = trainer.train(resume_from_checkpoint=checkpoint)
    validation = trainer.evaluate()

    adapter_dir = output_dir / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    summary.update(
        total_steps=result.global_step,
        train_loss=result.training_loss,
        validation_loss=validation["eval_loss"],
    )
    (output_dir / "training_result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Adapter saved to {adapter_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Alpaca JSONL dataset")
    parser.add_argument("--output-dir", type=Path, required=True, help="Local training run directory")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print split counts")
    parser.add_argument("--resume", action="store_true", help="Continue the latest Trainer checkpoint")
    args = parser.parse_args()

    try:
        config = TrainingConfig(**json.loads(args.config.read_text(encoding="utf-8")))
        records = load_jsonl(args.data)
        train_records, val_records, test_records = train_val_test_split(
            records,
            val_ratio=config.validation_ratio,
            test_ratio=config.test_ratio,
            seed=config.seed,
        )
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    summary = {
        "training_backend": "transformers_peft_bitsandbytes",
        "config": asdict(config),
        "split_sizes": {
            "train": len(train_records),
            "validation": len(val_records),
            "test": len(test_records),
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    if not args.dry_run:
        try:
            train(config, train_records, val_records, args.output_dir, args.resume, summary)
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
