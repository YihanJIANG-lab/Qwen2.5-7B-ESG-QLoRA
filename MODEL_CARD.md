# ESG QLoRA model card

| Field | Value |
| --- | --- |
| Base model | Qwen/Qwen2.5-7B-Instruct |
| Task | Chinese ESG question answering |
| Adaptation | Supervised fine-tuning with QLoRA |
| Training instruction source | VeritasCarbon CoDE-QA |
| Base model license | Apache-2.0 |
| Artifacts in this repository | Standalone code, synthetic examples, historical aggregate evaluations |

This card documents the historical adapter. Use the [inference command](README.md#run-inference) with a compatible adapter that you have permission to use. [Base model](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

## Intended use

The model was developed to explore answering Chinese-language questions about corporate sustainability disclosures, emissions accounting, and related ESG topics. Review generated claims against the original document before use. Use the model for research and prototyping. Treat regulatory, investment, and assurance judgments as tasks for qualified reviewers using primary evidence.

## Training

The original Unsloth run fine-tuned Qwen2.5-7B-Instruct with 4-bit QLoRA, LoRA rank 16, alpha 32, dropout 0.1, and a maximum sequence length of 2,048 tokens. It used English Alpaca prompt delimiters around Chinese instructions and ran for three epochs and 4,992 optimizer steps.

The filtered pool was shuffled by record with seed 42 and split into 26,619 training, 1,565 validation, and 3,131 test records. The published dataset has 35,009 examples and contains a different release representation. The exact filtering and input reconstruction from that release still need verification. [Pinned upstream release](https://huggingface.co/datasets/Yihan-JIANG/VeritasCarbon-ESG-35K/tree/6c1a454afc94adb7c23c9831a8cc4c8b0c122c02)

## Evaluation

- **Automatic metrics.** The historical experiment evaluated 1,000 questions from the in-domain test split using the instruction field as the generation input. It used the default `rouge-score` tokenizer, which filters out Chinese characters, character-tokenized BLEU-4, and BERTScore F1 with `bert-base-chinese`. The original ROUGE-L warrants particular caution for Chinese responses.
- **Teacher assessment.** Qwen2-72B-Instruct scored 100 sampled questions per model on accuracy, faithfulness, completeness, domain relevance, and fluency. The overall score is the unweighted mean of those five dimensions. The QLoRA model scored 3.316 out of 5 versus 3.226 for the base and 3.190 for the full-fine-tuning comparison. The `partial` label applied to 99 of 100 QLoRA answers.
- **Factual accuracy.** The historical numeric-overlap check awarded full credit to responses without numbers and cannot establish factual correctness. Evaluating grounding requires checking answers against source evidence.
- **Generalization.** The record-level split permits records from the same source report in different partitions. A report-level holdout with evidence-backed references would test generalization more directly.
- **Standalone evaluator.** The packaged evaluator uses character-level ROUGE-L and deterministic decoding. Compare runs from this evaluator under shared settings and treat its scores separately from the historical table.

The table in the README and the [machine-readable historical results](results/historical_eval.json) preserve the archived scores.
