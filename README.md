# Qwen2.5-7B-ESG-QLoRA

QLoRA fine-tuning of Qwen2.5-7B-Instruct for Chinese ESG question answering. This repository packages the CoDE-QA experiment from VeritasCarbon, with standalone training, inference, evaluation, and historical results. [VeritasCarbon](https://github.com/YihanJIANG-lab/VeritasCarbon-VLDB2027) · [Model card](MODEL_CARD.md)

## Historical results

The original QLoRA run trained on 26,619 examples from a filtered pool of 31,315 CoDE-QA records. It used rank 16, alpha 32, dropout 0.1, a 2,048-token limit, and three epochs totaling 4,992 steps.

| Model | ROUGE-L | BLEU-4 | BERTScore F1 | Teacher overall / 5 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 0.2018 | 0.1099 | 0.6993 | 3.226 |
| ESG QLoRA | 0.2282 | 0.1214 | 0.7244 | 3.316 |
| ESG full fine-tuning | 0.2354 | 0.1225 | 0.7223 | 3.190 |

Automatic scores are from 1,000 in-domain questions held out by record. Qwen2-72B-Instruct judged 100 sampled answers per model and labeled 99 QLoRA answers partial. These results measure agreement with references and model-judged answer quality on this test set. Generalization to unseen reports and factual accuracy require separate validation. [Aggregate data](results/historical_eval.json) · [Evaluation details](MODEL_CARD.md#evaluation)

## Run locally

Use Python 3.10 or later. Training requires one visible CUDA GPU with native BF16 support. Use a CUDA-enabled PyTorch build for training and 4-bit inference.

```sh
python -m pip install -r requirements.txt
python -m esg_qlora.train --data examples/synthetic.jsonl --output-dir runs/demo --dry-run
```

The dry run checks the JSONL and training configuration without loading model weights. Each record has an `instruction`, an optional `input` for context, and a reference `output`. The bundled examples are synthetic and intended for checking the workflow.

### Train

Use a JSONL file you have permission to train on.

```sh
python -m esg_qlora.train \
  --data train-qa.jsonl \
  --config configs/qlora.json \
  --output-dir runs/esg
```

The trainer saves the LoRA adapter to `runs/esg/adapter`. Use `--resume` with the same data and configuration to continue the latest Trainer checkpoint. The original run used Unsloth. This entry point uses Transformers, PEFT, and bitsandbytes with the historical training parameters recorded in the configuration.

### Run inference

Supply a local adapter directory from training or an adapter you have access to. The model loader uses the supplied or default base independently of the base path stored by PEFT.

```sh
python -m esg_qlora.infer \
  --instruction '范围一与范围二温室气体排放的区别是什么？' \
  --adapter runs/esg/adapter \
  --load-in-4bit
```

Omit `--adapter` to run the original base with the same prompt. Use `--context` to supply a report excerpt or `--model` to specify a local copy of the base.

### Compare on held-out questions

```sh
python -m esg_qlora.evaluate \
  --data held-out-qa.jsonl \
  --adapter runs/esg/adapter \
  --limit 100 \
  --output runs/esg/evaluation.json \
  --load-in-4bit
```

Use a test file held out from training and checkpoint selection. To evaluate performance on unseen reports, hold out entire source reports before training. The standalone evaluator uses deterministic decoding and character-level ROUGE-L, with its own metric and decoding settings.

## Data and attribution

The upstream VeritasCarbon-ESG-35K release contains 35,009 records and is labeled CC BY-SA 4.0. It is a reference for the data origin. Reconstructing the exact 31,315-record historical input from that release remains unverified. The archived adapter and experiment inputs are stored separately. [Pinned dataset revision](https://huggingface.co/datasets/Yihan-JIANG/VeritasCarbon-ESG-35K/tree/6c1a454afc94adb7c23c9831a8cc4c8b0c122c02) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Credit Yihan Jiang, Fei Peng, Kok Sin Woon, Qianping Ren, Yichang Xu, and Yujing Yang for *VeritasCarbon: Scalable and Traceable Instruction Data Generation for ESG Domains*. The software uses MIT, and the Qwen2.5-7B-Instruct base uses Apache-2.0. [Upstream citation](https://github.com/YihanJIANG-lab/VeritasCarbon-VLDB2027#citation) · [MIT license](LICENSE) · [Qwen license](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/LICENSE)
