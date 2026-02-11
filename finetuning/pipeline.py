"""
LoRA fine-tuning pipeline (refactored as importable library).
Adapted from Project 02.03. Exposes run_training() for the FastAPI wrapper.
"""

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer


# ---------------------------------------------------------------------------
# Config dataclass (replaces argparse)
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    data: str = "sample_data.jsonl"
    output: str = "/data/outputs"
    epochs: int = 3
    lr: float = 2e-4
    batch_size: int = 2
    grad_accum: int = 4
    max_seq_len: int = 512
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    eval_split: float = 0.1
    seed: int = 42
    qlora: bool = False
    mlflow_experiment: str = "lora-finetune"
    mlflow_tracking_uri: str = "file:///data/mlruns"


@dataclass
class TrainingResult:
    status: str = "completed"
    eval_loss: float = 0.0
    eval_perplexity: float = 0.0
    adapter_dir: str = ""
    samples: list[dict] = field(default_factory=list)
    error: str = ""


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "instruction" not in record or "response" not in record:
                continue
            records.append(record)
    if not records:
        raise ValueError("No valid records found in dataset")
    return records


def compute_dataset_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def format_chat(example: dict, tokenizer) -> str:
    messages = [
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def setup_model_and_tokenizer(model_name: str, qlora: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"device_map": "auto"}
    if qlora:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    return model, tokenizer


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def generate_samples(model, tokenizer, eval_records: list[dict], n: int = 5) -> list[dict]:
    model.eval()
    samples = random.sample(eval_records, min(n, len(eval_records)))
    results = []
    for sample in samples:
        messages = [{"role": "user", "content": sample["instruction"]}]
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7, do_sample=True, pad_token_id=tokenizer.pad_token_id)
        generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        results.append({"instruction": sample["instruction"], "expected": sample["response"], "generated": generated.strip()})
    return results


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def run_training(config: TrainingConfig, log_callback=None) -> TrainingResult:
    """Run the full LoRA fine-tuning pipeline. Returns TrainingResult."""
    try:
        set_seed(config.seed)

        if log_callback:
            log_callback("Setting up MLflow tracking...")
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        mlflow.set_experiment(config.mlflow_experiment)

        data_path = Path(config.data)
        if not data_path.exists():
            return TrainingResult(status="failed", error=f"Dataset not found: {data_path}")

        records = load_jsonl(data_path)
        dataset_hash = compute_dataset_hash(data_path)

        if log_callback:
            log_callback(f"Loaded {len(records)} examples, hash: {dataset_hash[:12]}...")

        random.seed(config.seed)
        random.shuffle(records)
        split_idx = max(1, int(len(records) * (1 - config.eval_split)))
        train_records = records[:split_idx]
        eval_records = records[split_idx:]

        if log_callback:
            log_callback(f"Train: {len(train_records)}, Eval: {len(eval_records)}")
            log_callback(f"Loading model: {config.model}...")

        model, tokenizer = setup_model_and_tokenizer(config.model, qlora=config.qlora)

        train_texts = [format_chat(r, tokenizer) for r in train_records]
        eval_texts = [format_chat(r, tokenizer) for r in eval_records]
        train_dataset = Dataset.from_dict({"text": train_texts})
        eval_dataset = Dataset.from_dict({"text": eval_texts})

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=config.lora_rank,
            lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout,
            target_modules=["q_proj", "v_proj"], bias="none",
        )

        output_dir = Path(config.output)
        training_args = SFTConfig(
            output_dir=str(output_dir / "checkpoints"),
            num_train_epochs=config.epochs,
            per_device_train_batch_size=config.batch_size,
            per_device_eval_batch_size=config.batch_size,
            gradient_accumulation_steps=config.grad_accum,
            learning_rate=config.lr,
            lr_scheduler_type="cosine", warmup_ratio=0.1,
            fp16=not config.qlora, bf16=False,
            logging_steps=5, eval_strategy="epoch",
            save_strategy="epoch", save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="eval_loss",
            max_length=config.max_seq_len, dataset_text_field="text",
            report_to=["mlflow"], seed=config.seed,
        )

        trainer = SFTTrainer(
            model=model, args=training_args,
            train_dataset=train_dataset, eval_dataset=eval_dataset,
            peft_config=lora_config, processing_class=tokenizer,
        )

        if log_callback:
            trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in trainer.model.parameters())
            log_callback(f"LoRA: {trainable:,} trainable / {total:,} total ({100*trainable/total:.2f}%)")
            log_callback("Training started...")

        with mlflow.start_run():
            mlflow.log_param("dataset_hash", dataset_hash)
            mlflow.log_param("base_model", config.model)
            mlflow.log_param("lora_rank", config.lora_rank)

            trainer.train()

            eval_results = trainer.evaluate()
            eval_loss = eval_results["eval_loss"]
            perplexity = math.exp(eval_loss)
            mlflow.log_metric("eval_perplexity", perplexity)

            if log_callback:
                log_callback(f"Eval loss: {eval_loss:.4f}, Perplexity: {perplexity:.2f}")

            samples = generate_samples(trainer.model, tokenizer, eval_records)

            # Save adapter
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            adapter_dir = output_dir / f"adapter_{timestamp}"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            trainer.model.save_pretrained(adapter_dir)
            trainer.processing_class.save_pretrained(adapter_dir)

            metadata = {
                "base_model": config.model,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "dataset_hash_sha256": dataset_hash,
                "eval_loss": eval_loss,
                "eval_perplexity": perplexity,
            }
            (adapter_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2))
            mlflow.log_artifacts(str(adapter_dir), "adapter")

            if log_callback:
                log_callback(f"Adapter saved to: {adapter_dir}")

        return TrainingResult(
            status="completed", eval_loss=eval_loss,
            eval_perplexity=perplexity, adapter_dir=str(adapter_dir),
            samples=samples,
        )

    except Exception as e:
        return TrainingResult(status="failed", error=str(e))
