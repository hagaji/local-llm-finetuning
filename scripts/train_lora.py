#!/usr/bin/env python3
"""
LoRA (Low-Rank Adaptation) を使用したファインチューニングスクリプト

使用例:
    python scripts/train_lora.py \
        --model_name "google/gemma-2-2b" \
        --data_path "data/processed/train.jsonl" \
        --output_dir "models/checkpoints/gemma-2-2b-lora" \
        --num_epochs 3
"""

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="LoRAファインチューニング")
    parser.add_argument("--model_name", type=str, default="google/gemma-2-2b",
                        help="ベースモデル名 (HuggingFace)")
    parser.add_argument("--data_path", type=str, required=True,
                        help="学習データパス (.jsonl)")
    parser.add_argument("--output_dir", type=str, default="models/checkpoints/lora",
                        help="モデル出力ディレクトリ")
    parser.add_argument("--num_epochs", type=int, default=3,
                        help="エポック数")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="バッチサイズ")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                        help="学習率")
    parser.add_argument("--lora_r", type=int, default=8,
                        help="LoRAのランク")
    parser.add_argument("--lora_alpha", type=int, default=16,
                        help="LoRAのアルファ値")
    parser.add_argument("--lora_dropout", type=float, default=0.05,
                        help="LoRAのドロップアウト率")
    parser.add_argument("--max_length", type=int, default=512,
                        help="最大シーケンス長")
    parser.add_argument("--device", type=str, default="auto",
                        help="デバイス (auto, cuda, mps, cpu)")
    return parser.parse_args()


def get_device(device_arg):
    """最適なデバイスを取得"""
    if device_arg == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    return device_arg


def load_and_prepare_data(data_path, tokenizer, max_length):
    """データを読み込んで前処理"""
    logger.info(f"データを読み込み中: {data_path}")

    # JSONL形式でデータを読み込み
    dataset = load_dataset('json', data_files=data_path, split='train')

    def format_instruction(example):
        """instruction-output形式をプロンプトに変換"""
        prompt = f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['output']}"
        return {"text": prompt}

    # データセットを整形
    dataset = dataset.map(format_instruction)

    def tokenize_function(examples):
        """トークン化"""
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
    )

    logger.info(f"データ数: {len(tokenized_dataset)}")
    return tokenized_dataset


def main():
    args = parse_args()
    device = get_device(args.device)
    logger.info(f"使用デバイス: {device}")

    # 出力ディレクトリを作成
    os.makedirs(args.output_dir, exist_ok=True)

    # トークナイザーとモデルを読み込み
    logger.info(f"モデルを読み込み中: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # パディングトークンを設定
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device if device != "mps" else None,
    )

    # MPSの場合は手動でデバイス移動
    if device == "mps":
        model = model.to(device)

    # LoRA設定
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],  # Gemma/Llama用
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # LoRAモデルを準備
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # データを準備
    train_dataset = load_and_prepare_data(args.data_path, tokenizer, args.max_length)

    # 学習設定
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        fp16=device == "cuda",  # CUDAの場合のみFP16
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        evaluation_strategy="no",
        warmup_steps=50,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        report_to="none",  # W&Bを使う場合は "wandb"
    )

    # データコレクター
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    # 学習開始
    logger.info("学習を開始します...")
    trainer.train()

    # モデルを保存
    logger.info(f"モデルを保存中: {args.output_dir}")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # 設定を保存
    config = vars(args)
    with open(os.path.join(args.output_dir, "training_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    logger.info("学習完了!")


if __name__ == "__main__":
    main()
