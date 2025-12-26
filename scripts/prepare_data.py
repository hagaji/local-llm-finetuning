#!/usr/bin/env python3
"""
データ前処理スクリプト

データをJSONL形式に変換し、train/validationに分割します。

入力形式例:
    {"instruction": "質問文", "output": "回答文"}

使用例:
    python scripts/prepare_data.py \
        --input data/raw/my_data.jsonl \
        --output data/processed/ \
        --split_ratio 0.9
"""

import argparse
import json
import random
from pathlib import Path
from typing import List, Dict


def parse_args():
    parser = argparse.ArgumentParser(description="データ前処理")
    parser.add_argument("--input", type=str, required=True,
                        help="入力ファイルパス (.jsonl)")
    parser.add_argument("--output", type=str, default="data/processed/",
                        help="出力ディレクトリ")
    parser.add_argument("--split_ratio", type=float, default=0.9,
                        help="訓練データの割合 (0-1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="ランダムシード")
    return parser.parse_args()


def load_jsonl(file_path: str) -> List[Dict]:
    """JSONL形式のファイルを読み込み"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: List[Dict], file_path: str):
    """JSONL形式でファイルに保存"""
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def validate_data(data: List[Dict]) -> bool:
    """データ形式を検証"""
    required_keys = {'instruction', 'output'}
    for i, item in enumerate(data):
        if not all(key in item for key in required_keys):
            print(f"警告: {i+1}行目に必須キー (instruction, output) が不足しています")
            return False
        if not item['instruction'].strip() or not item['output'].strip():
            print(f"警告: {i+1}行目に空の値があります")
            return False
    return True


def main():
    args = parse_args()
    random.seed(args.seed)

    # データを読み込み
    print(f"データを読み込み中: {args.input}")
    data = load_jsonl(args.input)
    print(f"データ数: {len(data)}")

    # データ検証
    if not validate_data(data):
        print("エラー: データ形式が不正です")
        return

    # データをシャッフル
    random.shuffle(data)

    # Train/Validationに分割
    split_idx = int(len(data) * args.split_ratio)
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    print(f"訓練データ: {len(train_data)}")
    print(f"検証データ: {len(val_data)}")

    # 出力ディレクトリを作成
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "validation.jsonl"

    save_jsonl(train_data, train_path)
    save_jsonl(val_data, val_path)

    print(f"\n保存完了:")
    print(f"  訓練データ: {train_path}")
    print(f"  検証データ: {val_path}")

    # サンプルを表示
    print("\n=== サンプルデータ ===")
    print(json.dumps(train_data[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
