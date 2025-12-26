# クイックスタートガイド

このガイドでは、最小限のステップでファインチューニングを体験できます。

## 前提条件

- Python 3.10以上
- 16GB以上のRAM
- 50GB以上の空きストレージ

## ステップ1: 環境構築

```bash
# リポジトリに移動
cd llm-finetuning

# 仮想環境を作成
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 依存関係をインストール
pip install -r requirements.txt
```

## ステップ2: サンプルデータの準備

まず、簡単なサンプルデータを作成します。

`data/raw/sample.jsonl` を作成:

```json
{"instruction": "日本の首都は？", "output": "日本の首都は東京です。"}
{"instruction": "Pythonでリストを作成する方法は？", "output": "Pythonでは角括弧[]を使ってリストを作成します。例: my_list = [1, 2, 3]"}
{"instruction": "機械学習とは何ですか？", "output": "機械学習は、データからパターンを学習し、予測や判断を行うAI技術です。"}
{"instruction": "ファインチューニングの目的は？", "output": "ファインチューニングは、事前学習済みモデルを特定のタスクやドメインに適応させることです。"}
{"instruction": "LoRAとは？", "output": "LoRA（Low-Rank Adaptation）は、パラメータの一部のみを更新する効率的なファインチューニング手法です。"}
```

実際のファインチューニングには100サンプル以上を推奨します。

## ステップ3: データの前処理

```bash
python scripts/prepare_data.py \
  --input data/raw/sample.jsonl \
  --output data/processed/ \
  --split_ratio 0.8
```

出力:
- `data/processed/train.jsonl` - 訓練データ
- `data/processed/validation.jsonl` - 検証データ

## ステップ4: ファインチューニング実行

### 軽量モデルでテスト（推奨: 初回）

```bash
python scripts/train_lora.py \
  --model_name "google/gemma-2-2b" \
  --data_path "data/processed/train.jsonl" \
  --output_dir "models/checkpoints/gemma-2b-sample" \
  --num_epochs 3 \
  --batch_size 2 \
  --learning_rate 2e-4
```

**注意**: 初回実行時は、モデルのダウンロードに時間がかかります（約5GB）。

### Apple Silicon (M1/M2/M3) の場合

```bash
python scripts/train_lora.py \
  --model_name "google/gemma-2-2b" \
  --data_path "data/processed/train.jsonl" \
  --output_dir "models/checkpoints/gemma-2b-sample" \
  --num_epochs 3 \
  --batch_size 2 \
  --device mps
```

### メモリ不足の場合

```bash
# バッチサイズを1に
python scripts/train_lora.py \
  --model_name "google/gemma-2-2b" \
  --data_path "data/processed/train.jsonl" \
  --output_dir "models/checkpoints/gemma-2b-sample" \
  --num_epochs 3 \
  --batch_size 1
```

## ステップ5: 学習済みモデルのテスト

```python
# test_model.py
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

# ベースモデルとLoRAアダプターを読み込み
model_name = "google/gemma-2-2b"
adapter_path = "models/checkpoints/gemma-2b-sample"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)
model = PeftModel.from_pretrained(model, adapter_path)

# テスト
prompt = "### Instruction:\nLoRAとは？\n\n### Response:\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_length=200)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

```bash
python test_model.py
```

## ステップ6: Ollama形式に変換（オプション）

学習したモデルをOllamaで使用する場合:

```bash
# GGUF形式に変換
python scripts/convert_to_gguf.py \
  --input_model "models/checkpoints/gemma-2b-sample" \
  --output_file "models/final/gemma-2b-custom.gguf"

# Modelfileを作成
cat > models/final/Modelfile <<EOF
FROM ./gemma-2b-custom.gguf
TEMPLATE """### Instruction:
{{ .Prompt }}

### Response:
"""
PARAMETER temperature 0.7
PARAMETER top_p 0.9
EOF

# Ollamaにインポート
ollama create gemma-custom -f models/final/Modelfile

# テスト
ollama run gemma-custom "LoRAとは？"
```

## 次のステップ

1. **より多くのデータで学習**: 100-1000サンプルを用意
2. **ハイパーパラメータのチューニング**: 学習率、エポック数を調整
3. **評価**: 検証データで性能を測定
4. **本番適用**: ollama-local-llmで推論

## トラブルシューティング

### OOM (Out of Memory) エラー

```bash
# バッチサイズを小さく
--batch_size 1

# またはQLoRAを使用（後述）
python scripts/train_qlora.py
```

### 学習が進まない

- 学習率を調整: `--learning_rate 1e-4` または `5e-5`
- データ品質を確認: 正しい形式か？
- エポック数を増やす: `--num_epochs 5`

### GPUが認識されない

```bash
# PyTorchのGPU確認
python -c "import torch; print(torch.cuda.is_available())"

# MPS (Apple Silicon) 確認
python -c "import torch; print(torch.backends.mps.is_available())"
```

## 参考資料

- [ベストプラクティス](best_practices.md)
- [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft)
- [元の推論リポジトリ](../../local-llm)
