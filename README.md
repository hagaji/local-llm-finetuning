# LLM ファインチューニング環境

このリポジトリは、ローカルでLLMのファインチューニング（Fine-tuning）を行うための環境です。

## 関連プロジェクト

- [ollama-local-llm](../local-llm) - ファインチューニング済みモデルの推論環境

## 概要

小規模なデータセットでLLMをファインチューニングし、特定のタスクやドメインに特化したモデルを作成します。

## サポートする手法

- **LoRA (Low-Rank Adaptation)**: メモリ効率的なファインチューニング
- **QLoRA**: 量子化されたLoRA（より少ないメモリで実行可能）
- **Full Fine-tuning**: 全パラメータの更新（大容量GPU必要）

## 必要な環境

### ハードウェア要件

- **最小構成**: 16GB RAM + Apple Silicon GPU (M1/M2/M3)
- **推奨構成**: 32GB+ RAM, NVIDIA GPU (12GB+ VRAM)
- **ストレージ**: 50GB以上の空き容量

### ソフトウェア要件

- Python 3.10+
- PyTorch 2.0+
- CUDA 11.8+ (NVIDIA GPUの場合)
- transformers, datasets, peft, bitsandbytes

## ディレクトリ構成

```
llm-finetuning/
├── README.md                 # このファイル
├── requirements.txt          # Python依存関係
├── .gitignore               # Git除外設定
├── configs/                 # 学習設定ファイル
│   ├── lora_config.yaml
│   └── qlora_config.yaml
├── scripts/                 # 学習スクリプト
│   ├── train_lora.py        # LoRAファインチューニング
│   ├── train_qlora.py       # QLoRAファインチューニング
│   ├── prepare_data.py      # データ前処理
│   └── convert_to_gguf.py   # GGUF形式へ変換（Ollama用）
├── data/                    # 学習データ（.gitignoreで除外）
│   ├── raw/                 # 生データ
│   └── processed/           # 前処理済みデータ
├── models/                  # 学習済みモデル（.gitignoreで除外）
│   ├── checkpoints/         # 学習チェックポイント
│   └── final/               # 最終モデル
├── notebooks/               # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_training_experiment.ipynb
│   └── 03_evaluation.ipynb
└── docs/                    # ドキュメント
    ├── quickstart.md
    └── best_practices.md
```

## クイックスタート

### 1. 環境構築

```bash
# 仮想環境を作成
python3 -m venv venv
source venv/bin/activate  # Windowsの場合: venv\Scripts\activate

# 依存関係をインストール
pip install -r requirements.txt
```

### 2. データ準備

学習データをJSON Lines形式で準備：

```json
{"instruction": "日本の首都は？", "output": "日本の首都は東京です。"}
{"instruction": "Pythonでリストを作るには？", "output": "Pythonでは[]を使ってリストを作成します。例: my_list = [1, 2, 3]"}
```

```bash
# データを配置
cp your_data.jsonl data/raw/

# データを前処理
python scripts/prepare_data.py --input data/raw/your_data.jsonl --output data/processed/
```

### 3. LoRAファインチューニング実行

```bash
# LoRAでファインチューニング
python scripts/train_lora.py \
  --model_name "google/gemma-2-2b" \
  --data_path "data/processed/train.jsonl" \
  --output_dir "models/checkpoints/gemma-2-2b-lora" \
  --num_epochs 3 \
  --batch_size 4
```

### 4. モデルをOllama形式に変換

```bash
# GGUF形式に変換してOllamaで使用可能に
python scripts/convert_to_gguf.py \
  --input_model "models/final/gemma-2-2b-lora" \
  --output_file "models/final/gemma-2-2b-custom.gguf"

# Ollamaにインポート
ollama create my-custom-model -f models/final/Modelfile
```

### 5. 推論環境で使用

```bash
# ollama-local-llmリポジトリに移動
cd ../local-llm

# カスタムモデルで推論
ollama run my-custom-model
```

## 推奨ベースモデル

### 軽量モデル（16GB RAMで学習可能）

- **google/gemma-2-2b**: 2B parameters, 優れた性能
- **microsoft/phi-3-mini**: 3.8B parameters, コンパクト
- **meta-llama/Llama-3.2-3B**: 3B parameters, 汎用性高い

### 中規模モデル（32GB+ RAM推奨）

- **meta-llama/Llama-3.2-7B**: 7B parameters
- **mistralai/Mistral-7B-v0.3**: 7B parameters
- **google/gemma-2-9b**: 9B parameters

## ファインチューニング手法の選択

| 手法 | メモリ使用量 | 学習速度 | 精度 | おすすめ用途 |
|------|------------|---------|------|-------------|
| **LoRA** | 中 | 速い | 高い | 一般的な用途 |
| **QLoRA** | 小 | 中程度 | 高い | メモリ制約がある場合 |
| **Full FT** | 大 | 遅い | 最高 | リソース潤沢な場合 |

## トラブルシューティング

### OOM (Out of Memory) エラー

```bash
# バッチサイズを減らす
python scripts/train_lora.py --batch_size 1 --gradient_accumulation_steps 4

# QLoRAを使用
python scripts/train_qlora.py  # 4bitや8bit量子化
```

### Apple Silicon (M1/M2/M3) での学習

```bash
# MPS (Metal Performance Shaders) を使用
export PYTORCH_ENABLE_MPS_FALLBACK=1
python scripts/train_lora.py --device mps
```

## ベストプラクティス

1. **小さく始める**: まず100-1000サンプルで実験
2. **評価セットを用意**: 過学習を検出するため
3. **学習率を調整**: 一般的に 1e-4 ~ 5e-5 が適切
4. **チェックポイントを保存**: 定期的に保存して最良モデルを選択
5. **データ品質が最重要**: 量より質

## 次のステップ

1. [クイックスタートガイド](docs/quickstart.md)を読む
2. サンプルデータでファインチューニングを試す
3. 独自のデータセットを準備
4. ハイパーパラメータをチューニング
5. 評価と反復改善

## 参考資料

- [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft)
- [LoRA論文](https://arxiv.org/abs/2106.09685)
- [QLoRA論文](https://arxiv.org/abs/2305.14314)

## ライセンス

MIT License

---

**Note**: このリポジトリは学習・実験目的です。本番環境での使用前に十分なテストを行ってください。
