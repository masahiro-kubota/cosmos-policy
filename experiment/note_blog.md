# Cosmos Policyを動かしてみた

## はじめに

NVIDIAが2025年1月に発表した「**Cosmos**」シリーズの一つ、**Cosmos Policy**を動かしてみたので、その記録を残します。

Cosmos Policyは、世界モデル「Cosmos World Foundation Model」をベースにしたVisuomotor Policyで、ロボットが言語指示に従ってどのように動くべきかを予測します。

公式リポジトリ: https://github.com/nvidia-cosmos/cosmos-policy

論文: https://arxiv.org/abs/2501.12007

## Cosmos Policyとは

### アーキテクチャ概要

Cosmos Policyは、以下の要素で構成されています：

1. **言語エンコーダ (T5)**: 自然言語指示を埋め込みベクトルに変換
2. **画像エンコーダ (Cosmos Tokenizer)**: 観測画像をトークン化
3. **World Foundation Model (Diffusion Transformer)**: 将来の状態を予測
4. **Action Head**: World Modelから得られた特徴量をアクションに変換

特徴的なのは、**Action Chunking**という手法を使っていることです。1ステップずつアクションを出力するのではなく、16ステップ分のアクションをまとめて予測します。これにより、より滑らかで一貫性のある動作が可能になります。

### 何ができるの？

- 言語指示に従ったロボット操作
- 将来フレームの予測（Brain Visualization）
- 複数タスクへの汎化

## 環境構築

### 前提条件

- NVIDIA GPU（RTX 3090以上推奨、VRAM 24GB以上）
- Docker + NVIDIA Container Toolkit
- Python 3.10+

### セットアップ手順

公式リポジトリをクローンします：

```bash
git clone --recurse-submodules https://github.com/nvidia-cosmos/cosmos-policy.git
cd cosmos-policy
```

環境変数を設定：

```bash
# .bashrcまたは.zshrcに追記
export NGC_API_KEY="your_api_key_here"
export HF_TOKEN="your_huggingface_token_here"
export COSMOS_POLICY_PATH=/path/to/cosmos-policy
```

NGC API Keyは以下から取得できます：
https://org.ngc.nvidia.com/setup

Hugging Faceトークンは以下から：
https://huggingface.co/settings/tokens

### Dockerコンテナの起動

```bash
cd $COSMOS_POLICY_PATH
bash scripts/docker/launch_docker.sh
```

初回起動時は、必要な依存関係のインストールに時間がかかります。

## LIBEROベンチマークで評価

### LIBEROとは

LIBEROは、ロボットマニピュレーションのためのベンチマークスイートです。テーブル上での様々な操作タスク（物体の移動、開閉など）が含まれています。

4つのタスクスイートがあります：
- **LIBERO-Spatial**: 空間的な指示に焦点
- **LIBERO-Object**: 物体認識に焦点
- **LIBERO-Goal**: 目標達成に焦点
- **LIBERO-Long**: 長いシーケンスタスク

### 事前学習モデルのダウンロード

まず、HuggingFaceからモデルをダウンロードする必要があります。実行には**HuggingFace認証**が必要です。

```bash
# Dockerコンテナ内で実行
huggingface-cli login
```

### 評価スクリプトの実行

```bash
python cosmos_policy/experiments/robot/libero/run_single_task.py \
    task_suite=libero_spatial \
    task_idx=0 \
    n_eval=20 \
    save_video=true
```

主なパラメータ：
- `task_suite`: タスクスイート名（libero_spatial, libero_object, libero_goal, libero_100）
- `task_idx`: タスクインデックス（0-9）
- `n_eval`: 評価エピソード数
- `save_video`: ロールアウト動画を保存するか

### 初回実行時の注意点

初回実行時には、以下の処理が自動で行われます：

1. **T5言語モデルのダウンロード**
2. **Cosmos Tokenizerのダウンロード**
3. **RL8x8 Tokenizer 16xのダウンロード**
4. **Diffusion Transformer（124M）のダウンロード**
5. **Action Headのダウンロード**

全体で**約10GB**程度のダウンロードが発生するので、初回は時間がかかります。

## 実行結果

### タスク成功例

`libero_spatial`のタスク0「pick up the book and place it in the front compartment of the caddy」を実行した結果：

評価20エピソード中、**成功率85%**を達成しました。

生成された動画を見ると、ロボットが本を認識し、適切に掴んでcaddyの正しい位置に配置していることがわかります。

### Brain Visualization

Cosmos Policyの面白い機能として、**Brain Visualization**があります。これは、モデルが将来どのようなフレームを予測しているかを可視化する機能です。

有効にするには：

```bash
python cosmos_policy/experiments/robot/libero/run_single_task.py \
    task_suite=libero_spatial \
    task_idx=0 \
    n_eval=1 \
    save_video=true \
    save_brain_video=true \
    policy.brain_visualization_video=true
```

これにより、実際の動作と並行して、モデルが予測している将来の画像シーケンスを見ることができます。

### メモリ使用量

RTX 4090（24GB VRAM）での実行時：
- ピークVRAM使用量: **約7GB**
- 推論時: **約4.5GB**

思ったよりも軽量に動作しました。

## トラブルシューティング

### よくあるエラーと対処法

#### 1. T5の埋め込みでハングする

```
Loading T5 embeddings...
```

で止まる場合、Hugging Faceの認証が正しく設定されていない可能性があります。

解決策：
```bash
huggingface-cli login
# または環境変数を設定
export HF_TOKEN="your_token_here"
```

#### 2. Flash Attentionエラー

```
RuntimeError: Flash Attention only supports Ampere GPUs or newer
```

GPU がFlash Attentionをサポートしていない場合に発生します。

解決策：設定ファイルでFlash Attentionを無効にする

#### 3. CUDA out of memory

バッチサイズを下げるか、他のGPUプロセスを終了してから再実行してください。

## カスタムタスクを作成してみる

### BDDL形式でタスク定義

LIBEROでは、BDDL（Behavior Description Definition Language）形式でタスクを定義します。

```python
bddl_file_content = f"""
(define (problem tomato_task)
  (:domain behavior)
  (:objects
    tomato - object
    plate - object
    table - surface
  )
  (:init
    (ontop tomato table)
    (ontop plate table)
  )
  (:goal
    (ontop tomato plate)
  )
)
"""
```

### 実行例

カスタムタスク「トマトをお皿に移動する」を作成して実行：

```bash
python cosmos_policy/experiments/robot/libero/run_simple_eval.py \
    eval.task_instruction="put the tomato sauce on the plate" \
    save_video=true
```

単純なタスクでも、言語指示の自由度が高いのがCosmos Policyの魅力です。

## まとめ

### 良かった点

1. **環境構築が比較的容易**: Dockerベースでセットアップが楽
2. **言語指示の自由度**: 自然言語で様々な指示が可能
3. **Brain Visualization**: デバッグに非常に有用
4. **メモリ効率**: 24GB VRAMで快適に動作

### 改善の余地がある点

1. **初回ダウンロードが重い**: 10GB以上のモデルダウンロード
2. **ドキュメントがやや不足**: 複雑な設定のガイドが少ない
3. **カスタム環境の作成**: BDDL形式の学習コストがある

### 今後の展望

Cosmos Policyは、**World Model**をベースにしたVisuomotor Policyとして非常に興味深いアプローチです。

特に、将来フレームの予測を通じてアクションを生成するという発想は、従来の直接的なポリシーモデルとは異なる可能性を秘めています。

今後は：
- 実機ロボットへの適用
- カスタムタスクのファインチューニング
- 他のシミュレータ（Isaac Gymなど）への展開

などを試してみたいと思います。

## 参考リンク

- [Cosmos 公式ブログ](https://www.nvidia.com/ja-jp/about-nvidia/press-releases/2025/nvidia-cosmos/)
- [Cosmos Policy GitHub](https://github.com/nvidia-cosmos/cosmos-policy)
- [LIBERO Benchmark](https://lifelong-robot-learning.github.io/LIBERO/)
- [論文 (arXiv)](https://arxiv.org/abs/2501.12007)

