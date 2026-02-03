# Cosmos Policy を SSH接続のサーバー (Headless) で動かすまでの道のり

NVIDIAの [Cosmos Policy](https://github.com/NVlabs/cosmos-policy) を試そうとした際に、環境構築でいくつかハマりポイントがあったのでメモとして残します。
特に、**Git Submoduleの管理** と **Headless環境（ディスプレイのないサーバー）でのDocker実行** についてまとめています。

## 1. Git Submodule の URL を変更する

リポジトリをフォークして管理したい場合、サブモジュールの参照先も自分のフォークに変更する必要があります。
`.gitmodules` ファイルを直接編集してURLを書き換えただけでは反映されず、以下の手順が必要でした。

### 手順

1.  `.gitmodules` の `url` を編集する。
2.  変更を `.git/config` に反映させる。
    ```bash
    git submodule sync
    ```
3.  変更後のURLから最新のデータを取得して同期する。
    ```bash
    git submodule update --init --recursive
    ```

これで、`cosmos-policy` などのサブモジュールが正しく自分のリポジトリを参照するようになります。

## 2. Docker での環境構築 (Headless対応)

### データセットの準備

LIBEROなどの評価を行うには、事前にデータセットをダウンロードしておく必要があります。
コンテナ起動前にホスト側でダウンロードしておくと、データを永続化できて便利です。

```bash
# データセット用のディレクトリを作成
mkdir -p datasets/LIBERO-Cosmos-Policy

# Hugging Face からダウンロード
hf download nvidia/LIBERO-Cosmos-Policy --repo-type dataset --local-dir datasets/LIBERO-Cosmos-Policy
```

### Docker 起動コマンドの調整

ダウンロードしたデータセットをコンテナ内にマウントします。

```bash
# 事前にホスト側で xhost +local:root を実行しておくこと
# 注意: --rm を外しているため、不要になったら docker rm cosmos-policy で削除してください
docker run \
  -u root \
  --name cosmos-policy \
  -e HOST_USER_ID=$(id -u) \
  -e HOST_GROUP_ID=$(id -g) \
  -v $HOME/.cache:/home/cosmos/.cache \
  -v $(pwd):/workspace \
  -v $(pwd)/datasets:/workspace/datasets \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -e DISPLAY=$DISPLAY \
  --gpus all \
  --ipc=host \
  -it \
  -w /workspace \
  --entrypoint bash \
  cosmos-policy

# コンテナを停止して削除する場合
# docker stop cosmos-policy && docker rm cosmos-policy
```

### 仮想ディスプレイ (Xvfb) の導入

SSH先には物理ディスプレイがない場合、以下の2つのアプローチがあります。

#### A案: HDMIダミープラグを使う (推奨)

もしサーバーにHDMIダミープラグ（エミュレータ）が刺さっている場合、ホスト側のXサーバーをそのまま利用するのが最もパフォーマンスが良いです。

1.  **ホスト側でアクセス許可**: `xhost +local:root`
2.  **Docker起動オプションに追加**:
    ```bash
    -v /tmp/.X11-unix:/tmp/.X11-unix
    -e DISPLAY=$DISPLAY
    ```
    これでコンテナ内のアプリがホストのGPUを使って直接描画できます。

#### B案: Xvfbを使う (ダミープラグがない場合)

物理的なディスプレイ環境が一切ない場合は、ソフトウェア的に画面をエミュレートします。

1.  **コンテナ内で Xvfb をインストール**
    ```bash
    apt-get update && apt-get install -y xvfb
    ```

2.  **`xvfb-run` を経由して Python スクリプトを実行**
    ```bash
    xvfb-run -a python cosmos_policy/experiments/robot/libero/run_libero_eval.py ...
    ```

## 3. コンテナ内でのセットアップと実行

コンテナに入ったら、まず依存ライブラリをインストールします。

```bash
uv sync --extra cu128 --group libero --python 3.10
```

### Hugging Face 認証

Cosmos Policy のモデル (`nvidia/Cosmos-Predict2-2B-Video2World` など) は Gated Model となっており、事前の利用規約への同意と認証トークンが必要です。

1.  Webブラウザで [モデルページ](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Video2World) にアクセスし、規約に同意する。
2.  コンテナ内で仮想環境をアクティベートし、ログインコマンドを実行する。

```bash
source .venv/bin/activate
hf auth login
```
※ トークン入力が求められます。Read権限以上のトークンを使用してください。

### 動作確認 (LIBERO評価)

実際にシミュレータを動かして描画と推論ができるか確認します。
初回はモデル（約2Bパラメータ）のダウンロードが走ります。
※ テスト用に試行回数 (`--num_trials_per_task`) を 1 に減らしています。

```bash
uv run --extra cu128 --group libero --python 3.10 \
  python -m cosmos_policy.experiments.robot.libero.run_libero_eval \
    --config cosmos_predict2_2b_480p_libero__inference_only \
    --ckpt_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
    --config_file cosmos_policy/config/config.py \
    --dataset_stats_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json \
    --t5_text_embeddings_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl \
    --task_suite_name libero_10 \
    --available_gpus "0" \
    --num_trials_per_task 1
```

これがエラーなく完走すれば、HDMIダミープラグ経由でのGPU描画も含めて環境構築は成功です！

> [!TIP]
> **初回実行時の注意:** `torch.compile` によるカーネルコンパイルが発生し、ログ出力が数分間止まったように見えることがあります。フリーズとの区別がつかないため、コンパイル進捗を表示したい場合は以下の環境変数を設定してください：
> ```bash
> TORCHINDUCTOR_VERBOSE=1 uv run --extra cu128 --group libero ...
> ```
> 2回目以降はキャッシュが効くため、この待ち時間はスキップされます。

### 実行結果の確認

画面には何も表示されませんが、評価中の動画（ロールアウト結果）が保存されています。

```
cosmos-policy/rollouts/YYYY_MM_DD/
```

- 各エピソードの動画ファイル (`.mp4`) が保存されます。
- ファイル名に実行日時、エピソード番号、成功有無 (`success=True/False`)、タスク名が含まれます。
### なぜ動画が保存されるのか？（スクリプト解説）

実行した `run_libero_eval.py` は、単に推論するだけでなく、以下のような流れでシミュレーション評価全体を管理しています。

1.  **環境設定とモデル読み込み**:
    最初に `PolicyEvalConfig` に基づいて、Cosmos Policy の学習済みモデル (`ckpt_path`) と LIBERO のタスクスイート (`task_suite_name`) をセットアップします。

2.  **タスクループ (`run_task`)**:
    指定されたベンチマーク（例: `libero_10`）に含まれる各タスク（「トマトスープをバスケットに入れる」など）を順番に処理します。

3.  **エピソードループ**:
    各タスクにつき、指定回数 (`--num_trials_per_task`) だけ試行（エピソード）を繰り返します。

    *   **ロールアウト (`run_episode`)**:
        ロボットが環境内で行動し、推論ループを回します。
        ```python
        while not done:
            # 1. 現在の観測画像の取得
            observation = prepare_observation(obs, resize_size, cfg.flip_images)
            replay_images.append(observation["primary_image"])  # 画像をメモリに保存
            
            # 2. モデルによる行動生成
            action = get_action(...)
            
            # 3. シミュレータで行動実行
            obs, reward, done, info = env.step(action)
        ```
    
    *   **動画保存**:
        エピソード終了時（成功またはタイムアウト）、メモリに溜まったフレーム画像 (`replay_images`) を動画ファイルとして書き出します。
        
        ```python
        # run_libero_eval.py:718
        save_rollout_video(
            replay_images,
            total_episodes,
            success=success,
            task_description=task_description,
            ...
        )
        ```
        これが `rollouts/` 以下の大量のMP4ファイルの正体です。

今回は `libero_10` (10タスク) で `num_trials` を 1 にしたため、合計 10本の動画が生成されました。
デフォルト（50回試行）だと 10タスク × 50回 = 500本 の動画が生成されることになります。

### 【応用編】ロボットが思い描く「未来」を覗き見る

Cosmos Policy は動画生成モデルをベースにしているため、**「ロボットが次にどうなると予測しているか（未来予測）」** を動画として出力することができます。
論文では「Future State Prediction」として紹介されていますが、ドキュメント (`LIBERO.md`) にはデフォルトで `False` に設定されている記載しかありません。

今回、コードを解析して **未来予測付きの動画を生成する隠しコマンド** を特定しました。

#### 実行コマンド
以下のように、`--ar_future_prediction True` に加えて、依存関係にある `--ar_value_prediction True` (価値予測) も有効にする必要があります。（片方だけだとエラーになります！）

```bash
uv run --extra cu128 --group libero --python 3.10 \
  python -m cosmos_policy.experiments.robot.libero.run_libero_eval \
    --config cosmos_predict2_2b_480p_libero__inference_only \
    --ckpt_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
    --config_file cosmos_policy/config/config.py \
    --dataset_stats_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json \
    --t5_text_embeddings_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl \
    --task_suite_name libero_10 \
    --available_gpus "0" \
    --num_trials_per_task 1 \
    --ar_future_prediction True \
    --ar_value_prediction True
```

#### 結果の確認
実行すると、`rollouts/` ディレクトリに通常ファイルとは別に `...--with_future_img--...mp4` という名前の動画ファイルが生成されます。

この動画には、ロボットの実際のカメラ映像の下に **「モデルが予測した未来の映像」** が並べて表示されます。
失敗したエピソードでこの動画を確認すると、「ロボットが幻覚（Hallucination）を見ていたのか？」それとも「身体操作に失敗しただけなのか？」を切り分けることができ、デバッグにも非常に有用です。

#### 一歩進んだデバッグ：動画の見比べ方
特に失敗したエピソードにおいて、以下の2つのファイルを見比べることで失敗原因を切り分けることができます。

1.  **通常の実行動画** (例: `...episode=1...mp4`)
    *   現実の結果。ロボットが実際にどう動いたか。
2.  **未来予測付き動画** (例: `...with_future_img...episode=1...mp4`)
    *   ロボットの脳内イメージ。実行前に「こうなるはず」と思い描いていた映像。

**判定チャート:**

*   **未来予測は「成功」しているのに、実映像が「失敗」している場合**
    *   👉 **制御の失敗 (Execution Failure)**
    *   ロボットは正しい手順をイメージできていたが、アームの制御誤差や物理演算のズレで物体を落とすなどしてしまった可能性が高いです。

*   **未来予測の時点で「変な動き（幻覚）」をしている場合**
    *   👉 **計画の失敗 (Planning Failure / Hallucination)**
    *   ロボットはそもそも「あらぬ方向に手を伸ばす未来」を正解だと思い込んで行動してしまった。モデルの推論自体が間違っています。

このように、「失敗した事実」だけでなく「なぜ失敗したか（身体の問題か、脳の問題か）」を動画だけで直感的に理解できるのが、生成AI×ロボティクスの醍醐味です。

### 【番外編】自作のMuJoCo環境で動かすには？

Cosmos PolicyはLIBEROやRoboCasaに特化しているように見えますが、内部的には標準的な **Gymインターフェース** を使用しています。
したがって、以下の条件を満たす「ラッパー（Wrapper）」を作成すれば、理論上は任意のMuJoCo環境でも動作させることが可能です。

#### 1. 観測空間 (Observation Space) の変換
Cosmos Policyは観測データとして以下のキーを持つ辞書を期待しています。自作環境の画像をこれらにリマップする必要があります。
- `agentview_image`: 俯瞰カメラ画像 (256x256ピクセル推奨)
- `robot0_eye_in_hand_image`: 手首カメラ画像
- `robot0_eef_pos` 等: ロボットの状態（Proprioception）

#### 2. 行動空間 (Action Space) の整合
7次元のアクション（位置XYZ + 回転 + グリッパー）を受け取るように調整が必要です。

#### 実装イメージ（擬似コード）
以下のように `gym.Wrapper` を継承したクラスを一枚噛ませることで、既存の環境をCosmos Policy対応に変換できます。

```python
import gym

class CosmosCompatWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        # 観測空間の定義を更新（必要であれば）
        
    def observation(self, obs):
        # 自作環境の出力をCosmos Policyの形式に変換
        return {
            "agentview_image": obs["my_camera_rgb"],        # キー名を合わせる
            "robot0_eye_in_hand_image": obs["wrist_rgb"],   # なければダミー画像でも可
            "robot0_eef_pos": obs["robot_pose"][:3],        # エンドエフェクタ位置
            "robot0_eef_quat": obs["robot_pose"][3:7],      # クォータニオン
            "robot0_gripper_qpos": obs["gripper_state"],
            # ... その他必要なキー
        }

# 使用時
env = gym.make("MyCustomMuJoCoEnv-v0")
env = CosmosCompatWrapper(env)
```

このように「変換アダプタ」を用意することで、Cosmos Policyが持つ強力な世界モデル（Spatiotemporal World Model）を、オリジナルのロボットタスクにも適用できる可能性があります。


## 4. カスタムタスクの作成とトラブルシューティング

さらに一歩進んで、LIBERO標準タスクではなく、自分で定義したカスタムタスク（BDDLファイル）をCosmos Policyで解かせる実験も行いました。
その過程で遭遇した技術的な壁と、その解決策を共有します。

### カスタムタスクの定義 (BDDL)

LIBEROのタスク定義は PDDL ベースの BDDL (Behavior Domain Definition Language) で記述されています。
今回は標準の `LIBERO_Living_Room_Tabletop_Manipulation` をベースに、物体の初期配置を変更した `custom_task.bddl` を作成しました。

```lisp
(define (problem LIBERO_Living_Room_Tabletop_Manipulation)
  (:domain robosuite)
  (:language put both the cream cheese box and the butter in the basket)
  (:regions ... ) ;; 物体の初期配置座標を調整
  (:init ... )
  (:goal
    (And (In cream_cheese_1 basket_1_contain_region) (In butter_1 basket_1_contain_region))
  )
)
```

### ハマりポイント1: `cosmos_utils.get_action` のAPI不整合

推論スクリプトを自作する際、`cosmos_utils.py` の `get_action` 関数の引数仕様でエラーが発生しました。
古いドキュメントや例では Tensor を渡すようになっていましたが、実際の実装（最新のコードベース）では **テキスト（文字列）** を渡すことで、関数内部で T5 Embedding のキャッシュルックアップが行われる設計になっていました。

```python
# × 間違い（古い情報）: 事前にEmbeddingを取得してTensorを渡す
# text_embedding = get_text_embedding(task_description)
# action = get_action(..., task_label_or_embedding=text_embedding)

# ○ 正解: タスクの説明文（文字列）をそのまま渡す
action = get_action(..., task_label_or_embedding="put cream cheese in basket")
```

### ハマりポイント2: ロボットが掴んだままフリーズする (Action Chunking)

推論自体は動くようになったものの、ロボットが物体を掴んだ直後に動作を停止してしまう現象が発生しました。
原因は **Open-Loop Execution (Action Chunking)** の実装漏れでした。

Cosmos Policy (Diffusion Policy) は、一度の推論で「未来の16ステップ分のアクション」をまとめて生成します（Chunking）。
しかし、毎ステップ推論を行い、その都度「最初のアクション」だけを使ってしまうと、**時間的整合性（Temporal Consistency）が失われ、微妙に震えたり停止したりする** ことが判明しました。

**解決策: Action Queueの実装**
生成されたアクションチャンクをキュー（`deque`）に溜め、それを使い切るまで再推論を行わないように修正することで、滑らかな動作を実現できました。

```python
action_queue = deque(maxlen=num_open_loop_steps)

while not done:
    if len(action_queue) == 0:
        # 16ステップ分のアクションをまとめて生成
        actions = get_action(...)
        action_queue.extend(actions)
            
    # キューから1つずつ取り出して実行
    action = action_queue.popleft()
    env.step(action)
```

### 成果: 未来予測の可視化

デバッグの一環として、モデルが「次にどうなると思っているか」を可視化する機能も実装しました。
`--ar_future_prediction True` を有効にして実行すると、ロボットの「脳内シミュレーション映像」と「現実の映像」を並べた動画が生成され、モデルが正しく意図を持って動いているかが一目瞭然になりました。

---

## 5. カスタムタスクの実行

カスタムBDDLファイルを使って独自のタスクを実行する方法です。

### 実行コマンド

`run_simple_eval.py` を使って、カスタムBDDL（`simple_task.bddl`）を実行します。
このスクリプトは通常動画と未来予測付き動画の両方を生成します。

```bash
PYTHONUNBUFFERED=1 uv run --extra cu128 --group libero --python 3.10 \
  python -u -m cosmos_policy.experiments.robot.libero.run_simple_eval \
    --config cosmos_predict2_2b_480p_libero__inference_only \
    --ckpt_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
    --config_file cosmos_policy/config/config.py \
    --dataset_stats_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json \
    --t5_text_embeddings_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl \
    --task_suite_name libero_10 \
    --available_gpus "0" \
    --use_wrist_image True \
    --use_proprio True \
    --ar_future_prediction True \
    --run_id_note custom_task
```

### カスタム命令を使う際の注意: T5 埋め込みのキャッシュ

Cosmos Policy は自然言語命令を T5 モデルで埋め込みベクトルに変換します。
標準的な LIBERO タスクの命令は `libero_t5_embeddings.pkl` にキャッシュされていますが、**カスタム命令はキャッシュにないため、T5 モデル本体をロードして計算する必要があります**。

> [!WARNING]
> カスタム命令を使用すると、初回実行時にT5モデル（数GB）のロードが発生し、ログが数分間止まったように見えることがあります。

**回避策:**
1. キャッシュ済みの命令を使う（例: `put both the alphabet soup and the tomato sauce in the basket`）
2. T5 埋め込みを事前計算してキャッシュに追加する（要実装）

---

:::
これで、Cosmos Policy を使って「自分の考えたタスク」を解かせ、その挙動を詳細に解析するフローが整いました。
:::

