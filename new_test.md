はい、**「新規オブジェクト無し」で Cosmos Policy（LIBERO）用のカスタムテストを作る**なら、基本は

> **(A) 既存タスクの BDDL をコピーして `:init` / `:goal` だけ変える**
> **(B) その BDDL を使って LIBERO 環境を起動し、Cosmos Policy 推論を回す**

の2段です。
そして **Hugging Face から “clone” というより、必要なモデル／統計ファイルを `download` して使う**のが一般的です（GitHub 側も “pretrained checkpoint を提供する” 前提になっています）。([GitHub][1])

以下に **手順を、そのまま作業手順書になる粒度**でまとめます。

---

## 0. 事前に押さえる前提（ここがブレると壊れる）

* **カメラ設定（解像度含む）を変えない**：Cosmos Policy は LIBERO 前提の視点に依存します。
* **“既存オブジェクトだけ”**：BDDL の `:objects` に出す物体は、元のタスク／スイートが既に使っているものに限定。
* **解像度**：Cosmos Policy 用に公開されている学習データは **256×256** が前提（元 LIBERO は 128×128）になっています。([Hugging Face][2])
* **LIBERO では画像が上下反転でレンダリングされるため `flip_images=True` が例示されている**（Cosmos Policy repo の Quick Start）。([GitHub][1])

---

## 1. cosmos-policy の環境を作る（Docker推奨）

1. リポジトリ取得

```bash
git clone https://github.com/NVlabs/cosmos-policy.git
cd cosmos-policy
```

GitHub README の Quick Start は「まず Docker を SETUP.md に従って作れ」となっています。([GitHub][1])
※このチャット環境からは SETUP.md の中身を直接読めないのですが、README の指示通り **Docker 前提**で進めるのが一番事故が少ないです。([GitHub][1])

---

## 2. Hugging Face から必要物を “download” する（cloneではなく取得）

Cosmos Policy の推論に最低限必要になりやすいのは次です：

* **モデル本体**：`nvidia/Cosmos-Policy-LIBERO-Predict2-2B` ([Hugging Face][3])
* **dataset stats**（行動／proprio のスケーリングに使う）
* **T5 embedding キャッシュ**（命令文の埋め込み）

これらは Quick Start の `PolicyEvalConfig` 例でパス指定されています。([GitHub][1])

Hugging Face 側は基本「リポジトリを clone」より **`huggingface-cli download`（または `hf download`）で取得してローカルに置く**運用になります。

例（huggingface-cli を使う場合）：

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli login   # 必要なら

# モデル一式（重いのでローカルキャッシュ先に注意）
huggingface-cli download nvidia/Cosmos-Policy-LIBERO-Predict2-2B --local-dir hf_models/Cosmos-Policy-LIBERO-Predict2-2B
```

---

## 3. “新規オブジェクト無し” カスタムタスク（BDDL）を作る

### 3.1 ベースにするタスクの BDDL を見つける

* まず LIBERO の既存タスク（例：LIBERO-10 の 1 タスク）を 1 つ選びます。
* そのタスクの **BDDL ファイル**をコピーして、自分の `my_custom_task.bddl` を作る。

**重要**：最初は `:objects` は変えず、**`(:init ...)` の配置（region）だけを変える**のが安全です。

### 3.2 変更するのはこの2つだけ（最初は）

* `:init`：初期配置（どの region に置くか、on/in など）
* `:goal`：成功条件（どこに入っていれば成功か、open/close など）

---

## 4. まずは “環境が正しく立つ” ことを OffScreen で確認

ここでのゴールは **「カスタムBDDLでも同じガワ（同じカメラ）で起動できる」**ことの確認です。

* OffScreen で env 起動
* 画像が取れる
* 可能なら baseline タスクと **カメラ行列（intr/extr）が一致**することをチェック

この段階で崩れていなければ、Cosmos Policy 的には「同一環境」で入力分布が保たれます。

---

## 5. Cosmos Policy 推論を “自作BDDLの環境” 上で回す

Cosmos Policy リポジトリの Quick Start は、以下の util を使って推論（actions / future / value）を出す構成になっています：([GitHub][1])

* `PolicyEvalConfig`（`cosmos_policy/experiments/robot/libero/run_libero_eval.py`）
* `get_model`, `get_action`, `load_dataset_stats`, `init_t5_text_embeddings_cache` など([GitHub][1])

### 5.1 まず Quick Start と同じ “静的サンプル observation” で動作確認

README の例では `sample_libero_10_observation.pkl` を読み、`get_action()` を呼んでいます。([GitHub][1])
これが通れば **モデル／依存関係／GPU／重みロード**が正常。

### 5.2 次に “自作BDDL環境から observation を作る”

あなたがやりたいのはここです：

1. `OffScreenRenderEnv`（LIBERO）を **自作BDDLで起動**
2. `reset()` / `step()` で観測を取得
3. Cosmos Policy が期待する observation dict に整形

   * `primary_image`（三人称）
   * `wrist_image`（手首カメラ）
   * `proprio`
4. `get_action()` に渡す（task_description も渡す）([GitHub][1])

**注意点（README由来）**

* `use_wrist_image=True` や `use_proprio=True` を有効にしている例があるので、**環境側でも同じ観測を用意**すること。([GitHub][1])
* `flip_images=True`（LIBERO は upside-down）([GitHub][1])
* 学習データが 256×256 前提なので、**環境レンダリングも 256×256 に合わせる**のが基本。([Hugging Face][2])

---

## 6. “新規オブジェクト無し”で作れるテストの例（おすすめ順）

最初に成功させやすい順です。

1. **配置（region）だけ変更**

   * 同一タスク（同一 goal）で初期配置だけ変える
2. **goal だけ変更（ただし既存述語の範囲）**

   * “cabinet に入れる” → “drawer に入れる” など（その scene が元々対応している場合のみ）
3. **2-step 化**

   * open → place → close のように goal を複合にする

---

## 7. つまずきポイント（最短で潰す）

* **画像サイズ／カメラキーがズレる**：推論が静かに壊れやすい。データが 256×256 前提なのを踏む。([Hugging Face][2])
* **上下反転**：`flip_images=True` を忘れると入力分布が崩れる。([GitHub][1])
* **wrist/proprio の欠落**：Quick Start が `use_wrist_image=True, use_proprio=True` の構成なので、そこを合わせる。([GitHub][1])

---

# 次にあなたがやるべき「最小チェックリスト」

1. Quick Start の “sample observation” で `get_action()` が出る
2. 自作BDDLで env が起動して 256×256 の画像が取れる ([Hugging Face][2])
3. `flip_images=True` で入力を合わせる ([GitHub][1])
4. env観測 → Cosmos Policy 観測 dict への変換を作る
5. その dict を `get_action()` に入れて action chunk が出る ([GitHub][1])

---

もし、あなたが今いる状況が

* 「cosmos-policy の Docker はもう起動できている」
* 「LIBERO 側（OffScreenRenderEnv）も動く」
  のどちらか分かれば、**“観測 dict の具体的な作り方（primary/wrist/proprio の取り方・キー名・shape）”**まで一気に手順化できます。

そのために、次のどれか1つだけ貼ってください（どれでもOK）：

* `print(observation.keys())`（env側の観測キー一覧）
* `sample_libero_10_observation.pkl` を読んだときのキー一覧（Cosmos側が期待する形）

[1]: https://github.com/NVlabs/cosmos-policy "GitHub - NVlabs/cosmos-policy: Cosmos Policy"
[2]: https://huggingface.co/datasets/nvidia/LIBERO-Cosmos-Policy "nvidia/LIBERO-Cosmos-Policy · Datasets at Hugging Face"
[3]: https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B/blob/main/README.md "README.md · nvidia/Cosmos-Policy-LIBERO-Predict2-2B at main"
