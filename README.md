# OneRec 生成式商品推荐

OneRec-1.7B 根据视频观看记录和商品点击历史生成候选商品编码。排序模块结合相似用户的点击记录和商品间的转移关系，为每名用户推荐 32 件商品。OneRec-8B 用作蒸馏教师和评测基线。

在 [RecIF Product](data/README.md) 的 27,910 名测试用户上，单轮蒸馏将 OneRec-1.7B 的商品 Recall@32 从 3.5777% 提高到 4.0257%。在未参与重排调参的 23,814 名用户上，个性化商品映射、候选融合和点击转移重排将 Recall@32 从 4.0304% 提高到 **5.1250%**。

## 模型训练

每件商品用 3 个 token 组成的语义编码（SID）表示。[商品目录前缀树](src/sid_catalog.py)限定每一步可生成的 token，保证完整编码存在于目录中。

训练采用在线策略蒸馏（On-Policy Distillation，OPD）。每次参数更新前，[vLLM](src/student_rollout.py) 使用当前学生模型采样商品编码。[教师模型](src/teacher_inference.py)和学生模型根据相同的用户历史及学生已生成的编码前缀，分别计算下一个 token 在合法取值上的概率分布。[蒸馏损失](src/opd_loss.py)取三个位置上学生分布相对教师分布的反向 KL 散度均值。

教师和学生的基础权重保持冻结，veRL FSDP 只更新学生的 LoRA 参数。[训练集](scripts/prepare_data.py)共 115,745 条样本，训练一轮，每批 32 条，共更新 3,618 步。[训练配置](configs/training.json)中 LoRA 的秩为 16，峰值学习率为 `5e-5`。

### 监督微调对照

[SFT](src/sft.py) 和 OPD 分别从同一份 OneRec-1.7B 初始化 LoRA。两组使用相同的训练用户、样本顺序、批量、学习率计划和更新次数，每名用户训练一个 SID。

SFT 将用户后续点击的商品编码去重，按训练种子和样本 ID 从中等概率抽取一个。模型依次读入真实编码的前缀，在目录允许的下一位 token 上计算交叉熵，三个位置等权平均。OPD 则由学生采样前缀，使用教师给出的候选概率作为监督信号。

## 模型评测

[评测程序](src/evaluate.py)采用宽度为 32 的束搜索生成候选编码。默认映射规则在每个 SID 下选取下采样计数最高的商品，以商品唯一编号（IID）计算指标。

单模型评测使用相同的 27,910 名测试用户、商品目录和默认映射规则。Recall@32 衡量推荐列表覆盖了用户后续点击商品的多大比例，NDCG@32 同时考虑命中商品的排名，Hit@32 表示至少命中一件商品的用户占比。

| 模型 | Recall@32 | NDCG@32 | Hit@32 |
|---|---:|---:|---:|
| OneRec-1.7B（蒸馏前） | 3.5777% | 2.2551% | 15.6181% |
| OneRec-1.7B（SFT 对照） | 3.2907% | 1.9733% | 13.9305% |
| OneRec-1.7B（OPD 蒸馏后） | 4.0257% | 2.5002% | 17.5600% |
| OneRec-8B（教师） | 4.6405% | 2.9047% | 19.5020% |

在同一批测试用户上，OPD 的 Recall@32 比蒸馏前提高了 0.4481 个百分点，比 SFT 高 0.7350 个百分点。

[完整评测数据](results/model_comparison.json) · [指标表（CSV）](results/metrics.csv)

## 商品映射与候选重排

商品目录中有 1,293,437 个 SID，其中 261,239 个对应多件不同的商品，120,772 个对应至少三件。默认映射为每个 SID 固定选择一件商品，即使模型命中了编码，也可能选错具体商品。蒸馏后，学生模型按 SID 计算的 Recall@32 为 7.2406%，按商品 IID 计算为 4.0257%。

[重排流程](src/rerank.py)复用蒸馏前后两组学生模型的预测。相似用户索引和商品转移矩阵均由训练集构建。

[个性化映射](src/behavior_retrieval.py)保留蒸馏模型生成的 SID 及其顺序。系统按商品点击和视频观看历史分别检索最多 160 名相似用户，结合这些用户的后续点击、训练集商品频次和目录计数，为同一 SID 下的每件商品打分。得分最高的商品作为该用户在这个 SID 下的首选商品。

[候选融合](src/candidate_fusion.py)按名次合并两份预测，蒸馏后模型的权重为 1，蒸馏前模型的权重为 0.4。同一 SID 下，凡是概率不低于首选商品概率 55% 的商品，均进入候选池。候选池同时纳入协同过滤召回的商品，按 IID 去重后取融合得分最高的 32 件。

[点击转移重排](src/behavior_retrieval.py)根据用户最近点击的 25 件不同商品，从转移矩阵中检索关联商品。最终得分为候选融合榜的名次分加上点击转移榜名次分的 0.45 倍，取前 32 件商品。

### 分阶段评测

项目按用户 ID 的哈希值从测试集中划出 4,096 名用户，用于确定[重排参数](configs/reranking.json)。下表的四个阶段均在其余 23,814 名用户上评测，共用同一批模型预测。

| 处理阶段 | Recall@32 | NDCG@32 | Hit@32 |
|---|---:|---:|---:|
| 蒸馏后 1.7B，默认映射 | 4.0304% | 2.4979% | 17.5275% |
| 个性化商品映射 | 4.6055% | 2.8739% | 19.6397% |
| 候选融合 | 4.8390% | 3.0943% | 20.2864% |
| 点击转移重排 | **5.1250%** | **3.2407%** | **20.9961%** |

个性化映射带来的 Recall@32 增量最大，为 0.5751 个百分点。完成重排后，5,000 名用户的推荐列表中至少有一件商品被后续点击。

[分阶段指标](results/reranking.csv) · [重排效果图](results/reranking.png) · [PDF](results/reranking.pdf)

<details>
<summary>排名权重与商品得分</summary>

第 $r$ 名的权重为 $w(r)=(1+(r-1)/10)^{-1.15}$，排名从 1 开始。两份名单中同一 SID 的加权分数相加。

同一 SID 下先按 IID 去重，再对全部商品的得分做 Softmax。设首选商品的概率为 $p_{\max}$，其融合分数为 SID 分数乘以 $\sqrt{p_{\max}}$。其余商品逐件计算 $p_i / p_{\max}$。比值大于或等于 0.55 的商品获得首选分数的 $0.95 \times p_i / p_{\max}$ 倍。同一商品从多个 SID 入选时取最高分，协同过滤召回的商品额外获得 0.18 倍的排名分数。

点击转移重排按融合后的名次重新计算权重。仅出现在一份名单中的商品在另一份名单上计 0 分。

</details>

## 运行

模型训练和候选生成使用 Linux、Python 3.10 和 CUDA。[运行脚本](scripts/run_pipeline.sh)依次执行一轮蒸馏、三模型评测、商品重排和绘图。默认输出到 `runs/local_product/`，可通过 `RECIF_RUN_DIR` 指定其他目录。再次运行从已有断点恢复。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_assets.py
python scripts/prepare_data.py
bash scripts/run_pipeline.sh
```

### 运行 SFT 对照

准备好相同的商品数据和 OneRec-1.7B 后，可以单独训练并评测 SFT。训练只加载学生模型。已有 OPD 的三组评测文件时，脚本会核对测试用户、目标编码和评测配置，再更新对比表并按用户计算 OPD 与 SFT 的差值。

```bash
bash scripts/run_sft.sh
```

SFT 的权重保存在 `sft/adapter/`，评测结果保存在 `supervised/`。重排仍使用蒸馏前后两份学生预测。

<details>
<summary>已有 LoRA 权重的推理与重排</summary>

该流程只需 1.7B 底座和商品数据。权重文件 `adapter_model.safetensors` 与 [LoRA 配置](models/adapters/opd/)位于同一目录。

```bash
python scripts/download_assets.py --group data --group student
python scripts/prepare_data.py
run=runs/adapter_eval
python -m src.evaluate --model models/OneRec-1.7B --out "$run/student"
python -m src.evaluate --model models/OneRec-1.7B --adapter models/adapters/opd --out "$run/distilled"
python -m src.rerank --run "$run"
python scripts/plot_results.py --reranking "$run/reranking.csv"
```

</details>

<details>
<summary>基于已有预测的重排</summary>

输入包括原始数据、`data/processed/` 以及 `student/` 和 `distilled/` 下的 `predictions.jsonl`、`metrics.json`。`teacher/` 目录存在时，评测结果包含教师基线。

```bash
run=runs/local_product
python -m src.rerank --run "$run"
python scripts/plot_results.py --reranking "$run/reranking.csv"
```

</details>

<details>
<summary>根据仓库内的评测结果绘图</summary>

绘图依赖 Matplotlib 和中文字体。

```bash
python3 -m pip install 'matplotlib>=3.7,<4'
python3 scripts/plot_results.py
```

</details>

## 输出文件

| 路径 | 内容 |
|---|---|
| `model_comparison.json`、`metrics.csv` | 全量测试用户的单模型评测结果 |
| `student/predictions.jsonl`、`distilled/predictions.jsonl` | 蒸馏前后生成的编码与默认映射下的商品列表 |
| `reranked/predictions.jsonl` | 个性化映射、候选融合和最终重排的逐用户商品列表 |
| `reranking.csv` | 23,814 名留出用户的分阶段指标及可选的教师基线 |

逐用户记录按 `sample_id` 关联。重排文件中的 `personalized_iids`、`fusion_iids` 和 `pred_iids` 分别对应三个阶段。`split` 标记选参用户（`calibration`）和评测用户（`held_out`）。

商品样本转换和聊天模板来自 [OpenOneRec](https://github.com/Kuaishou-OneRec/OpenOneRec)。[数据许可](data/LICENSE) · [基准许可](third_party/OpenOneRec/benchmarks/LICENSE) · [1.7B 模型许可](models/OneRec-1.7B/LICENSE) · [8B 模型许可](models/OneRec-8B/LICENSE)
