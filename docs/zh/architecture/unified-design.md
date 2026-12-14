# GenRec 的共享数据与训练接口

不同模型可以使用各自的训练样本和解码方式。比较实验时，先对齐交互切分、目标商品、验证选模方式和评估粒度。历史表格保留生成时的实验口径。

## 模块分工

```mermaid
flowchart LR
    D["按时间切分交互"] --> S["模型样本与批处理"]
    D --> R["按训练热度解析 SID"]
    T["商品量化"] --> R
    T --> M["模型与约束解码"]
    S --> M
    M --> E["训练与验证"]
    E --> C["保存进度与最佳权重"]
    C --> V["回载后测试"]
    M --> P["推荐结果"]
    R --> P
    R --> V
```

| 位置 | 职责 |
|---|---|
| `genrec/data/evaluation_protocol.py` 和 `genrec/core/data.py` | 计算时间边界，提供分片内可见交互及下一项样本 |
| `genrec/data/amazon_sequences.py` | 在同一次运行中共享商品索引、量化结果和已排序交互，分别生成各分片样本 |
| `genrec/trainers/loaders.py` | 按需创建验证与测试迭代器，处理 macOS 多进程加载器退出时的资源回收 |
| `genrec/trainers/llm_setup.py` | 初始化模型、分词器和 LoRA，管理生成时的权重与所选参数快照 |
| `genrec/trainers/llm_batches.py` 和 `llm_evaluation.py` | 共享 LCRec 与 OneRec 的拼批、解码约束表和指令评估逻辑 |
| `genrec/data/ranking_columns.py` 和 `genrec/data/streaming_ranking.py` | 在类型转换前校验原始列，按进程、worker 和行组读取 Parquet |
| `genrec/core/tokenizer.py` 和 `genrec/core/decoding.py` | 量化商品、追加碰撞后缀、维护目录前缀树并执行约束解码 |
| `genrec/core/model.py` | 按任务注册模型，按需导入实际模型类 |
| `genrec/core/engine.py` | 依据优化器更新次数和轮次调度验证、选模与早停 |
| `genrec/core/checkpoint.py` | 维护训练进度、当前选择与断点读写 |
| `genrec/core/evaluation.py` | 统计 Top-K 和 CTR 指标，处理分布式尾批 |
| `genrec/core/pipeline.py` 和 `genrec/modules/metrics.py` | 维护商品与 SID 的对应关系，按候选实际位置返回去重后的商品和分数 |

## 数据与监督信号

`prepare_protocol_sequences(...).prefixes(phase)` 提供当前分片可用的真实交互。使用全局时间切分时，验证目标是验证窗口内的第一次交互，测试目标是验证截止时间之后的第一次交互。训练前缀只有一个商品时，它仍贡献训练热度，但无法形成下一项样本。

内置 Amazon 序列数据集可用 `train_ds.for_split("valid")` 构造视图。各视图有独立的样本列表，调用方应将共享的商品表、embedding 和 SID 表视为只读。SASRec、HSTU 和 RPG 为补齐保留商品 ID 0，其余使用从 0 开始的目录时，商品 0 是有效商品。旧脚本仍可通过 `sequences` 读取兼容格式。新训练器通过 `SemanticIdItemMapper.from_dataset(train_ds)` 读取实际训练前缀。

SASRec 和 HSTU 默认先构造有效的下一项配对，再左补零。SASRec 让最后一个位置固定为 `max_seq_len - 1`。复现旧实验或恢复旧版断点时使用 `--gin "train.legacy_padding=True"`。新结果在 `config.sequence_supervision` 中记录 `real_pairs_v1` 或 `legacy_padding`。汇总脚本同时按监督口径和损失函数分组，避免将 CE、BCE、sampled softmax 的结果混在一起。

## 训练、续训与选模

- `eval_every_steps` 大于零时，每完成指定次数的优化器更新就验证一次，末步按需补评。梯度累积中的微批和跳过的更新不增加步数。按轮验证时，整个短跑若没有触发验证，结束前会验证一次。
- 使用 Accelerate 包装的数据加载器时，每轮末尾不足一个累积窗口的批次也会更新一次。LCRec、OneRec SFT/CLM/GRPO 和 COBRA 按每轮向上取整的步数规划学习率。多进程下，`split_batches=True` 将一个批次分给各进程，`False` 让每个进程读取一个完整批次。
- `metrics-by-epoch.json` 中的 `validations` 记录本轮每次验证的步数和指标。`validation` 为本轮最后一次验证，方便旧工具读取。
- 默认使用验证集选模。显式选择 `monitor_mode="final"` 时测试最后一次更新的权重。普通训练设置 `do_eval=False` 后跳过验证与测试。
- 序列训练器通过 `SequenceEvalLoaders.test` 在回载后才构造测试样本。RPG 可在同一份测试样本上追加图解码评估。TIGER 显式开启 `test_during_training` 时沿用历史测试流程。
- `checkpoint_best.pt` 是验证选中的断点。设置 `save_every_steps` 后，`checkpoint_latest.pt` 记录最新保存的训练进度。周期和末轮文件也保留已选权重的引用。若续训换目录且没有新的最佳结果，请保留来源目录中的最佳文件。文件丢失或选择标识不匹配时，默认加载器会在创建测试迭代器前报错。
- 默认断点保存模型、优化器、调度器、混合精度缩放器、随机状态、已消费批数、全局步数、验证指标与早停计数。轮内恢复会按原顺序重读已消费的批次。要重现相同轨迹，需保持数据、采样顺序、批大小、进程数和 worker 设置一致。外部数据源游标与进程内的自定义随机状态需要调用方自行保存。旧断点缺少全局步数时，用已完成轮数和每轮更新数估算。
- TIGER 使用单进程，`best_model.pt` 仅保存权重，`latest_training_state.pt` 用于续训。COBRA 保留 `best_model.pt` 文件名，读取其中的 `model` 字段即可获得权重。
- LCRec、OneRec SFT 和 OneRec CLM 的 `checkpoint_path` 初始化模型和词表。训练入口随后构造 LoRA、编码表、优化器及分布式包装。若明确启用 LoRA，环境需安装 PEFT。`eval_only=True` 跳过训练优化器。这些 Hugging Face 目录不恢复优化器进度。

使用 Accelerate 分片的 Top-K 评估器时，向 `update` 传入 `accelerator` 后在整轮末尾调用一次 `sync`。多任务批次在按任务过滤前排除尾批补齐行。若已用 `gather_for_metrics` 得到全局候选，直接统计即可。

在安装了 `ranking` 可选依赖的环境中运行 `python -m scripts.verify_distributed_training`，可用两个本地 CPU 进程检查 Top-K 尾批、流式 CTR 的梯度和评估指标，以及跨目录续训。脚本使用 Gloo、本机回环接口和临时合成数据，无需下载模型或数据集。

## 常见扩展方式

### 1. 接入自定义序列数据

```python
from genrec.core import (
    CanonicalSequenceDataset,
    RqKmeansTokenizer,
    split_interactions,
)

splits = split_interactions(user_sequences, protocol="global_temporal")
tokenizer = RqKmeansTokenizer(num_layers=3, codebook_size=256, backend="torch").fit(item_embs)
sem_ids = tokenizer.encode(item_embs)
item_to_sid = {item_id: sem_ids[idx] for idx, item_id in enumerate(catalog_ids)}

train_ds = CanonicalSequenceDataset(splits.train, max_seq_len=50, item_to_sem_ids=item_to_sid)
```

### 2. 流式读取 CTR Parquet

```bash
python -m genrec.trainers.ranking_trainer config/rankmixer/criteo_x1.gin \
  --gin "train.streaming=True"
```

默认加载器保留内存数据集和随机打乱。流式模式按文件范围分配批次，训练顺序受 worker 数量影响，结果单独标记为 `streaming_parquet`。类别字段以 `int64` 保留，数值字段以 `float32` 读取。大词表需在源 Parquet 中使用精确的整数 ID。三个分片使用相同的读取方式，测试文件在回载所选模型后打开。

`max_rows` 先限制所有输入文件的总行数，随后按进程和 worker 分配。训练入口的批大小为全局批大小，分布式时应能被进程数整除。流式数据集已经分批和分片，直接使用时请设置 `batch_size=None`。分布式尾批用 `valid_rows` 标出有效行，训练时按真实行数对各进程的均值加权，评估时仅统计有效行。

```python
from torch.utils.data import DataLoader
from genrec.core import StreamingParquetRankingDataset, build_model

ds = StreamingParquetRankingDataset(
    parquet_paths=["shard_0.parquet", "shard_1.parquet"],
    feature_map="feature_map.json",
    batch_size=4096,
)
loader = DataLoader(ds, batch_size=None, num_workers=4)
model = build_model("rankmixer", feature_map=ds.feature_map)
```

### 3. 增删商品

使用同一份商品 SID 列表创建 `CatalogTrie` 和 `SemanticIdItemMapper`，每件商品在树中占一个引用。若有多个商品共用一个 SID，热度最高者胜出，热度相同则选 ID 较小者。下架时其余商品保留。去重后 `scores` 与 `item_ids` 对齐，补位分数为负无穷，`semantic_ids` 保留原始候选。

```python
from genrec.core import GenerativeRecPipeline

pipeline = GenerativeRecPipeline(model, tokenizer, trie, item_mapper, position_mask, code_map)
new_sid = pipeline.register_item(item_id=99999, embedding=new_item_emb, popularity=10)
result = pipeline.recommend(input_ids, attention_mask, topk=10)
```

### 4. 统一 CLI 与配置环境变量展开

安装后可直接使用 `genrec` 命令。`.gin` 配置支持 `${ENV_VAR:-default}` 环境变量展开。

```bash
genrec list
genrec list --task generative
genrec train sasrec --split beauty --dry-run
genrec check
```
