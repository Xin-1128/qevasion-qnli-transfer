# 对话问答回避检测与跨场景迁移的边界及标注数据效率研究

在 QEvasion 上，模型判断受访者是否清楚回答了问题。在 QNLI 上，模型判断证据句是否包含答案。两项任务都输入一对文本，但需要区分的类别不同。

## 主要结果

| 任务与训练条件 | TF-IDF ＋ 逻辑回归 | 冻结 MiniLM ＋ 逻辑回归 | 逐条预测 |
| --- | ---: | ---: | --- |
| QEvasion 三分类 | 0.4573 | 0.4325 | [308 条测试问答](results/predictions_qe_test.csv) |
| QNLI 直接映射 | 0.4689 | 0.5995 | [5,463 条验证样本](results/predictions_qnli_validation.csv) |
| QNLI 用 5,000 条目标标注重训 | 0.5666 | 0.7195 | [同一验证集](results/predictions_qnli_validation.csv) |

表中为 Macro-F1。QEvasion 多数类基线为 0.2672，MiniLM [全文分段对照](results/chunked/metrics.json)为 0.4054。QNLI 直接映射先取源任务最可能的类别，再把明确回应映射为含答案，其余两类映射为不含答案。重训时 TF-IDF 重新建词表并训练分类器，MiniLM 只重新训练分类器。

[指标总表](results/metrics.csv) · [类别级指标、实际训练参数和样本算例](results/metrics.json) · [五个误判索引](results/error_analysis.json) · [访谈来源与配对置信区间](results/secondary_analysis.json)

## QNLI 数据效率

固定 TF-IDF 和分类器设置，在两种训练范围内分别调整标注量。每格给出训练条数与平均 Macro-F1。

| 训练范围 | 10% | 30% | 100% |
| --- | ---: | ---: | ---: |
| 官方训练集 `full` | 10,474 条 / 0.5720 | 31,422 条 / 0.5874 | 104,743 条 / 0.6061 |
| 固定适配池 `pool` | 500 条 / 0.5183 | 1,500 条 / 0.5410 | 5,000 条 / 0.5666 |

10% 和 30% 各用种子 42、43、44 分层抽样三次。100% 训练一次，标准差留空。两组共用同一验证集，只有 `pool` 的 100% 与上表的 TF-IDF 目标重训共用训练样本。

[六组汇总与每千条增益](results/extension_results/data_efficiency_summary.csv) · [14 次训练明细](results/extension_results/data_efficiency_runs.csv) · [逐条预测](results/extension_results/predictions.csv)（0 表示含答案，1 表示不含答案）

## 运行

在项目根目录用 Python 3.12 执行。以下命令仅用标准库，直接核对仓库里的逐条预测、汇总分数和五个误判案例。

```bash
python run.py
```

如需从原始数据训练全部模型，请在独立环境执行以下命令。新结果和各次抽样索引写入 `output/`，保留仓库中的 `results/`。训练入口固定使用 8 个计算线程。更换计算环境时，浮点运算差异可能影响少数临界样本的分类。

```bash
python -m pip install -r requirements.txt
python run.py --train
```

## 数据与代码

训练时自动下载缺少的文件，按 [配置](src/config.json) 校验内容。首次加载 [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 也需联网或已有缓存。

| 数据集 | 训练集 | 评价集 |
| --- | --- | --- |
| QEvasion | [下载训练集（3,448 条）](https://huggingface.co/datasets/ailsntua/QEvasion/resolve/3afc18f0b582b3cfdb927822cff57ddc6e871f9c/data/train-00000-of-00001.parquet?download=true) | [下载测试集（308 条）](https://huggingface.co/datasets/ailsntua/QEvasion/resolve/3afc18f0b582b3cfdb927822cff57ddc6e871f9c/data/test-00000-of-00001.parquet?download=true) |
| QNLI | [下载训练集（104,743 条）](https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qnli/train-00000-of-00001.parquet?download=true) | [下载验证集（5,463 条）](https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qnli/validation-00000-of-00001.parquet?download=true) |

手动下载时，在项目的 `data/` 下分别建立 `QEvasion/` 和 `QNLI/`。两份训练集各自命名为 `train.parquet`，测试集和验证集分别命名为 `test.parquet`、`validation.parquet`。数据来源见 [QEvasion 论文](https://aclanthology.org/2024.findings-emnlp.300/)、[QEvasion 数据卡](https://huggingface.co/datasets/ailsntua/QEvasion)（[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)） 和 [GLUE 数据卡](https://huggingface.co/datasets/nyu-mll/glue)。

- [主实验](src/run_experiment.py) 处理字段适配、按访谈分组、开发集选型和跨任务比较。
- [标注量实验](src/run_data_efficiency.py) 统一处理两组数据。补充材料中的 `run_full_qnli.py` 对应 `full` 组，两组均由[同一核对脚本](src/check_extension.py)检查。
- [长回答对照](src/run_chunked_experiment.py) 检查切分后是否覆盖全部子词。[统计分析](src/analyze_saved_results.py) 比较同源访谈和不同回答长度下的表现，并计算配对区间。
