# 对话问答回避检测与跨场景迁移的边界及标注数据效率研究

在 QEvasion 上比较多数类、TF-IDF 和冻结 MiniLM 的回答清晰度分类效果。在 QNLI 上比较直接映射与使用目标标签训练分类器的效果，并考察不同标注量下的变化。

## 查看结果

| 实验 | Macro-F1 | 结果文件 |
| --- | --- | --- |
| QEvasion 三分类 | 多数类 0.2672，TF-IDF 0.4573，MiniLM 0.4325 | [主表](results/metrics.csv) · [分类别指标](results/metrics.json) |
| MiniLM 全文分段 | 0.4054 | [分段实验](results/chunked/metrics.json) |
| QNLI 直接映射 → 目标训练 | TF-IDF 0.4689 → 0.5666，MiniLM 0.5995 → 0.7195 | [逐条预测](results/predictions_qnli_validation.csv) |
| QNLI 标注量 500、1,500、5,000 条 | 0.5183、0.5410、0.5666 | [汇总](results/extension_results/data_efficiency_summary.csv) · [七次实验](results/extension_results/data_efficiency_runs.csv) |

[五个误判案例](results/error_analysis.json) 可按 `source_index` 对照 [QEvasion 预测](results/predictions_qe_test.csv)。[分组与区间分析](results/secondary_analysis.json) 包含访谈 URL 重叠、回答长度分组和 2,000 次配对自助抽样的结果。

QNLI 的 100% 指从 104,743 条训练数据中按类别分层抽取的 5,000 条适配样本。10% 和 30% 各抽样三次，种子为 42、43、44。100% 仅用完整适配池训练一次，标准差留空。所有条件均在同一组 5,463 条验证样本上评价。

## 运行

在本目录打开终端。用 Python 3.12 执行下方命令即可离线核对逐条预测、分类指标、五个误判案例和七次标注量实验。此命令只用标准库。

```bash
python run.py
```

完整训练使用 Python 3.12 和 CPU。建议在独立环境中安装依赖。新结果写入 `output/`，保留随项目提供的 `results/`。

```bash
python -m pip install -r requirements.txt
python run.py --train
```

## 数据与方法

下表链接指向实验使用的原始 Parquet 文件。训练脚本会自动下载本地缺少的数据并校验文件内容。

| 数据集 | 训练集 | 评价集 |
| --- | --- | --- |
| QEvasion | [下载训练集（3,448 条）](https://huggingface.co/datasets/ailsntua/QEvasion/resolve/3afc18f0b582b3cfdb927822cff57ddc6e871f9c/data/train-00000-of-00001.parquet?download=true) | [下载测试集（308 条）](https://huggingface.co/datasets/ailsntua/QEvasion/resolve/3afc18f0b582b3cfdb927822cff57ddc6e871f9c/data/test-00000-of-00001.parquet?download=true) |
| QNLI | [下载训练集（104,743 条）](https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qnli/train-00000-of-00001.parquet?download=true) | [下载验证集（5,463 条）](https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qnli/validation-00000-of-00001.parquet?download=true) |

- [QEvasion](https://huggingface.co/datasets/ailsntua/QEvasion/tree/3afc18f0b582b3cfdb927822cff57ddc6e871f9c/data) 输入为问题和访谈回答，预测三类回答清晰度。来源为 [Thomas 等，EMNLP Findings 2024](https://aclanthology.org/2024.findings-emnlp.300/)，数据卡标注 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)。
- [QNLI](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qnli) 使用 GLUE 的训练集和验证集。输入为问题和候选证据句，预测证据是否蕴含答案。数据来自 [GLUE](https://huggingface.co/datasets/nyu-mll/glue) 中基于 [SQuAD](https://aclanthology.org/D16-1264/) 构建的任务。
- 手动下载时，在项目文件夹的上一级新建 `原始数据` 文件夹，将四个文件分别存为 `QEvasion/train.parquet`、`QEvasion/test.parquet`、`QNLI/train.parquet`、`QNLI/validation.parquet`。首次加载 [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 需要本地缓存或联网。数据版本、文件校验值和模型参数见 [config.json](src/config.json)。

[主实验](src/run_experiment.py) 负责分组划分和迁移比较，[全文分段](src/run_chunked_experiment.py) 检验长回答截断的影响，[标注量实验](src/run_data_efficiency.py) 记录各次抽样索引，[统计分析](src/analyze_saved_results.py) 计算分组结果和置信区间。
