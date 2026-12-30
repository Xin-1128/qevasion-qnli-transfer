"""默认离线核对已保存的结果。加 --train 从原始数据训练，输出到 output/。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def train():
    # 在线性代数库加载前统一 CPU 线程数，减少浮点运算顺序对临界样本的影响。
    config = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = str(config["torch_threads"])

    for script in ("run_experiment.py", "run_data_efficiency.py",
                   "run_chunked_experiment.py", "analyze_saved_results.py"):
        print(f"\n{script}", flush=True)
        subprocess.run([sys.executable, "-B", str(SRC / script)], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="训练全部模型并核对本次输出")
    args = parser.parse_args()
    if args.train:
        train()

    # 核对过程只读 CSV 和 JSON，不下载数据或模型。
    sys.path.insert(0, str(SRC))
    import check_results
    check_results.main(ROOT / ("output" if args.train else "results"))


if __name__ == "__main__":
    main()
