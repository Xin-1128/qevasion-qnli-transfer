"""默认离线核对 results。加 --train 执行完整实验，输出到独立的 output 目录。"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="运行全部训练和分析")
    args = parser.parse_args()
    if args.train:
        for script in ("run_experiment.py", "run_data_efficiency.py",
                       "run_chunked_experiment.py", "analyze_saved_results.py"):
            print(f"\n{script}", flush=True)
            subprocess.run([sys.executable, "-B", str(SRC / script)], cwd=ROOT, check=True)
    sys.path.insert(0, str(SRC))
    import check_results
    check_results.main(ROOT / ("output" if args.train else "results"))


if __name__ == "__main__":
    main()
