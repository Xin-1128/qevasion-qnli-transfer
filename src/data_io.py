"""按固定版本读取两个数据集，下载后和本地读取时都校验文件。"""
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Dataset
from huggingface_hub import hf_hub_download


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUTPUT = PROJECT / "output"
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))


def data_file(name, split):
    """先找本地 Parquet，单独下载项目时再从指定版本取同一个文件。"""
    relative = f"{name}/{split}.parquet"
    expected = CONFIG["data_sha256"][relative]
    code, folder = {"QEvasion": ("qe", "data"), "QNLI": ("qnli", "qnli")}[name]
    path = PROJECT / "data" / relative
    if not path.exists():
        path = PROJECT.parent / "原始数据" / relative
    if not path.exists():
        path = Path(hf_hub_download(
            repo_type="dataset",
            repo_id=CONFIG[code + "_dataset"],
            revision=CONFIG[code + "_revision"],
            filename=f"{folder}/{split}-00000-of-00001.parquet",
        ))
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"原始数据与指定版本不一致：{path}")
    return path


def read_dataset(name):
    splits = {"QEvasion": ("train", "test"), "QNLI": ("train", "validation")}
    return {s: Dataset(pq.read_table(data_file(name, s))) for s in splits[name]}
