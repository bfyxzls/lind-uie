"""在 SSL 证书异常的网络环境下，手动下载 UIE 模型到本机缓存。

公司代理常导致:
  SSL: CERTIFICATE_VERIFY_FAILED
此时官方 Taskflow 自动下载会失败。本脚本用 verify=False 拉取文件。

用法（项目根目录、已激活 venv）:
    python scripts/download_uie_model.py
    python scripts/download_uie_model.py --model uie-mini
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import requests

# 与 paddlenlp 2.6.x Taskflow 内置 URL 对齐
UIE_FILES = {
    "uie-base": {
        "model_state.pdparams": (
            "https://bj.bcebos.com/paddlenlp/taskflow/information_extraction/uie_base_v1.1/model_state.pdparams",
            "47b93cf6a85688791699548210048085",
        ),
        "config.json": (
            "https://bj.bcebos.com/paddlenlp/taskflow/information_extraction/uie_base/config.json",
            "ad8b5442c758fb2dc18ea53b61e867f7",
        ),
        "vocab.txt": (
            "https://bj.bcebos.com/paddlenlp/taskflow/information_extraction/uie_base/vocab.txt",
            "1c1c1f4fd93c5bed3b4eebec4de976a8",
        ),
        "special_tokens_map.json": (
            "https://bj.bcebos.com/paddlenlp/taskflow/information_extraction/uie_base/special_tokens_map.json",
            "8b3fb1023167bb4ab9d70708eb05f6ec",
        ),
        "tokenizer_config.json": (
            "https://bj.bcebos.com/paddlenlp/taskflow/information_extraction/uie_base/tokenizer_config.json",
            "59acb0ce78e79180a2491dfd8382b28c",
        ),
    },
    "uie-mini": {
        "model_state.pdparams": (
            "https://bj.bcebos.com/paddlenlp/taskflow/information_extraction/uie_mini_v1.1/model_state.pdparams",
            "9a0805762c41b104d590c15fbe9b19fd",
        ),
        "config.json": (
            "https://bj.bcebos.com/paddlenlp/taskflow/information_extraction/uie_mini/config.json",
            "8ddebbf64c3f32a49e6f9e1c220e7322",
        ),
        "vocab.txt": (
            "https://bj.bcebos.com/paddlenlp/taskflow/information_extraction/uie_base/vocab.txt",
            "1c1c1f4fd93c5bed3b4eebec4de976a8",
        ),
        "special_tokens_map.json": (
            "https://bj.bcebos.com/paddlenlp/taskflow/information_extraction/uie_base/special_tokens_map.json",
            "8b3fb1023167bb4ab9d70708eb05f6ec",
        ),
        "tokenizer_config.json": (
            "https://bj.bcebos.com/paddlenlp/taskflow/information_extraction/uie_base/tokenizer_config.json",
            "59acb0ce78e79180a2491dfd8382b28c",
        ),
    },
}


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expect_md5: str) -> None:
    if dest.exists() and md5_of(dest) == expect_md5:
        print(f"[skip] {dest.name} 已存在且 MD5 正确")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {dest.name} ...")
    with requests.get(url, stream=True, timeout=120, verify=False) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        with tmp.open("wb") as out:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                out.write(chunk)
                done += len(chunk)
                if total:
                    pct = done * 100 // total
                    print(f"\r  {pct}% ({done}/{total})", end="", flush=True)
        print()

    got = md5_of(tmp)
    if got != expect_md5:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"MD5 不匹配: {dest.name} expect={expect_md5} got={got}")
    tmp.replace(dest)
    print(f"[ok] {dest}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="uie-base", choices=sorted(UIE_FILES))
    parser.add_argument(
        "--home",
        default=os.environ.get("PPNLP_HOME")
        or str(Path.home() / ".paddlenlp"),
        help="PaddleNLP 缓存根目录",
    )
    args = parser.parse_args()

    # 关闭 InsecureRequestWarning 刷屏
    try:
        import urllib3

        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    except Exception:
        pass

    target = Path(args.home) / "taskflow" / "information_extraction" / args.model
    print(f"目标目录: {target}")
    for name, (url, md5) in UIE_FILES[args.model].items():
        download(url, target / name, md5)
    print("\n完成。请重新运行: python examples/01_zero_shot_ner.py")


if __name__ == "__main__":
    main()
