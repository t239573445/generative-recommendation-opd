"""Download OneRec weights or the RecIF Product data from ModelScope."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"student": "OneRec-1.7B", "teacher": "OneRec-8B"}


def fetch(base, folder, name):
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"Invalid asset path: {name}")
    target = folder / name
    if target.is_file() and target.stat().st_size:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {target.name}", flush=True)
    for attempt in range(3):
        with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            pending = Path(stream.name)
            try:
                with urlopen(f"{base}/{name}", timeout=180) as response:
                    size = response.headers.get("Content-Length")
                    if response.headers.get_content_type() == "text/html":
                        raise ValueError(f"Unexpected HTML for {name}")
                    while chunk := response.read(8 << 20):
                        stream.write(chunk)
                    if not stream.tell() or (size and stream.tell() != int(size)):
                        raise OSError(f"Incomplete download: {name}")
                stream.close()
                pending.replace(target)
                return target
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
            finally:
                pending.unlink(missing_ok=True)


def download(group, root):
    if group == "data":
        base = "https://modelscope.cn/datasets/OpenOneRec/OpenOneRec-RecIF/resolve/master"
        for name in ("onerec_bench_release.parquet", "product_pid2sid.parquet",
                     "video_ad_pid2sid.parquet", "benchmark_data/product/product_test.parquet",
                     "benchmark_data/sid2iid.json"):
            fetch(base, root / "data", name)
        return
    model = MODELS[group]
    folder = root / "models" / model
    base = f"https://modelscope.cn/models/OpenOneRec/{model}/resolve/master"
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "added_tokens.json", "merges.txt", "vocab.json"):
        fetch(base, folder, name)
    index = fetch(base, folder, "model.safetensors.index.json")
    for shard in sorted(set(json.loads(index.read_text())["weight_map"].values())):
        fetch(base, folder, shard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=(*MODELS, "data"), action="append",
                        help="Repeat to select groups. Download all by default.")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    for group in args.group or ("data", *MODELS):
        download(group, args.root)
