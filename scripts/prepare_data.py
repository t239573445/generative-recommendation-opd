"""Convert every usable split=0 Product Rec row and every official Product test row."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/OpenOneRec/data/onerec_data/sft"))
from product_rec import process_row, PRODUCT_CLICK_PROMPTS, VIDEO_WATCH_PROMPTS

DOMAIN = {**dict.fromkeys(VIDEO_WATCH_PROMPTS, b"video"), **dict.fromkeys(PRODUCT_CLICK_PROMPTS, b"product")}


SID = re.compile(r"<\|sid_begin\|><s_a_(\d+)><s_b_(\d+)><s_c_(\d+)><\|sid_end\|>")


def codes(text):
    items = [tuple(map(int, groups)) for groups in SID.findall(text)]
    if not items or SID.sub("", text).strip():
        raise ValueError("Malformed target SIDs")
    return items


class SidMapping:
    """Direct integer lookup. A negative first code denotes an unmapped item ID."""
    def __init__(self, path):
        source = pq.ParquetFile(path)
        pids = source.read(columns=["pid"]).column(0).to_numpy()
        self.table = np.full((int(pids.max()) + 1, 3), -1, dtype=np.int16)
        counts = np.bincount(pids)
        duplicates = np.flatnonzero(counts > 1)
        for batch in source.iter_batches(columns=["pid","sid"]):
            p = batch["pid"].to_numpy()
            arr = batch["sid"]
            if np.any(p < 0) or not np.all(np.diff(arr.offsets.to_numpy()) == 3):
                raise ValueError(f"Invalid PID or SID length in {path}")
            v = arr.flatten().to_numpy().reshape(-1,3)
            if np.any((v < 0) | (v >= 8192)):
                raise ValueError(f"Invalid SID code in {path}")
            self.table[p] = v
        self.conflicting_pids = set()
        if duplicates.size:
            previous = {}
            repeated = pa.array(duplicates)
            for batch in source.iter_batches(columns=["pid","sid"]):
                dup = batch.filter(pc.is_in(batch["pid"], value_set=repeated))
                for row in dup.to_pylist():
                    pid, sid = row["pid"], tuple(row["sid"])
                    if pid in previous and previous[pid] != sid:
                        self.conflicting_pids.add(pid)
                    previous[pid] = sid
            # The upstream dict(zip(pid, sid)) retains the last source row.
            for pid, sid in previous.items():
                self.table[pid] = sid
        print(f"{path}: {len(pids)} entries, {np.count_nonzero(counts)} distinct item IDs, {len(self.conflicting_pids)} conflicting IDs (upstream last row wins)", flush=True)

    def __contains__(self, pid):
        return pid is not None and 0 <= pid < len(self.table) and int(pid) == pid and self.table[int(pid), 0] >= 0

    def __getitem__(self, pid):
        return self.table[int(pid)]


def history_digest(messages):
    user = messages[-1]["content"]
    if [m["role"] for m in messages] != ["system","user"]:
        raise ValueError("Unexpected roles in Product Rec prompt")
    text = user if isinstance(user, str) else "".join(block["text"] for block in user)
    h = hashlib.sha256()
    domains = set()
    for line in text.splitlines():
        label, marker, sids = line.partition("<|sid_begin|>")
        if not marker:
            continue
        domain = DOMAIN[label]
        if domain in domains:
            raise ValueError("Repeated history domain in a single prompt")
        domains.add(domain)
        h.update(domain + b"\x00" + (marker+sids).encode("ascii") + b"\x00")
    if not domains:
        raise ValueError("No usable SID history in prompt")
    return h.digest()


def targets_key(sids):
    return tuple(sorted(set(map(tuple,sids))))


@contextmanager
def write_dataset(path):
    n = 0
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="."+path.name+"-",delete=False) as stream:
        tmp = Path(stream.name)
        def add(record):
            nonlocal n
            encoded = (json.dumps(record,ensure_ascii=False,separators=(",",":"))+"\n").encode("utf-8")
            stream.write(encoded)
            n += 1
        try:
            yield add
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    if not n:
        tmp.unlink()
        raise ValueError(f"No rows for {path}")
    tmp.replace(path)
    print(f"{path}: {n} rows", flush=True)


def convert_eval(data, out, product):
    f = pq.ParquetFile(data/"benchmark_data/product/product_test.parquet")
    histories = {}
    uids = set()
    ids = set()
    target_count = 0
    with write_dataset(out/"eval.jsonl") as add:
        offset = 0
        for batch in f.iter_batches(columns=["messages","metadata"],batch_size=512):
            for record in batch.to_pylist():
                meta = json.loads(record["metadata"])
                messages = json.loads(record["messages"])
                uuid, uid = meta["uuid"], meta["uid"]
                if uuid in ids or uid in uids:
                    raise ValueError("Duplicate user or UUID in official Product test")
                uids.add(uid)
                ids.add(uuid)
                sids = codes(meta["answer"])
                iids = meta["answer_iid"]
                if len(sids) != len(iids) or any(iid not in product or tuple(product[iid])!=sid for iid,sid in zip(iids,sids)):
                    raise ValueError(f"Incorrect SID/IID test targets for {uuid}")
                h = history_digest(messages)
                histories.setdefault(h,set()).add(targets_key(sids))
                target_count += len(iids)
                add({"sample_id":uuid,"source_row":offset,"uid":uid,"messages":messages,
                     "target_sids":sids,"target_iids":iids})
                offset += 1
        if offset != f.metadata.num_rows:
            raise ValueError("Incomplete official test output")
    print(f"Verified {target_count} test target IID→SID mappings and {len(uids)} unique test UIDs and UUIDs",flush=True)
    return uids, histories, target_count


def convert_train(data, out, video, product, test_users, test_histories, seed):
    f = pq.ParquetFile(data/"onerec_bench_release.parquet")
    columns = ["uid","split","hist_longview_video_list","hist_goods_pid","target_goods_pid"]
    stats = Counter()
    train_uids = set()
    offset = 0
    with write_dataset(out/"train.jsonl") as add:
        for batch in f.iter_batches(columns=columns,batch_size=512):
            for r in batch.to_pylist():
                i = offset
                offset += 1
                if r["split"] != 0:
                    stats["other_split"] += 1
                    continue
                uid = r["uid"]
                if uid in test_users or uid in train_uids:
                    raise ValueError(f"Non-disjoint or duplicate UID at raw train row {i}")
                train_uids.add(uid)
                if not r["target_goods_pid"]:
                    stats["no_target"] += 1
                    continue
                if not (r["hist_longview_video_list"] or r["hist_goods_pid"]):
                    stats["no_history"] += 1
                    continue
                random.seed(seed+i)
                converted = process_row(r,video,product)
                if not converted:
                    stats["unmapped_target_or_history"] += 1
                    continue
                messages = json.loads(converted["messages"])
                answer = codes(messages.pop()["content"][0]["text"])
                iids = [iid for iid in r["target_goods_pid"][:10] if iid in product]
                if len(iids) != len(answer) or any(tuple(product[iid]) != sid for iid,sid in zip(iids,answer)):
                    raise ValueError(f"Incorrect SID/IID train targets at {i}")
                h = history_digest(messages)
                if h in test_histories:
                    stats["same_ordered_history_as_test"] += 1
                    if targets_key(answer) in test_histories[h]:
                        stats["same_history_and_targets_as_test"] += 1
                add({"sample_id":f"product-split0-{i}","source_row":i,"uid":uid,"messages":messages,
                     "target_sids":answer,"target_iids":iids})
                stats["written"] += 1
                if stats["written"] % 25000 == 0:
                    print(f"Converted {stats['written']} train rows", flush=True)
    print("Raw rows:",offset,"distinct split=0 UIDs:",len(train_uids),"train/test UID overlap:",len(train_uids & test_users),flush=True)
    print(json.dumps(stats,sort_keys=True),flush=True)
    return stats,offset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    product = SidMapping(a.data/"product_pid2sid.parquet")
    users,histories,target_count = convert_eval(a.data,a.out,product)
    video = SidMapping(a.data/"video_ad_pid2sid.parquet")
    stats,raw_count = convert_train(a.data,a.out,video,product,users,histories,a.seed)
    print(f"{raw_count} raw rows, {stats['written']} training samples, "
          f"{len(users)} test users, {target_count} mapped test targets")


if __name__ == "__main__":
    main()
