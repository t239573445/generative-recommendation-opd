"""Build a prefix tree of legal SID tokens from the product catalog."""
from collections import defaultdict
import json
from pathlib import Path


def sid_key(sid):
    """Pack the three 13-bit codes into a key in the RecIF product mapping."""
    a, b, c = sid
    if not (0 <= a < 8192 and 0 <= b < 8192 and 0 <= c < 8192):
        raise ValueError(f"Invalid SID: {sid}")
    return a * 8192**2 + b * 8192 + c


def catalog_rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(columns=["sid"]):
            yield from batch.column(0).to_pylist()
    else:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    yield row["sid"] if isinstance(row, dict) else row


def load_catalog(path, tokenizer):
    """Map token-ID prefixes to all legal next-token IDs in the product catalog."""
    vocab = tokenizer.get_vocab()
    levels = [{} for _ in range(3)]
    children = defaultdict(set)
    for codes in catalog_rows(Path(path)):
        if isinstance(codes, str):
            codes = json.loads(codes)
        if len(codes) != 3:
            raise ValueError(f"Expected three Itemic codes, got {codes}")
        prefix = ()
        for pos, code in enumerate(codes):
            lookup = levels[pos]
            if code not in lookup:
                term = f"<s_{'abc'[pos]}_{code}>"
                if term not in vocab or tokenizer.encode(term, add_special_tokens=False) != [vocab[term]]:
                    raise ValueError(f"Missing or non-atomic catalog token {term}")
                lookup[code] = vocab[term]
            token_id = lookup[code]
            children[prefix].add(token_id)
            prefix = (*prefix, token_id)
    if not children:
        raise ValueError("The product catalog is empty")
    return {prefix: tuple(sorted(items)) for prefix, items in children.items()}
