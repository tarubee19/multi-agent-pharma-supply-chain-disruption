"""
Content-level verification of a generated dataset (independent of parquet byte layout / library versions).

    python verify.py make  data  MANIFEST_content.json     # record
    python verify.py check data  MANIFEST_content.json     # compare; exit code 1 on mismatch

For every parquet file we hash the *values* (pandas hash of rows, order-sensitive) plus the schema.
"""
import glob
import hashlib
import json
import os
import sys

import pandas as pd


def digest(path):
    df = pd.read_parquet(path)
    h = hashlib.sha256()
    h.update(("|".join(f"{c}:{df[c].dtype}" for c in df.columns) + f"|{len(df)}").encode())
    for c in df.columns:                       # column-wise to keep memory low
        col = df[c]
        if col.dtype == object:
            col = col.astype(str)
        h.update(pd.util.hash_pandas_object(col, index=False).values.tobytes())
    return h.hexdigest()


def collect(root):
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True)):
        out[os.path.relpath(f, root)] = digest(f)
    return out


if __name__ == "__main__":
    mode, root, mf = sys.argv[1:4]
    cur = collect(root)
    if mode == "make":
        json.dump(cur, open(mf, "w"), indent=0, sort_keys=True)
        print(len(cur), "files recorded")
    else:
        ref = json.load(open(mf))
        miss = sorted(set(ref) - set(cur)); extra = sorted(set(cur) - set(ref))
        bad = sorted(k for k in ref if k in cur and cur[k] != ref[k])
        print(f"files: ref {len(ref)} / found {len(cur)}; missing {len(miss)}, extra {len(extra)}, content mismatch {len(bad)}")
        for k in (miss + extra + bad)[:20]:
            print("  !", k)
        sys.exit(1 if (miss or bad) else 0)
