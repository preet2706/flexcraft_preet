"""Concatenate the `designability*.shard{i}of{n}.csv` files that `compute_designability.py --shard`
wrote into the plain `designability.csv` / `designability_per_seq.csv` of the same run.

    python3 scripts/merge_designability_shards.py --run_path runs/landscape/test_run
"""
import argparse, glob, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run_path", required=True)
args = ap.parse_args()
for stem in ("designability", "designability_per_seq"):
    plain = os.path.join(args.run_path, f"{stem}.csv")
    files = sorted(glob.glob(os.path.join(args.run_path, f"{stem}.shard*of*.csv")))
    if files and os.path.isfile(plain):     # rows finished by an earlier unsharded run
        files = [plain] + files
    if not files:
        print(f"{stem}: no shard files in {args.run_path}")
        continue
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    keys = [k for k in ("target", "attempt", "seq_index") if k in df]
    df = df.drop_duplicates(subset=keys, keep="last").sort_values(keys)
    out = plain
    df.to_csv(out, index=False)
    print(f"{stem}: merged {len(files)} shard(s) -> {out} ({len(df)} rows)")
