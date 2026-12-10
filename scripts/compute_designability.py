"""Designability of the salad blueprints of a finished run (feeds manuscript figure panel b).

Designability of a backbone = the share of N ProteinMPNN sequences designed on it (default 10)
that Boltz-2 refolds onto that backbone: C-alpha RMSD of the prediction to the backbone below
--rmsd_cutoff (2 A) AND pLDDT above --plddt_cutoff (0.8; pLDDT is on a 0-1 scale here, like the
`plddt` column of results.csv). Every blueprint is scored as a MONOMER, so for a binder run
(mosaic) this is the designability of the binder backbone alone, ignoring the target. The saved
mosaic blueprints are single-chain binder backbones, so nothing is cut out.

Writes next to the run's results.csv:

    designability.csv           one row per blueprint (key columns, n_seqs, n_pass,
                               designability_pct, mean/min scrmsd, mean plddt)
    designability_per_seq.csv  one row per sampled sequence

With `--shard i/n` several processes (e.g. one per GPU) split one run; each writes
`designability.shard{i}of{n}.csv` / `designability_per_seq.shard{i}of{n}.csv`. Merge them with
`scripts/merge_designability_shards.py --run_path <run>` (writes the unsharded names).

Blueprint file names decide the key columns: landscape `design_{attempt}.pdb` ->
(attempt); mosaic `{target}_{attempt}.pdb` -> (target, attempt). `--run_kind` picks which.
Hybrid-averaged landscape runs also contain `design_{attempt}_{member}.pdb` /
`design_{attempt}_parent.pdb`; those are ignored. Resumable: finished blueprints are skipped.

    python3 scripts/compute_designability.py --run_path runs/landscape/test_run \\
        --run_kind landscape --pmpnn_path params/pmpnn/v_48_030.pkl
    python3 scripts/compute_designability.py --run_path runs/mosaic/mosaic_scan_n30 \\
        --run_kind mosaic --pmpnn_path params/solmpnn/v_48_030.pkl
"""

import os
import re
import glob

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp

import flexcraft.sequence.aa_codes as aas
from flexcraft.sequence.mpnn import make_pmpnn
from flexcraft.sequence.sample import sample, transform_logits, scale_by_temperature, forbid, norm_logits
from flexcraft.structure.boltz import Joltz2, JoltzSpec
from flexcraft.structure.metrics import RMSD
from flexcraft.utils import Keygen, parse_options
from flexcraft.utils.io import load_pdb

opt = parse_options(
    "Designability of salad blueprints: share of N ProteinMPNN sequences that Boltz-2 refolds",
    run_path="runs/landscape/test_run",
    run_kind="landscape",           # landscape: design_{attempt}.pdb | mosaic: {target}_{attempt}.pdb
    pmpnn_path="params/pmpnn/v_48_030.pkl",
    boltz_path="./params/boltz/",
    num_seqs=10,
    temperature=0.1,
    rmsd_cutoff=2.0,
    plddt_cutoff=0.8,
    num_recycle=4,
    limit=0,                        # >0: only the first `limit` blueprints (smoke tests)
    shard="0/1",                    # "i/n": only blueprints with index % n == i; writes
                                    # designability[_per_seq].shard{i}of{n}.csv -- concatenate the
                                    # shards into designability.csv afterwards (see docstring)
    resume="True",
    seed=42,
)
assert opt.run_kind in ("landscape", "mosaic"), "--run_kind must be landscape or mosaic"
key = Keygen(opt.seed)

# --- blueprints ---------------------------------------------------------------------------
PATTERNS = {"landscape": re.compile(r"^design_(\d+)\.pdb$"),
            "mosaic": re.compile(r"^(.+)_(\d+)\.pdb$")}


def list_blueprints():
    rows = []
    for path in sorted(glob.glob(os.path.join(opt.run_path, "blueprints", "*.pdb"))):
        m = PATTERNS[opt.run_kind].match(os.path.basename(path))
        if m is None:
            continue
        if opt.run_kind == "landscape":
            rows.append(dict(attempt=int(m.group(1)), path=path))
        else:
            rows.append(dict(target=m.group(1), attempt=int(m.group(2)), path=path))
    rows.sort(key=lambda r: (r.get("target", ""), r["attempt"]))
    return rows


KEYS = ["attempt"] if opt.run_kind == "landscape" else ["target", "attempt"]
blueprints = list_blueprints()
if opt.limit > 0:
    blueprints = blueprints[:opt.limit]
shard_i, shard_n = (int(v) for v in opt.shard.split("/"))
assert 0 <= shard_i < shard_n, "--shard must be i/n with 0 <= i < n"
blueprints = blueprints[shard_i::shard_n]
suffix = "" if shard_n == 1 else f".shard{shard_i}of{shard_n}"
assert blueprints, f"no blueprints found under {opt.run_path}/blueprints/"
print(f"{len(blueprints)} blueprints ({opt.run_kind}) in {opt.run_path}")

out_main = os.path.join(opt.run_path, f"designability{suffix}.csv")
out_seq = os.path.join(opt.run_path, f"designability_per_seq{suffix}.csv")
done = set()
main_rows, seq_rows = [], []
if opt.resume == "True" and os.path.isfile(out_main) and os.path.isfile(out_seq):
    prev = pd.read_csv(out_main)
    main_rows = prev.to_dict("records")
    seq_rows = pd.read_csv(out_seq).to_dict("records")
    done = {tuple(r[k] for k in KEYS) for r in main_rows}
    print(f"resuming: {len(done)} blueprints already done")


def flush():
    pd.DataFrame(main_rows).to_csv(out_main, index=False)
    pd.DataFrame(seq_rows).to_csv(out_seq, index=False)


# --- models -------------------------------------------------------------------------------
pmpnn = jax.jit(make_pmpnn(opt.pmpnn_path, eps=0.05))
sampler = sample(pmpnn, logit_transform=transform_logits([
    scale_by_temperature(temperature=opt.temperature),
    forbid("C", aas.PMPNN_CODE),
    norm_logits,
]))
joltz_model = Joltz2(cache=opt.boltz_path)
joltz_pred = joltz_model.predictor(num_recycle=opt.num_recycle, num_samples=1)
rmsd_ca = RMSD(atoms=["CA"])

# --- main loop ----------------------------------------------------------------------------
for n, bp in enumerate(blueprints):
    ident = tuple(bp[k] for k in KEYS)
    if ident in done:
        continue
    design = load_pdb(bp["path"])
    pmpnn_data = design.drop_aa()
    scrmsd, plddt, passed = [], [], []
    for s in range(opt.num_seqs):
        sampled, _ = sampler(key(), pmpnn_data)
        seq_data = pmpnn_data.update(aa=aas.translate(sampled["aa"], aas.PMPNN_CODE, aas.AF2_CODE))
        sequence = seq_data.to_sequence_string(code=aas.AF2_CODE)
        result = joltz_pred(key(), JoltzSpec().add_protein(sequence)).result
        predicted = result.to_data()
        assert predicted.size == design.size, (
            f"{bp['path']}: predicted {predicted.size} residues vs blueprint {design.size}")
        r = float(rmsd_ca(predicted, design))
        p = float(jnp.mean(result.plddt))
        ok = (r < opt.rmsd_cutoff) and (p > opt.plddt_cutoff)
        scrmsd.append(r); plddt.append(p); passed.append(ok)
        seq_rows.append({**{k: bp[k] for k in KEYS}, "seq_index": s, "sequence": sequence,
                         "scrmsd": r, "plddt": p, "passed": bool(ok)})
    main_rows.append({**{k: bp[k] for k in KEYS}, "n_seqs": opt.num_seqs,
                      "n_pass": int(sum(passed)),
                      "designability_pct": 100.0 * float(np.mean(passed)),
                      "mean_scrmsd": float(np.mean(scrmsd)), "min_scrmsd": float(np.min(scrmsd)),
                      "mean_plddt": float(np.mean(plddt))})
    print(f"[{n + 1}/{len(blueprints)}] {ident}: {sum(passed)}/{opt.num_seqs} pass, "
          f"mean scRMSD {np.mean(scrmsd):.2f}, mean pLDDT {np.mean(plddt):.2f}", flush=True)
    if (n + 1) % 10 == 0:
        flush()
flush()
print("wrote", out_main)
