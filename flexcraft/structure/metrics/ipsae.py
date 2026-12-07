"""ipSAE2: directional interface predicted-aligned-error score for proteins, nucleic acids,
ligands and ions.

Implemented from the published definition (Dunbrack lab, "Res ipSAE adhuc loquuntur",
bioRxiv 2026, and the scoring table in the IPSAE2 repository's docs/REFERENCE.md); no code is
vendored from or imported from that package.

Directional score, aligning on molecule A and scoring molecule B. With ``sub`` the raw PAE (in
Angstrom) restricted to rows = aligned tokens of A and columns = scored tokens of B:

    mask   = isfinite(sub) & (sub <= pae_cutoff)    if any scored unit is protein / nucleic acid
           = isfinite(sub)                           if the scored units are ligand / ion only
    d0     = max(protein_min_d0, 1.24 * cbrt(max(n_protein_passing, 1) - 15) - 1.8)
                                                     per row, if a protein is among the scored units
           = fixed_d0 (2.0)                          otherwise
    tm     = 1 / (1 + (sub / d0) ** 2)
    counts = mask.sum(axis=1)
    means  = (tm * mask).sum(axis=1) / counts        (0 where counts == 0)
    score  = max(means);   n0 = counts[argmax(means)]

The mean runs over the units that PASS the mask, not over all scored units.

Boltz PAE orientation: ``pae[i, j]`` is the error of token j in the frame of token i, so
rows are the aligned molecule and columns the scored one.
"""

import numpy as np


def ipsae2_from_pae(raw_pae, align_mask, score_mask, apply_cutoff,
                    pae_cutoff=10.0, fixed_d0=2.0,
                    protein_scored_mask=None, protein_min_d0=1.0):
    """Directional ipSAE2 (align on `align_mask`, score `score_mask`).

    Args:
        raw_pae: (N, N) PAE in Angstrom, row = aligned token, column = scored token.
        align_mask: (N,) bool, tokens that may define an alignment frame.
        score_mask: (N,) bool, tokens being scored (ligand hydrogens already removed).
        apply_cutoff: apply `pae_cutoff` to the scored units. True when a protein or nucleic
            acid is scored; False for ligand / ion only.
        pae_cutoff: cutoff in Angstrom.
        fixed_d0: d0 used when no protein is scored (nucleic acid, ligand, ion).
        protein_scored_mask: optional (N,) bool, which scored tokens are protein. When given
            and any is set, d0 is the length-dependent protein formula, per aligned row.
        protein_min_d0: lower bound of the protein d0.

    Returns:
        (score, n0): the best-frame score and the number of passing scored units in that frame.
        (0.0, 0) when there is nothing to score.
    """
    raw_pae = np.asarray(raw_pae, dtype=np.float64)
    align_idx = np.where(np.asarray(align_mask, dtype=bool))[0]
    score_bool = np.asarray(score_mask, dtype=bool)
    score_idx = np.where(score_bool)[0]
    if align_idx.size == 0 or score_idx.size == 0:
        return 0.0, 0
    sub = raw_pae[np.ix_(align_idx, score_idx)]
    mask = np.isfinite(sub)
    if apply_cutoff:
        mask &= np.where(np.isfinite(sub), sub, np.inf) <= pae_cutoff
    sub = np.where(mask, sub, 0.0)  # masked entries never contribute; avoids inf/nan arithmetic
    counts = mask.sum(axis=1)

    protein_in_scored = None
    if protein_scored_mask is not None:
        protein_in_scored = np.asarray(protein_scored_mask, dtype=bool)[score_idx]
    if protein_in_scored is not None and protein_in_scored.any():
        n_protein = (mask & protein_in_scored[None, :]).sum(axis=1)
        d0 = np.maximum(
            protein_min_d0, 1.24 * np.cbrt(np.maximum(n_protein, 1) - 15.0) - 1.8)[:, None]
    else:
        d0 = float(fixed_d0)

    tm = 1.0 / (1.0 + (sub / d0) ** 2)
    summed = np.where(mask, tm, 0.0).sum(axis=1)
    means = np.divide(summed, counts, out=np.zeros(len(counts), dtype=np.float64),
                      where=counts > 0)
    best = int(np.argmax(means))
    return float(means[best]), int(counts[best])


# Boltz molecule-type codes (features["mol_type"]); Protenix results map onto the same codes.
MOL_PROTEIN, MOL_DNA, MOL_RNA, MOL_LIGAND = 0, 1, 2, 3
_POLYMER_TYPES = (MOL_PROTEIN, MOL_DNA, MOL_RNA)
_ELEMENT_UNKNOWN, _ELEMENT_HYDROGEN = 0, 1


def ipsae2_complex(raw_pae, binder_mask, mol_type, atom_to_token=None, ref_element=None,
                   drop_hydrogens=True, pae_cutoff=10.0, fixed_d0=2.0, protein_min_d0=1.0):
    """ipSAE2 of one structure's binder (protein) against everything else, aligned on the binder.

    The direction is always align-on-binder: the binder is a protein, and ipSAE2 aligns on the
    more complex molecule (protein > nucleic acid > ligand > ion). All non-binder tokens are
    pooled into a single scored set (upstream reports one score per unit pair; the existing
    `ipsae` here pools the same way). Because the scored set is never protein for the targets
    this is used on, d0 is the constant `fixed_d0`; the protein d0 branch is kept for reuse.

    Boltz tokenises a ligand per atom, so ligand tokens are atoms. Ligands get no PAE cutoff, so
    a stray hydrogen token would be scored at full weight and drag the mean down; with
    `drop_hydrogens` (and always for unknown elements) those tokens are removed, as
    `joltz_ligand_selection` does on the atom axis. This needs `atom_to_token` and
    `ref_element`; when either is None no token is dropped.

    Args:
        raw_pae: (N, N) PAE in Angstrom for ONE sample (row = aligned, column = scored).
        binder_mask: (N,) bool, the aligned molecule's tokens.
        mol_type: (N,) int token molecule-type codes.
        atom_to_token: optional (A, N) atom-to-token assignment (rows may be padding, all zero).
        ref_element: optional (A, E) one-hot element of every atom.

    Returns:
        (score, n0) as in `ipsae2_from_pae`.
    """
    binder = np.asarray(binder_mask, dtype=bool)
    mol_type = np.asarray(mol_type)
    align_mask = binder & (mol_type == MOL_PROTEIN)
    score_mask = ~binder
    if atom_to_token is not None and ref_element is not None:
        a2t = np.asarray(atom_to_token, dtype=np.float64)
        element = np.argmax(np.asarray(ref_element), axis=-1).astype(np.float64)
        per_token = np.maximum(a2t.sum(axis=0), 1.0)
        token_element = np.rint((a2t * element[:, None]).sum(axis=0) / per_token).astype(int)
        bad = token_element == _ELEMENT_UNKNOWN
        if drop_hydrogens:
            bad |= token_element == _ELEMENT_HYDROGEN
        score_mask &= ~((mol_type == MOL_LIGAND) & bad)
    apply_cutoff = bool(np.isin(mol_type[score_mask], _POLYMER_TYPES).any())
    protein_scored = score_mask & (mol_type == MOL_PROTEIN)
    return ipsae2_from_pae(
        raw_pae, align_mask, score_mask, apply_cutoff, pae_cutoff=pae_cutoff,
        fixed_d0=fixed_d0, protein_scored_mask=protein_scored, protein_min_d0=protein_min_d0)
