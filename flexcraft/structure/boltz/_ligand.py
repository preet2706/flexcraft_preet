"""Extract ligand atoms from a Boltz/Joltz prediction, for use with LigandMPNN.

In a hallucination pipeline the ligand's coordinates come from the predicted complex, not
from a file: the diffusion module places the ligand, and that pose is what the designed
binder should be scored against. This module pulls those atoms back out of a `JoltzResult`.

Boltz tokenizes a small molecule one atom per token, so ligand coordinates live in the
atom-level sample array, while `mol_type` identifies non-protein tokens and `ref_element`
carries each atom's element.
"""

import dataclasses

import numpy as np
import jax.numpy as jnp

from flexcraft.files.ligand import LigandAtoms, ligand_bucket

# Boltz molecule types, per token.
MOL_TYPE_PROTEIN = 0
MOL_TYPE_DNA = 1
MOL_TYPE_RNA = 2
MOL_TYPE_LIGAND = 3

# Everything that is not protein. LigandMPNN was trained with "not protein and not water" as
# its atom context, so nucleic acid atoms count as ligand context too.
NON_PROTEIN_MOL_TYPES = (MOL_TYPE_DNA, MOL_TYPE_RNA, MOL_TYPE_LIGAND)


def _features_of(source):
    """The Boltz feature dict of a JoltzInput or a JoltzResult."""
    if hasattr(source, "features"):
        return source.features
    return source.data["features"]


@dataclasses.dataclass
class LigandSelection:
    """Which atoms of a Boltz prediction are ligand context.

    This is the part of ligand extraction that cannot be traced: the number of ligand atoms
    depends on the *values* of `mol_type` and `ref_element`, so the selection has to be made
    host-side, once, from a concrete feature dict. Everything that follows - gathering the
    coordinates each optimization step - is a fixed-shape gather and traces fine.

    Attributes:
        atom_index: (num_atoms,) int32 indices into Boltz's atom array. Padded entries point
            at atom 0 and are masked.
        elements: (num_atoms,) int32 atomic numbers, 0 for padding.
        mask: (num_atoms,) bool, False for padding.
    """

    atom_index: np.ndarray
    elements: np.ndarray
    mask: np.ndarray

    def __len__(self) -> int:
        return int(self.atom_index.shape[0])

    @property
    def num_valid(self) -> int:
        """Number of real (unpadded) ligand atoms."""
        return int(self.mask.sum())


def joltz_ligand_selection(source, mol_types=NON_PROTEIN_MOL_TYPES, num_atoms=None,
                           drop_hydrogens=True) -> LigandSelection:
    """Decide which atoms of a Boltz input or prediction are ligand context.

    Call this once per target, host-side, on a concrete `JoltzInput` (e.g. the one built in a
    pipeline's `build_condition`) and close the result over the loss. Calling it on traced
    features raises, because the selection's shape depends on their values.

    Args:
        source: a `JoltzInput` or `JoltzResult` with concrete features.
        mol_types: Boltz molecule types to treat as ligand context.
        num_atoms: static number of ligand atoms to pad to. Defaults to the smallest
            `flexcraft.files.ligand.LIGAND_BUCKETS` entry that fits.
        drop_hydrogens: if True, exclude hydrogens and unknown elements.

    Returns:
        A `LigandSelection`. A prediction with no non-protein atoms yields a single masked
        dummy atom, since LigandMPNN has no zero-atom code path.
    """
    features = _features_of(source)
    atom_to_token = np.asarray(features["atom_to_token"][0])
    mol_type = np.asarray(features["mol_type"][0])
    elements = np.asarray(
        jnp.argmax(features["ref_element"][0], axis=-1)).astype(np.int32)

    selected_tokens = np.isin(mol_type, np.asarray(mol_types))
    keep = np.einsum(
        "at,t->a", atom_to_token, selected_tokens.astype(atom_to_token.dtype)) > 0
    # Boltz pads the atom array; padding atoms sit at the origin with element 0, which would
    # otherwise be the nearest "ligand atom" to most residues.
    keep &= elements > 0
    if "atom_pad_mask" in features:
        keep &= np.asarray(features["atom_pad_mask"][0]) > 0
    if drop_hydrogens:
        keep &= elements != 1

    index = np.flatnonzero(keep).astype(np.int32)
    if index.size == 0:
        index = np.zeros((1,), dtype=np.int32)
        valid_elements = np.zeros((1,), dtype=np.int32)
        valid_mask = np.zeros((1,), dtype=np.bool_)
    else:
        valid_elements = elements[index]
        valid_mask = np.ones((index.size,), dtype=np.bool_)

    if num_atoms is None:
        num_atoms = ligand_bucket(index.size)
    if num_atoms < index.size:
        raise ValueError(
            f"cannot pad {index.size} ligand atoms down to {num_atoms}")
    padding = num_atoms - index.size
    if padding:
        index = np.concatenate([index, np.zeros((padding,), dtype=np.int32)])
        valid_elements = np.concatenate(
            [valid_elements, np.zeros((padding,), dtype=np.int32)])
        valid_mask = np.concatenate(
            [valid_mask, np.zeros((padding,), dtype=np.bool_)])
    return LigandSelection(
        atom_index=index, elements=valid_elements, mask=valid_mask)


def ligand_fields_from_selection(result, selection: LigandSelection,
                                 sample_index=None) -> dict:
    """Gather a selection's ligand coordinates from a prediction, inside or outside jit.

    The gather has a fixed shape and concrete indices, so this is safe to call from a traced
    loss - unlike `ligand_from_joltz`, which converts features to numpy and therefore only
    works host-side.

    Args:
        result: a `JoltzResult`, possibly holding traced sample coordinates.
        selection: the `LigandSelection` for this target.
        sample_index: which diffusion sample to take. `None` keeps every sample, giving
            `(num_samples, num_atoms, 3)` positions, which `batch_ligand_mpnn` maps over.

    Returns:
        Dictionary with "ligand_positions", "ligand_elements" and "ligand_mask", ready to
        pass to `DesignData.with_ligand`.
    """
    coordinates = _atom_coordinates(result)
    if coordinates.ndim == 3 and sample_index is not None:
        coordinates = coordinates[sample_index]
    positions = jnp.take(coordinates, jnp.asarray(selection.atom_index), axis=-2)
    # zero the padded slots so they cannot carry a stray real coordinate
    positions = positions * jnp.asarray(selection.mask, dtype=positions.dtype)[:, None]
    return dict(
        ligand_positions=positions,
        ligand_elements=jnp.asarray(selection.elements, dtype=jnp.int32),
        ligand_mask=jnp.asarray(selection.mask, dtype=jnp.bool_))


def _atom_coordinates(result):
    """Atom-level coordinates from a JoltzResult.

    Returns `(num_atoms, 3)` for a single prediction and `(num_samples, num_atoms, 3)` when
    the result holds several diffusion samples. This mirrors the indexing
    `JoltzResult._transform_sampled` applies before converting to per-residue atom24.
    """
    samples = result.data["samples"]
    # single-sample results are (rollout, atoms, 3); multi-sample are
    # (samples, rollout, atoms, 3). In both cases the axis before the atom axis is indexed
    # at 0, exactly as _transform_sampled does.
    return samples[..., 0, :, :]


def ligand_from_joltz(result, mol_types=NON_PROTEIN_MOL_TYPES, sample_index=None,
                      drop_hydrogens=True) -> LigandAtoms:
    """Extract the non-protein atoms of a Boltz prediction as `LigandAtoms`.

    Args:
        result: a `JoltzResult`.
        mol_types: Boltz molecule types to treat as ligand context. Defaults to every
            non-protein type (DNA, RNA and small molecule).
        sample_index: which diffusion sample to take coordinates from. Defaults to the
            result's own best-sample selection for a multi-sample result.
        drop_hydrogens: if True, drop hydrogens and unknown elements outright.

    Returns:
        LigandAtoms for the predicted ligand pose. If the prediction has no non-protein
        atoms, returns `LigandAtoms.empty()`.
    """
    features = result.data["features"]
    atom_to_token = np.asarray(features["atom_to_token"][0])
    mol_type = np.asarray(features["mol_type"][0])
    elements = np.asarray(
        jnp.argmax(features["ref_element"][0], axis=-1)).astype(np.int32)

    selected_tokens = np.isin(mol_type, np.asarray(mol_types))
    keep = np.einsum("at,t->a", atom_to_token, selected_tokens.astype(atom_to_token.dtype)) > 0
    # Boltz pads the atom array to a multiple of 32. Padding atoms sit at the origin with
    # element 0, which would otherwise be the nearest "ligand atom" to most residues.
    keep &= elements > 0
    if "atom_pad_mask" in features:
        keep &= np.asarray(features["atom_pad_mask"][0]) > 0
    if drop_hydrogens:
        keep &= elements != 1

    coordinates = _atom_coordinates(result)
    if coordinates.ndim == 3:
        if sample_index is None:
            # match the result's own best-sample choice, which atom24 makes by mean PAE
            pae = np.asarray(result.pae)
            sample_index = int(np.argmin(pae.mean(axis=(-1, -2)))) if pae.ndim == 3 else 0
        coordinates = coordinates[sample_index]
    coordinates = np.asarray(coordinates, dtype=np.float32)

    if not keep.any():
        return LigandAtoms.empty()
    return LigandAtoms(
        positions=coordinates[keep],
        elements=elements[keep],
        mask=np.ones((int(keep.sum()),), dtype=np.bool_))


def joltz_ligand_fields(result, num_atoms=None, mol_types=NON_PROTEIN_MOL_TYPES,
                        per_sample=False, drop_hydrogens=True) -> dict:
    """Build the `ligand_*` DesignData fields from a Boltz prediction.

    Args:
        result: a `JoltzResult`.
        num_atoms: static number of ligand atoms to pad to. Defaults to the smallest
            `flexcraft.files.ligand.LIGAND_BUCKETS` entry that fits, which keeps `jax.jit`
            from recompiling as the ligand changes between designs.
        mol_types: Boltz molecule types to treat as ligand context.
        per_sample: if True, return a `(num_samples, num_atoms, 3)` position array holding
            every diffusion sample's pose, for use with
            `flexcraft.sequence.ligand_mpnn.batch_ligand_mpnn`.
        drop_hydrogens: if True, drop hydrogens and unknown elements outright.

    Returns:
        Dictionary with "ligand_positions", "ligand_elements" and "ligand_mask", ready to
        pass to `DesignData.with_ligand`.
    """
    ligand = ligand_from_joltz(
        result, mol_types=mol_types, drop_hydrogens=drop_hydrogens)
    if num_atoms is None:
        num_atoms = ligand_bucket(len(ligand))
    fields = ligand.to_data_fields(num_atoms=num_atoms)
    if not per_sample:
        return fields

    coordinates = _atom_coordinates(result)
    if coordinates.ndim != 3:
        # a single-sample result has only one pose; add the sample axis for consistency
        return dict(fields, ligand_positions=fields["ligand_positions"][None])

    poses = []
    for index in range(coordinates.shape[0]):
        sample = ligand_from_joltz(
            result, mol_types=mol_types, sample_index=index,
            drop_hydrogens=drop_hydrogens)
        poses.append(sample.pad(num_atoms).positions)
    return dict(fields, ligand_positions=jnp.asarray(np.stack(poses, axis=0)))
