# StructureDCA Release Notes

## Version 1.1.x

This update preserves the overall behavior of StructureDCA while introducing small implementation and output changes.

- Structure parsing now relies entirely on Biopython.
- Added support for `.cif` (mmCIF) files as 3D structure inputs.
- When `ignore_hydrogen_atoms=True`, hydrogen atoms are also ignored when calculating Relative Solvent Accessibility (RSA). This behavior was missing in version 1.0.x and can produce very small changes in `StructureDCA[RSA]` predictions.
- In 1.1.2, water molecules are now removed before computing Relative Solvent Accessibility (RSA). We noticed that Biopython's ShrakeRupley() includes water atoms in its calculation, which is not the behavior we want. Since most 3D structures do not contain water atoms, this change should not affect predictions in most cases. None of the structures used in the original StructureDCA publication [1] were affected.

## Version 1.0.x

- First release of the StructureDCA Python package, accompanying the first publication on StructureDCA [1]


## References

[1] [Matsvei Tsishyn, Hugo Talibart, Marianne Rooman, Fabrizio Pucci. Structure-informed direct coupling analysis improves protein mutational landscape predictions. BioRxiv](https://www.biorxiv.org/content/10.64898/2026.03.27.714804v1)
