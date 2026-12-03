# Licence for the trained Pheno-MYCN weights

The model file in this folder (`pheno_mycn_k6_fold9.ckpt`) and its results file
(`fold9_result.csv`) are **not** covered by the GPL-3.0 licence of the
PhenoTrace source code.

## Terms

Copyright (C) 2024-2026 Dr Olga Fourkioti and Dr Binghao Chai.

The weights are licensed under the
[Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International
licence (CC BY-NC-ND 4.0)](https://creativecommons.org/licenses/by-nc-nd/4.0/),
for non-commercial academic research only.

Any commercial use requires prior written permission from **both** the authors
of this repository (contact: Chris Bakal, chris.bakal@icr.ac.uk, lead contact)
**and** the authors of the UNI encoder (https://github.com/mahmoodlab/UNI).

## Why the weights have a separate licence

Pheno-MYCN was trained on tile features computed with the
[UNI encoder](https://github.com/mahmoodlab/UNI) (Mahmood Lab), which is released
under CC BY-NC-ND 4.0. UNI's terms treat models trained on UNI outputs as
derivatives of UNI and prohibit their commercial use without prior approval.
The weights are therefore a UNI derivative and cannot be released under
GPL-3.0, which allows commercial use. The source code contains no UNI-derived
material and stays under GPL-3.0.

## Citation

If you use the weights, please cite both the PhenoTrace paper and UNI:

> Chai, B.\*, Fourkioti, O.\*, Naidoo, R., De Vries, M., Waqar Ahmed, S.,
> Jacques, T., George, S., Chesler, L., Hutchinson, J. C. & Bakal, C. *Mapping
> the morphological footprint of oncogenic alterations in routine histology.*
> bioRxiv (2026). https://doi.org/10.64898/2026.08.20.745848
> (\*equal contribution; BibTeX in the [main README](../../README.md#citation))

> Chen, R. J. *et al.* Towards a general-purpose foundation model for
> computational pathology. *Nat. Med.* **30**, 850–862 (2024).
