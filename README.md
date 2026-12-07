# MAS-PRT

Machine-Automated Scoring of Pup Retrieval Test

[Instruction manual](https://mas.readthedocs.io/)


MAS is a pipeline designed to score automatically the Pup Retrieval Test. It computes automatically multiple variables, including : 

- Time to first encounter
- Time to retrieve the pup
- Distance
- Size of the Nest

Article: Cáceres-Rodríguez A., Strauss B., Ferragu J., Pereira J., Iezzi D., Chavis P., Manzoni O.J. (2026). *Automated pup-level analysis reveals distinct effects of prenatal CBD and THC exposure on maternal retrieval*. bioRxiv, [doi:10.64898/2026.09.22.753513](https://doi.org/10.64898/2026.09.22.753513).

Software archive (Zenodo): all versions [10.5281/zenodo.23666984](https://doi.org/10.5281/zenodo.23666984); version 1.0.0 (code of the article, DeepLabCut 2): [10.5281/zenodo.24938718](https://doi.org/10.5281/zenodo.24938718). See `CITATION.cff` for how to cite.


[Installation guide](https://mas.readthedocs.io/en/latest/install.html#installation)


To work, MAS uses a DeepLabCut detection of both the pup and the dam, and an automated detection of the Nest using Detectron2

## Trained models

The trained models (DeepLabCut pose model `PRT-Benj-2024-01-30` and Detectron2 nest detector `Nest10`) are archived on Zenodo: [10.5281/zenodo.24935942](https://doi.org/10.5281/zenodo.24935942). On this branch importing MAS downloads nothing: run `python -m MAS.models_download <folder>` (downloads `Models.zip` from Zenodo, checks its SHA-256 and extracts it), then set `MAS_DLC_CONFIG` to `<folder>/Models/PRT-Benj-2024-01-30/config.yaml` and `MAS_NEST_MODEL` to `<folder>/Models/Nest10`.

## DeepLabCut version on this branch

The `main` branch currently contains the DeepLabCut 3.0.2 adaptation (Python 3.10–3.12), which runs the existing TensorFlow-trained model through DLC 3's TensorFlow engine. It has passed synthetic adapter and scoring checks only: **it has not been validated on real videos** against the published DeepLabCut 2 workflow. The original installation instructions and releases remain the reference for published analyses. See [DLC3 migration notes](DLC3_MIGRATION.md).

## Scoring thresholds

Pixel thresholds are set in `MAS/config.py`: `ENCOUNTER_THRESHOLD_PX` (100 px, dam head–pup distance counted as an encounter), `MIN_STEP_PX` (10 px, dam moves at or below this between frames are ignored as jitter, so total distance is a lower bound) and `NEST_BORDER_THRESHOLD` (10 px). The defaults are those of the published analyses; they depend on camera resolution and distance and should be checked for a new setup. Pixel distances are converted to cm with the dam's body length (`DAMSIZECM`).

## Tests

`python -m pytest tests -q` runs the scoring and statistical tests (no GPU or DLC needed); they also run automatically on GitHub for every change.


