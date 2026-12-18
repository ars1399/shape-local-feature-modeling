# GLINT modelling project

Scripts and data for modelling the role of shape and local features in object recognition and learning.

Preprint can be found here: https://www.biorxiv.org/content/10.64898/2026.11.12.765986v1

License:
All code related to the modeling is under the MIT license; however, stimuli used to train and test models were originally from Ecoset image set, and any use of them should follow its license (Mehrer et al., 2021). 

J. Mehrer,C.J. Spoerer,E.C. Jones,N. Kriegeskorte, & T.C. Kietzmann,  An ecologically motivated image dataset for deep learning yields better models of human vision, Proc. Natl. Acad. Sci. U.S.A. 118 (8) e2011417118, https://doi.org/10.1073/pnas.2011417118 (2021).

## Repository contents

- `ml/glint_extract_acts_v3.py`: extracts model activations from stimuli.
- `ml/model_loader.py` and `ml/load_stim.py`: model setup and image loading used by extraction.
- `ml/classification_scripts/`: familiar and novel classification scripts and their class CSVs.
- `ml/classification_scripts/fam_glint_model_classification_notebook.ipynb`: optional familiar-classification walkthrough.
- `ml/extracted_features/`: bundled ConvNeXt and ViT activations used by the classifiers.
- `stimuli/`: familiar and novel stimulus folders used for extraction.

## Requirements

- Conda or Miniforge with access to the conda-forge channel.
- Python 3.12, PyTorch, torchvision, and timm for feature extraction.
- NumPy, Pillow, natsort, pandas, scikit-learn, and SciPy.
- A CUDA-capable NVIDIA GPU for feature extraction as currently implemented. Classification from the bundled activations does not require a GPU.

Create and activate the Conda environment with:

```bash
conda env create -f environment.yml
conda activate glint-modeling
```

The environment uses the conda-forge GPU build of PyTorch. A compatible NVIDIA driver is still required. Confirm GPU access before extraction:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Optional legacy architectures in `model_loader.py` may require additional packages and checkpoints; the configured ConvNeXt and ViT models do not require CLIP or VOneNet. Pretrained model weights may be downloaded the first time extraction runs.

## Paths

By default, paths are resolved relative to this repository, not the terminal's current directory:

- Extraction reads `stimuli/<experiment>_glint_modeling_imgs/` and writes to `ml/extracted_features/acts_<experiment>/<architecture>/`.
- Classification reads the corresponding `ml/extracted_features/acts_familiar/` or `ml/extracted_features/acts_novel/` folder, reads its class CSV from `ml/classification_scripts/`, and writes results under `results_familiar/` or `results_novel/`.
- Optional path arguments can override the default stimuli, activation, result, and class-file locations. Relative paths supplied as arguments are relative to the current working directory.
- For custom checkpoints, pass `--weights-dir` to extraction or set the `GLINT_WEIGHTS_DIR` environment variable. The default is the repository's `weights/` folder.

The extractor's default output directory contains the bundled activation files; rerunning extraction will overwrite matching files. Choose a different `--output-dir` to preserve them.

## Run

Commands below assume the terminal is at the repository root.

Extract the default novel experiment using both models:

```bash
python ml/glint_extract_acts_v3.py
```

Extract familiar and novel stimuli, with custom paths if needed:

```bash
python ml/glint_extract_acts_v3.py \
  --experiments familiar novel \
  --architectures convnext vit \
  --stimuli-dir /path/to/stimuli \
  --output-dir /path/to/activations
```

Run familiar or novel classification on the bundled activations:

```bash
python ml/classification_scripts/glint_classification_familiar_adults_v3.py
python ml/classification_scripts/glint_classification_novel_adult_v2.py
```

Override classification inputs or output locations as needed:

```bash
python ml/classification_scripts/glint_classification_familiar_adults_v3.py \
  --features-dir /path/to/acts_familiar \
  --results-dir /path/to/familiar_results \
  --classes-file /path/to/glint_classes_familiar.csv
```
