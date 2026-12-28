# DVA263 Project – Which type of defect is it?

Group 04: Amanda Regefelt Kardell, Kristina Johansson

We study how many labeled images per defect type are needed before supervised classification outperforms
unsupervised clustering, and how this differs between texture and object categories in the MVTec AD dataset.

## Setup
1. **Environment.** We use Python 3.13 and the kernel "Python (dva263)". In PowerShell, from the repository root
   (skip the first line if the environment already exists):
   ```powershell
   py -3.13 -m venv "$env:USERPROFILE\venvs\dva263"
   & "$env:USERPROFILE\venvs\dva263\Scripts\python.exe" -m pip install -r requirements.txt
   & "$env:USERPROFILE\venvs\dva263\Scripts\python.exe" -m ipykernel install --user --name dva263 --display-name "Python (dva263)"
   ```
   Then choose the kernel "Python (dva263)" in the notebooks.
2. **Data.** Download the MVTec AD dataset and place it in `MVTecAD/`, so that for example
   `MVTecAD/carpet/train/good/` exists. The dataset is not included in this repository.

## Run order

| Notebook | What it does | Needs |
|---|---|---|
| `01_data_features.ipynb` | Data exploration, creates `features.csv` | the images |
| `02_clustering.ipynb` | Clustering and random baseline | `features.csv` |
| `03_supervised.ipynb` | SVM and Random Forest with k labeled images per defect type | `features.csv` |
| `04_comparison.ipynb` | Answers the research questions | the results from 01, 02 and 03 |

02 and 03 can be run in any order. `features.csv` is included, so 01 only needs to be rerun if the features change.
The results are saved in `results/`.

## Shared code
- `src/data.py`: loads the images
- `src/features.py`: computes the 45 features and loads `features.csv`
- `src/splits.py`: the dev/eval splits, scaling and PCA

## Tests
Quick checks that the shared code still works and does not leak data (about 10 seconds). Run from the repository
root:
```powershell
python -m pytest
```
They do not replace running the notebooks. One test needs `MVTecAD/` and one needs the results from 03; they are
skipped if those are missing.

`new.ipynb` is the first draft. It is kept as a reference and does not run.
