# Predicting Poor Households in Indonesia with Machine Learning

**Collaborators:** Alexa Cerda Roch, Yael Erdin, Anna Frei, Stella Inès Gindre (Group 0)

**Goal:** Using the same information as Indonesia's government formula (proxy-means test), we test whether machine learning can select more poor households for cash transfers under each village's fixed quota.

## Run

Goal: reproduce all outputs (figures and tables) from the raw data.

- Verified in a clean **Python 3.15.2** environment using `requirements.txt`.
- Open `notebooks/main_notebooks.ipynb`, restart the kernel and run all cells. It calls the notebooks below in order with `%run`.
- Use `notebooks/` as the working directory. If you start at the project root, run `%cd notebooks` in a notebook cell first.
- The 04 notebooks are the slow steps (a few minutes each, because of the tree-boosting searches in 04a and 04b and the neural-network search in 04b). `05_evaluation` uses the settings chosen in 04, copied into the notebook, so it can be rerun alone. After changing code or inputs, rerun the affected stage and every stage after it.
- `SEED = 40` is set once in `src/utils.py` and used everywhere (test split, CV folds, random baseline, searches, models).

## Our workflow

1. `01_data_prep.ipynb`: merge the two raw files, clean them, remove the 640 subvillage heads, draw the 128 test villages and the 5 CV folds (by village). Saves `households_clean.pkl`, `test_villages.csv` and `cv_folds.csv` in `data/processed/`.
2. `02_eda.ipynb`: explore the training villages only. Saves `eda_consumption.png`.
3. `03_baselines.ipynb`: random selection, the government formula (`pcexppred`), perfect ranking and an OLS refit of the government formula (with and without districts).
4. `04a_regression_setA.ipynb` / `04a_regression_setB.ipynb`: regression race (predict log consumption, then rank). OLS, Ridge, Lasso, Elastic Net, tree boosting. Saves `04a_regression_setA_figure1.png` to `04a_regression_setA_figure5.png` and `04a_regression_setB_figure1.png` to `04a_regression_setB_figure4.png`.
5. `04b_classification_setA.ipynb` / `04b_classification_setB.ipynb`: classification race (predict the probability of being poor). Logit (no penalty, L2, L1), tree boosting, neural network. Saves `04b_setA_logloss_by_C.png`, `04b_setA_cv_recall.png`, `04b_setB_logloss_by_C.png` and `04b_setB_cv_recall.png`.
6. `05_evaluation.ipynb`: compare the two winners fold by fold, then use the test villages once. Saves `final_cv_recall.png` and `final_test_recall.png`.

All 16 figures are saved in `outputs/figures/` by the notebook named at the start of their file name (`eda_` = 02, `04a_` = 04a, `04b_` = 04b, `final_` = 05). Shared code is in `src/`: `utils.py` (seed, data loading, quota rule, recall at the quota, within-village AUC) and `features.py` (feature sets A and B, preprocessing pipeline).

Main result (recall at the quota = share of all poor households that get a transfer, feature set A):

| | Cross-validation (512 villages) | Test (128 villages, used once) |
|---|---|---|
| Random selection | 36.4% | 32.4% |
| Government formula | 54.0% | 49.1% |
| Government formula refitted (OLS, 66 columns, with districts) | 56.0% | 52.0% |
| Logit (classification winner) | 56.2% | 50.7% |
| **OLS (final model, 53 columns)** | **56.1%** | **51.5%** |
| Perfect ranking | 68.6% | 64.8% |

## Data

- Source: Alatas, Banerjee, Hanna, Olken & Tobias (2012), *Targeting the Poor: Evidence from a Field Experiment in Indonesia*, American Economic Review 102(4). Replication package: Harvard Dataverse, doi:10.7910/DVN/M7SKQZ.
- We use two files from the package, placed in `data/raw/`: `coding_suseti_pmt.dta` (household survey, formula variables and `pcexppred`) and `mistargeting_CORRECTED.dta` (poverty label and subvillage-head flag).
- Both raw files and the processed files are small and tracked in Git, so `01_data_prep` only needs to be rerun to recreate `data/processed/`.
- After cleaning: 5,113 households in 640 villages (12 districts), 36% poor.
- `pcexppred` is only used as the benchmark, never as a feature. Consumption is never an input.

## Git collaboration

- Stella created the repository on GitHub and invited the other members. Everyone cloned it (`git clone https://github.com/StellaI-G/Project_Group0`) and worked in their own copy.
- Each member worked mainly on their own notebooks. Shared choices (seed, folds, feature sets, quota rule) live in `src/` so every notebook uses the same ones.

## Python and package versions

- Python 3.15.2 is noted in a comment in `requirements.txt` and installed separately.
- To install the packages, run `python -m pip install -r requirements.txt` from the project root, using the same Python environment as the notebooks.
- pandas 3 or newer is needed, because `households_clean.pkl` was saved with pandas 3 and older versions cannot read it.
- Alternative with uv: `uv venv .venv --python 3.15.2`, then `uv pip install -r requirements.txt`.