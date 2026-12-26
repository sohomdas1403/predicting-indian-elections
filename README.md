# Predicting Indian Assembly Elections

This project predicts the winners of Indian state assembly (Vidhan Sabha) elections held under the
2008 constituency boundaries, using each seat's electoral history, candidate characteristics, and
constituency-level socioeconomic data. It compares a regularised logistic regression, a random forest
and a neural network against simple baselines, training on each state's earlier elections and testing
on its most recent one.

## Setup

```
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

**Everything at once** (from the repository root):

```
python run_all.py
```

**Stage-by-stage**, in this order:

```
python code/01_get_data.py        # downloads ~750 MB from Zenodo into data/raw/ and unzips it
jupyter lab                       # then run each notebook in code/ with Kernel → Restart & Run All
```

| Step | File | Produces |
|---|---|---|
| 1 | `code/01_get_data.py` | Raw data in `data/raw/` |
| 2 | `code/02_clean.ipynb` | Modelling dataset `data/clean/model_data.csv.gz` |
| 3 | `code/03_model.ipynb` | Predictions and score tables in `results/` |
| 4 | `code/04_figures.ipynb` | All figures and tables in the paper, in `figures/` |
| 5 | `code/05_simulation.ipynb` | Seat simulation: `results/simulation_seats.csv`, plus its figures and tables in `figures/` |

Each stage reads only what the previous stage saved. Shared functions are in `code/helpers.py`.

**Running time:** about 17 minutes in total on a laptop with 8 logical cores (Intel i7-1165G7) and 16 GB of memory:
download 8.5 min (depends on the connection), cleaning under 1 min, models 7 min, figures under 1 min, simulation 1 min.
The unzipped raw data takes about 3.3 GB of disk space.

## Data

The raw data is archived on Zenodo: [DOI: 10.5281/zenodo.25613376](https://doi.org/10.5281/zenodo.25613376).
`01_get_data.py` downloads it and checks each file against Zenodo's checksums.

| Source | Contents | Licence |
|---|---|---|
| [Lok Dhaba](https://lokdhaba.ashoka.edu.in/), Trivedi Centre for Political Data, Ashoka University | Candidate-level assembly election results and candidate characteristics | Free for non-commercial use with citation (Lok Dhaba Terms and Conditions) |
| [SHRUG](https://www.devdatalab.org/shrug), Development Data Lab | Constituency identifiers, 2011 Population Census, 2005 and 2013 Economic Census, VIIRS night lights | CC BY-NC-SA 4.0 |
| [geoBoundaries](https://www.geoboundaries.org/), from the [DataMeet India community](https://projects.datameet.org/maps/states/) | State boundaries for the map (`data/india_states.geojson`, the simplified IND ADM1 file, unmodified; included in this repository) | CC BY 2.5 IN |

Citations:
- Agarwal, A., N. Agrawal, S. Bhogale, S. Hangal, F. R. Jensenius, M. Kumar, C. Narayan, B. U. Nissa,
  P. Trivedi, and G. Verniers. 2021. "TCPD Indian Elections Data v2.0", Trivedi Centre for Political
  Data, Ashoka University.
- Asher, S., T. Lunt, R. Matsuura, and P. Novosad. 2021. "Development Research at High Geographic
  Resolution: An Analysis of Night-Lights, Firms, and Poverty in India Using the SHRUG Open Data
  Platform." *The World Bank Economic Review* 35 (4): 845–871.

## Repository structure

```
code/          pipeline stages (01–05) and helpers.py
data/india_states.geojson   state boundaries for the map (committed)
data/raw/      downloaded data (not committed)
data/clean/    modelling dataset (not committed; produced by 02_clean)
results/       predictions and score tables (not committed; produced by 03_model)
figures/       figures and tables used in the paper (not committed)
run_all.py     runs the whole pipeline
paper.pdf      the research paper
```

## Requirements

- Python 3.13
- venv
- pandas, numpy, requests, scikit-learn, matplotlib, ipykernel, jupyterlab
