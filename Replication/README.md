# Systems Replication Code

## Requirements

Python 3.11.9. Required packages are listed in `requirements.txt`.

## Data

The sample covers 24 Chinese A-share industries from 2013-01-04 to 2025-12-31.

Place the 30 CSMAR Excel files listed in `config/inputs.json` in the `INPUTS` directory, retaining their original headers and metadata rows.

The market benchmarks are CSI All Share (000985) and CSI 300 (000300).

Data sources, sample construction and variable transformations are described in Section 3.1 and Appendix A of the paper.

## Run

Original analyses:

```sh
python run.py --csmar-dir INPUTS --output RESULTS
```

Additional robustness analyses:

```sh
python robustness.py --csmar-dir INPUTS --output RESULTS_ROBUSTNESS
```

## Results

The original analyses produce numerical tables, figures, simulation results and bootstrap results in `RESULTS`.

The additional analyses produce the following files in `RESULTS_ROBUSTNESS`:

| File | Analysis | Paper tables |
|---|---|---|
| historical_mean.csv | Historical mean forecast comparison | G3 |
| ridge_sensitivity.csv | Ridge penalty sensitivity | G4–G6 |
| regularized_var.csv | Elastic Net VAR | F5 |
| extended_robustness.csv | Extended bootstrap and VAR(2) | 6, F2–F4 |

## Methodology

Model specifications are described in Section 3 of the paper. Detailed parameter settings, random seeds and computational procedures are documented in Appendices E–H and the corresponding Python scripts.