# Deep-Learning-projekt

A structured repository for the Deep Learning final project.

## Repository layout

- `Model/` — EUMETSAT CNN/CNN-LSTM, DMI LSTM, fusion, and fully connected modules; one `RunN/` folder per training run
- `DataPipeline/` — DMI and EUMETSAT extraction scripts
- `Data/DMI/weather_raw_YEAR.csv` — raw DMI observations
- `Data/DMI/weather_hourly_YEAR.csv` — hourly DMI observations used by the dataloader
- `Data/EUMETSAT/satellite_images.csv` and `Data/EUMETSAT/images/` — satellite index and images
- `preprocess.py` — builds the tensors in `Data/processed/` (run first)
- `train_and_validate_model.py` — training entry point (settings in `PARAMETERS.py`)
- `baselines.py` — persistence, climatology and ridge baselines on the same split, saved to `Report/baselines.csv`
- `test.py` — evaluation entry point
- `Report/figures/` — report figures
- `Report/main.tex` — LaTeX report

Run the extraction scripts from the repository root as modules, for example
`python -m DataPipeline.dmi_data` and
`python -m DataPipeline.extract_satellite_dataset`.