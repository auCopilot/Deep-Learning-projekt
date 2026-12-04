# Deep-Learning-projekt

A structured repository for the Deep Learning final project.

## Repository layout

- `Model/` — EUMETSAT CNN/CNN-LSTM, fusion, and fully connected modules
- `DataPipeline/` — DMI and EUMETSAT extraction scripts
- `DMI_LSTM.py` — DMI weather branch model
- `Data/DMI/weather_raw_YEAR.csv` — raw DMI observations
- `Data/DMI/weather_hourly_YEAR.csv` — hourly DMI observations used by the dataloader
- `Data/EUMETSAT/satellite_images.csv` and `Data/EUMETSAT/images/` — satellite index and images
- `train.py` — training entry point
- `test.py` — evaluation entry point
- `Report/figures/` — report figures
- `Report/main.tex` — LaTeX report

Run the extraction scripts from the repository root as modules, for example
`python -m DataPipeline.dmi_data` and
`python -m DataPipeline.extract_satellite_dataset`.