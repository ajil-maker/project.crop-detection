Indian Crop Yield Analysis & Efficiency Auditor
An end-to-end Python project for exploring Indian crop production, yield, rainfall, fertilizer use, and pesticide use across states and years. The project combines data validation, feature engineering, numerical analysis, statistical modelling, static visualizations, and an interactive Plotly dashboard.

Repository: ajil-maker/project.crop-detection
Analysis period: 1997–2020
Dataset shape reported in the project: 19,689 records × 10 columns
The pipeline expects the raw CSV at data/raw/crop_yield_indian_states_raw.csv. Confirm that this file is present before running the pipeline. The source dataset is not included in this README bundle.

Dashboard preview
The generated dashboard includes crop and state selectors, fertilizer- and pesticide-intensity sliders, and interactive charts for yield trends and input-versus-yield relationships.

To use the dashboard, open [interactive_dashboard.html](reports/interactive_dashboard.html) in a modern browser. The dashboard loads Plotly.js from a CDN, so an internet connection is required for the interactive charts to render.
Project objectives
- Validate raw agricultural records and reject invalid rows safely.
- Prevent division-by-zero errors and validate crop-year values in the 1997–2020 range.
- Export a cleaned dataset and an audit log.
- Derive fertilizer, pesticide, and production intensity features.
- Examine outliers and agricultural input efficiency.
- Fit a log-linear Cobb–Douglas-style OLS model using NumPy least squares.
- Compare crop and state patterns using Pandas grouping, pivoting, and reshaping.
- Generate static figures and a filterable interactive dashboard.
Technology stack
- Python 3
- Pandas — data loading, cleaning, grouping, pivot tables, and reshaping
- NumPy — vectorized calculations, masks, logarithms, and least-squares regression
- Matplotlib and Seaborn — static plots and heatmaps
- Plotly — interactive dashboard charts
Repository structure
project.crop-detection/
├── data/
│   ├── raw/                       # Place the source CSV here
│   └── processed/                 # Generated cleaned CSV
├── src/
│   ├── __init__.py
│   ├── ingestion.py               # Validation, cleaning, and audit logging
│   ├── analyzer.py                # Feature engineering and analysis
│   ├── visualizer.py              # Static chart generation
│   └── dashboard.py               # Interactive dashboard generation
├── reports/
│   ├── figures/                   # Generated PNG visualizations
│   └── interactive_dashboard.html
├── run_pipeline.py                # End-to-end entry point
├── requirements.txt
├── crop_yield_audit.log            # Generated audit log
└── README.md
Dataset
The project specification identifies the public Agricultural Crop Yield in Indian States (1997–2020) dataset on Kaggle:

Dataset page — Kaggle

The pipeline expects this local filename:
data/raw/crop_yield_indian_states_raw.csv
The CSV is expected to contain these 10 columns:
Column	Description
Crop	Crop name
Crop_Year	Crop year (1997–2020)
Season	Cropping season
State	Indian state or territory
Area	Cultivated area (hectares)
Production	Crop production (tonnes)
Annual_Rainfall	Annual rainfall (mm)
Fertilizer	Fertilizer quantity (kg)
Pesticide	Pesticide quantity (kg)
Yield	Reported crop yield


Download the dataset from the source above, then place/rename the CSV at the expected path. Do not commit a dataset unless its licence and redistribution terms permit it.
Installation
1. Clone the repository and enter the project directory:
   git clone https://github.com/ajil-maker/project.crop-detection.git
   cd project.crop-detection
2. (Recommended) Create and activate a virtual environment:
   macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   Windows PowerShell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
3. Install the project dependencies:
   python -m pip install --upgrade pip
   pip install -r requirements.txt
4. Put the source CSV at data/raw/crop_yield_indian_states_raw.csv.
Run the pipeline
Run this command from the repository root:
python run_pipeline.py
The pipeline runs ingestion and cleaning, analytical steps, static visualizations, and dashboard generation in sequence. It prints progress to the terminal.
Generated outputs
Output	Location
Cleaned dataset	data/processed/clean_crop_yield_states.csv
Audit log	crop_yield_audit.log
Static figures	reports/figures/
Interactive dashboard	reports/interactive_dashboard.html


Visualizations
Correlation heatmap

Crop production and state production

Yield patterns over time and across states

Agricultural inputs, rainfall, and yield

Notes on interpretation
These figures are exploratory summaries of the dataset. Correlation and regression patterns do not, by themselves, establish that fertilizer, pesticide, or rainfall caused a change in yield. Large differences in crop scale and extreme values can affect combined plots; interpret crop-level and state-level comparisons in context. Check unusual year-to-year changes against record counts and source data quality before drawing conclusions.
Reproducibility
- Run the pipeline from the repository root so its relative input and output paths resolve correctly.
- Keep the raw input filename and required column names consistent with the schema above.
- The dashboard HTML references Plotly.js through a CDN; open it with an internet connection.
Acknowledgements
Dataset: Agricultural Crop Yield in Indian States (1997–2020), Kaggle. Please retain the dataset provider's attribution and comply with its licence/terms.