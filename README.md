# Indian Crop Yield Analysis and Efficiency Auditor

## Project Overview
This project analyzes Indian agricultural crop-yield data using Python. It examines crop production, rainfall, fertilizer usage, pesticide usage, state-wise performance, and agricultural input efficiency.

The project includes data ingestion, cleaning, feature engineering, statistical analysis, data visualization, and an interactive dashboard.

## Dataset
- Dataset: Indian crop-yield dataset
- Raw dataset: `data/raw/crop_yield_indian_states_raw.csv`
- Cleaned dataset: `data/processed/clean_crop_yield_states.csv`
- Records: 19,689
- Features: 10

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn / statistical analysis tools
- Plotly

## Project Structure

```text
project.crop-detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── ingestion.py
│   ├── analyzer.py
│   ├── visualizer.py
│   └── dashboard.py
│
├── reports/
│   ├── figures/
│   └── interactive_dashboard.html
│
├── run_pipeline.py
├── requirements.txt
├── README.md
└── crop_yield_audit.log
```

## Main Features

1. Data ingestion and cleaning
2. Feature engineering
3. Outlier detection
4. Cobb-Douglas regression analysis
5. South Indian crop analysis
6. Discretization and pivot analysis
7. Agricultural input ranking
8. Static data visualizations
9. Interactive dashboard

## Installation

Clone the repository:

```bash
git clone https://github.com/ajil-maker/project.crop-detection.git
cd project.crop-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Run the complete pipeline:

```bash
python run_pipeline.py
```

## Visualizations

The project generates charts in `reports/figures/`, including:

- Crop production
- Yearly yield
- State-wise production
- Rainfall versus yield
- Agricultural input versus yield
- Correlation heatmap
- State-wise yield heatmap
- Fertilizer efficiency boxplot
- Fertilizer-yield analysis

## Interactive Dashboard

The interactive dashboard is generated at:

`reports/interactive_dashboard.html`

Open it in a web browser to explore the charts and filters.

## Project Outcome

The project provides an analytical view of Indian crop production and agricultural input usage. It helps explore patterns in crop yield, rainfall, fertilizer, pesticide usage, and state-wise agricultural performance.
