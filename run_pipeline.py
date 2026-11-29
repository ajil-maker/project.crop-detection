
import os
import pandas as pd

from src.ingestion import run_ingestion

from src.analyzer import (
    derive_features,
    analyze_outliers,
    fit_cobb_douglas_ols,
    audit_south_indian_crops,
    analyze_discretization_and_pivots,
    rank_agricultural_inputs_via_melt
)

from src.visualizer import visualize_data
from src.dashboard import create_dashboard


def main():

    print("\n================================")
    print(" INDIAN CROP YIELD PIPELINE")
    print("================================")

    # Q1 and Q2: Data ingestion and cleaning
    print("\nSTEP 1: Data Ingestion")

    clean_path = run_ingestion(
        raw_path="data/raw/crop_yield_indian_states_raw.csv",
        clean_path="data/processed/clean_crop_yield_states.csv",
        log_path="crop_yield_audit.log"
    )

    df = pd.read_csv(clean_path)

    print("Dataset loaded successfully!")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    # Q3-Q5: Feature engineering and outlier analysis
    print("\nSTEP 2: Feature Engineering")

    features = derive_features(
        df["Area"],
        df["Fertilizer"],
        df["Pesticide"],
        df["Production"]
    )

    print("Features derived successfully!")

    print("\nSTEP 3: Outlier Analysis")

    analyze_outliers(
        features,
        df["Crop"],
        df["Annual_Rainfall"]
    )

    # Q6: Cobb-Douglas analysis
    print("\nSTEP 4: Cobb-Douglas Analysis")

    fit_cobb_douglas_ols(
        df["Yield"],
        features["fertilizer_per_area"],
        df["Annual_Rainfall"]
    )

    # Q7: South Indian crop audit
    print("\nSTEP 5: South Indian Crop Audit")

    audit_south_indian_crops(df)

    # Q8: Discretization and pivot analysis
    print("\nSTEP 6: Discretization and Pivot Analysis")

    analyze_discretization_and_pivots(df)

    # Q9: Agricultural input ranking
    print("\nSTEP 7: Agricultural Input Ranking")

    rank_df = df.copy()

    rank_df["Fertilizer_kg"] = rank_df["Fertilizer"]
    rank_df["Pesticide_kg"] = rank_df["Pesticide"]
    rank_df["Area_ha"] = rank_df["Area"]

    rank_agricultural_inputs_via_melt(rank_df)

    # Q10 and Q11: Static visualizations
    print("\nSTEP 8: Static Visualizations")

    visualize_data(df)

    # Q12: Interactive dashboard
    print("\nSTEP 9: Interactive Dashboard")

    create_dashboard(df)

    print("\n================================")
    print(" PIPELINE COMPLETED SUCCESSFULLY")
    print("================================")

    print("\nGenerated files:")
    print("- Clean dataset: data/processed/")
    print("- Audit log: crop_yield_audit.log")
    print("- Static charts: reports/figures/")
    print("- Interactive dashboard: reports/interactive_dashboard.html")


if __name__ == "__main__":
    main()
