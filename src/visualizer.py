
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Q10: Fertilizer vs Yield Regression
def plot_fertilizer_yield(df):

    data = df.copy()

    data["Fertilizer_Intensity"] = (
        data["Fertilizer"] / data["Area"].replace(0, np.nan)
    )

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(
        subset=["Fertilizer_Intensity", "Yield"]
    )

    data = data[
        (data["Fertilizer_Intensity"] > 0) &
        (data["Yield"] > 0)
    ]

    if len(data) < 2:
        raise ValueError("Not enough valid data for Q10")

    x = data["Fertilizer_Intensity"].to_numpy()
    y = data["Yield"].to_numpy()

    # OLS log-linear regression
    X = np.column_stack([
        np.ones(len(x)),
        np.log(x)
    ])

    beta = np.linalg.lstsq(
        X, np.log(y), rcond=None
    )[0]

    x_line = np.linspace(x.min(), x.max(), 200)
    y_line = np.exp(
        beta[0] + beta[1] * np.log(x_line)
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        x, y,
        alpha=0.5,
        label="Actual crop yield"
    )

    ax.plot(
        x_line, y_line,
        color="red",
        linewidth=2,
        label="OLS regression curve"
    )

    ax.set_title("Fertilizer Intensity vs Crop Yield")
    ax.set_xlabel("Fertilizer Intensity (kg/ha)")
    ax.set_ylabel("Crop Yield (tonnes/ha)")
    ax.legend()

    plt.tight_layout()
    plt.savefig("reports/figures/primary_envelope.png")
    plt.close()

    print("Q10 visualization completed!")
    print("Fertilizer coefficient:", beta[1])


# Q11: Year-by-State Median Yield Heatmap
def plot_state_heatmap(df):

    heatmap_data = df.pivot_table(
        index="State",
        columns="Crop_Year",
        values="Yield",
        aggfunc="median"
    )

    plt.figure(figsize=(16, 10))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu"
    )

    plt.title("Year-by-State Median Crop Yield")
    plt.xlabel("Year")
    plt.ylabel("State")

    plt.tight_layout()
    plt.savefig("reports/figures/state_yield_heatmap.png")
    plt.close()

    print("Q11 heatmap completed!")


# Q11: Fertilizer Efficiency Boxplot
def plot_fertilizer_efficiency(df):

    data = df.copy()

    data["Fertilizer_Intensity"] = (
        data["Fertilizer"] / data["Area"].replace(0, np.nan)
    )

    data["Fertilizer_Efficiency"] = (
        data["Yield"] / data["Fertilizer_Intensity"]
    )

    south_states = [
        "Kerala",
        "Tamil Nadu",
        "Karnataka",
        "Andhra Pradesh",
        "Telangana"
    ]

    data = data[
        data["State"].isin(south_states)
    ].replace([np.inf, -np.inf], np.nan)

    data = data.dropna(
        subset=["Fertilizer_Efficiency"]
    )

    data = data[
        data["Fertilizer_Efficiency"] > 0
    ]

    present_states = [
        state for state in south_states
        if state in data["State"].unique()
    ]

    if data.empty:
        raise ValueError("No valid South Indian state records for Q11")

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=data,
        x="State",
        y="Fertilizer_Efficiency",
        order=present_states
    )

    plt.title("Fertilizer Efficiency Across South Indian States")
    plt.xlabel("State")
    plt.ylabel("Yield per Fertilizer Intensity")

    sns.despine()
    plt.tight_layout()

    plt.savefig(
        "reports/figures/fertilizer_efficiency_boxplot.png"
    )
    plt.close()

    print("Q11 boxplot completed!")


# Main Visualization
def visualize_data(df):

    os.makedirs("reports/figures", exist_ok=True)

    required = [
        "Crop", "Crop_Year", "State", "Production",
        "Annual_Rainfall", "Fertilizer", "Pesticide",
        "Yield", "Area"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    sns.set_theme(style="whitegrid")

    # 1. Top 10 crops by production
    crop = (
        df.groupby("Crop")["Production"]
        .sum().nlargest(10)
    )

    plt.figure(figsize=(10, 5))
    crop.sort_values().plot(kind="barh")
    plt.title("Top 10 Crops by Production")
    plt.xlabel("Production")
    plt.tight_layout()
    plt.savefig("reports/figures/crop_production.png")
    plt.close()

    # 2. Yearly yield trend
    yearly = df.groupby("Crop_Year")["Yield"].mean()

    plt.figure(figsize=(10, 5))
    yearly.plot(marker="o")
    plt.title("Average Crop Yield by Year")
    plt.xlabel("Year")
    plt.ylabel("Average Yield")
    plt.tight_layout()
    plt.savefig("reports/figures/yearly_yield.png")
    plt.close()

    # 3. State-wise production
    state = (
        df.groupby("State")["Production"]
        .sum().nlargest(10)
    )

    plt.figure(figsize=(10, 5))
    state.sort_values().plot(kind="barh")
    plt.title("Top 10 States by Production")
    plt.xlabel("Production")
    plt.tight_layout()
    plt.savefig("reports/figures/state_production.png")
    plt.close()

    # 4. Rainfall vs yield
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="Annual_Rainfall",
        y="Yield",
        alpha=0.5
    )
    plt.title("Rainfall vs Yield")
    plt.tight_layout()
    plt.savefig("reports/figures/rainfall_yield.png")
    plt.close()

    # 5. Fertilizer and pesticide vs yield
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.scatterplot(
        data=df, x="Fertilizer",
        y="Yield", ax=axes[0]
    )
    axes[0].set_title("Fertilizer vs Yield")

    sns.scatterplot(
        data=df, x="Pesticide",
        y="Yield", ax=axes[1]
    )
    axes[1].set_title("Pesticide vs Yield")

    plt.tight_layout()
    plt.savefig("reports/figures/input_yield.png")
    plt.close()

    # 6. Correlation heatmap
    numeric = df.select_dtypes(include="number")

    plt.figure(figsize=(10, 7))
    sns.heatmap(
        numeric.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )
    plt.title("Crop Dataset Correlation")
    plt.tight_layout()
    plt.savefig("reports/figures/correlation_heatmap.png")
    plt.close()

    # 7. Q10 Matplotlib
    plot_fertilizer_yield(df)

    # 8. Q11 Seaborn heatmap
    plot_state_heatmap(df)

    # 9. Q11 Seaborn boxplot
    plot_fertilizer_efficiency(df)

    print("Visualization completed!")
    print("Graphs saved in reports/figures/")


if __name__ == "__main__":

    data = pd.read_csv(
        "data/processed/clean_crop_yield_states.csv"
    )

    visualize_data(data)
