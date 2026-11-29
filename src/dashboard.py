
import os
import json
import pandas as pd
import numpy as np
import plotly.express as px


# Q12: Interactive Plotly Dashboard
def create_dashboard(df):

    os.makedirs("reports", exist_ok=True)

    data = df.copy()

    # Calculate fertilizer and pesticide intensity
    data["Fertilizer_Intensity"] = (
        data["Fertilizer"] / data["Area"].replace(0, np.nan)
    )

    data["Pesticide_Intensity"] = (
        data["Pesticide"] / data["Area"].replace(0, np.nan)
    )

    data = data.replace([np.inf, -np.inf], np.nan)

    data = data.dropna(
        subset=[
            "Crop", "State", "Crop_Year", "Yield",
            "Fertilizer_Intensity", "Pesticide_Intensity"
        ]
    )

    if data.empty:
        raise ValueError("No valid data available for dashboard")

    # Prepare dashboard data
    columns = [
        "Crop", "State", "Crop_Year", "Yield",
        "Fertilizer_Intensity", "Pesticide_Intensity"
    ]

    records = json.loads(
        data[columns].to_json(orient="records")
    )

    # Initial charts using Plotly Express
    trend = (
        data.groupby("Crop_Year", as_index=False)["Yield"]
        .mean()
    )

    fig1 = px.line(
        trend,
        x="Crop_Year",
        y="Yield",
        markers=True,
        title="Average Crop Yield Trend"
    )

    fig2 = px.scatter(
        data,
        x="Fertilizer_Intensity",
        y="Yield",
        title="Fertilizer Intensity vs Yield",
        hover_data=["Crop", "State"]
    )

    fig3 = px.scatter(
        data,
        x="Pesticide_Intensity",
        y="Yield",
        title="Pesticide Intensity vs Yield",
        hover_data=["Crop", "State"]
    )

    chart1 = fig1.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id="trendChart"
    )

    chart2 = fig2.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id="fertilizerChart"
    )

    chart3 = fig3.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id="pesticideChart"
    )

    max_fertilizer = float(
        data["Fertilizer_Intensity"].max()
    )

    max_pesticide = float(
        data["Pesticide_Intensity"].max()
    )

    # Dashboard HTML
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Indian Crop Yield Dashboard</title>

        <script src="https://cdn.plot.ly/plotly-3.0.1.min.js"></script>

        <style>
            body {
                font-family: Arial;
                margin: 25px;
                background: #f4f6f8;
            }

            h1 {
                text-align: center;
                color: #245b38;
            }

            .controls, .chart {
                background: white;
                padding: 20px;
                margin: 15px 0;
                border-radius: 10px;
            }

            select, input {
                margin: 10px;
            }

            .chart {
                width: 100%;
            }
        </style>
    </head>

    <body>

        <h1>Indian Crop Yield Interactive Dashboard</h1>

        <div class="controls">

            <label>Select Crop:</label>
            <select id="cropSelect"></select>

            <label>Select State:</label>
            <select id="stateSelect"></select>

            <br>

            <label>Fertilizer Intensity:</label>
            <input type="range" id="fertilizerSlider"
                   min="0" max="__MAX_FERTILIZER__"
                   value="__MAX_FERTILIZER__" step="any">

            <span id="fertilizerValue"></span>

            <br>

            <label>Pesticide Intensity:</label>
            <input type="range" id="pesticideSlider"
                   min="0" max="__MAX_PESTICIDE__"
                   value="__MAX_PESTICIDE__" step="any">

            <span id="pesticideValue"></span>

        </div>

        <div class="chart">__CHART1__</div>
        <div class="chart">__CHART2__</div>
        <div class="chart">__CHART3__</div>

        <script>
            const records = __DATA__;

            const cropSelect =
                document.getElementById("cropSelect");

            const stateSelect =
                document.getElementById("stateSelect");

            const fertilizerSlider =
                document.getElementById("fertilizerSlider");

            const pesticideSlider =
                document.getElementById("pesticideSlider");

            // Fill dropdowns
            function addOptions(element, values) {

                element.innerHTML = "";

                const allOption =
                    document.createElement("option");

                allOption.value = "All";
                allOption.textContent = "All";

                element.appendChild(allOption);

                values.forEach(value => {

                    const option =
                        document.createElement("option");

                    option.value = value;
                    option.textContent = value;

                    element.appendChild(option);
                });
            }

            const crops = [
                ...new Set(records.map(r => r.Crop))
            ].sort();

            const states = [
                ...new Set(records.map(r => r.State))
            ].sort();

            addOptions(cropSelect, crops);
            addOptions(stateSelect, states);

            // Update dashboard
            function updateDashboard() {

                const crop = cropSelect.value;
                const state = stateSelect.value;

                const fertilizerMax =
                    Number(fertilizerSlider.value);

                const pesticideMax =
                    Number(pesticideSlider.value);

                document.getElementById(
                    "fertilizerValue"
                ).textContent = fertilizerMax.toFixed(2);

                document.getElementById(
                    "pesticideValue"
                ).textContent = pesticideMax.toFixed(2);

                const filtered = records.filter(r => {

                    return (
                        (crop === "All" || r.Crop === crop) &&
                        (state === "All" || r.State === state) &&
                        r.Fertilizer_Intensity <= fertilizerMax &&
                        r.Pesticide_Intensity <= pesticideMax
                    );
                });

                // Yearly yield trend
                const yearly = {};

                filtered.forEach(r => {

                    const year = r.Crop_Year;

                    if (!yearly[year]) {
                        yearly[year] = [];
                    }

                    yearly[year].push(r.Yield);
                });

                const years = Object.keys(yearly).sort(
                    (a, b) => Number(a) - Number(b)
                );

                const averages = years.map(year => {

                    const values = yearly[year];

                    return values.reduce((a, b) => a + b, 0)
                        / values.length;
                });

                Plotly.react("trendChart", [{
                    x: years,
                    y: averages,
                    type: "scatter",
                    mode: "lines+markers",
                    name: "Average Yield"
                }], {
                    title: "Crop Yield Trend",
                    xaxis: {title: "Year"},
                    yaxis: {title: "Yield"}
                });

                // Fertilizer chart
                Plotly.react("fertilizerChart", [{
                    x: filtered.map(
                        r => r.Fertilizer_Intensity
                    ),
                    y: filtered.map(r => r.Yield),
                    text: filtered.map(
                        r => r.Crop + " - " + r.State
                    ),
                    type: "scatter",
                    mode: "markers",
                    name: "Fertilizer"
                }], {
                    title: "Fertilizer Intensity vs Yield",
                    xaxis: {title: "Fertilizer Intensity"},
                    yaxis: {title: "Yield"}
                });

                // Pesticide chart
                Plotly.react("pesticideChart", [{
                    x: filtered.map(
                        r => r.Pesticide_Intensity
                    ),
                    y: filtered.map(r => r.Yield),
                    text: filtered.map(
                        r => r.Crop + " - " + r.State
                    ),
                    type: "scatter",
                    mode: "markers",
                    name: "Pesticide"
                }], {
                    title: "Pesticide Intensity vs Yield",
                    xaxis: {title: "Pesticide Intensity"},
                    yaxis: {title: "Yield"}
                });
            }

            cropSelect.addEventListener(
                "change", updateDashboard
            );

            stateSelect.addEventListener(
                "change", updateDashboard
            );

            fertilizerSlider.addEventListener(
                "input", updateDashboard
            );

            pesticideSlider.addEventListener(
                "input", updateDashboard
            );

            updateDashboard();

        </script>

    </body>
    </html>
    """

    # Insert data and charts into HTML
    html = html.replace(
        "__DATA__", json.dumps(records)
    )

    html = html.replace("__CHART1__", chart1)
    html = html.replace("__CHART2__", chart2)
    html = html.replace("__CHART3__", chart3)

    html = html.replace(
        "__MAX_FERTILIZER__", str(max_fertilizer)
    )

    html = html.replace(
        "__MAX_PESTICIDE__", str(max_pesticide)
    )

    # Save dashboard
    output_file = "reports/interactive_dashboard.html"

    with open(output_file, "w", encoding="utf-8") as file:
        file.write(html)

    print("Q12 dashboard created successfully!")
    print("Dashboard saved at:", output_file)


if __name__ == "__main__":

    df = pd.read_csv(
        "data/processed/clean_crop_yield_states.csv"
    )

    create_dashboard(df)
