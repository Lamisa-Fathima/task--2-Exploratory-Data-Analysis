# Exploratory Data Analysis (EDA) – Titanic Dataset

## Project Overview
This project focuses on Exploratory Data Analysis (EDA) using the Titanic passenger dataset. The main objective is to understand the dataset, identify patterns, analyse relationships between variables, and discover useful insights through statistical analysis and data visualisation.

## Objectives
- Understand the structure and characteristics of the dataset.
- Identify and handle missing values.
- Calculate descriptive statistics.
- Visualise numerical and categorical features.
- Analyse relationships between different variables.
- Identify patterns, trends, and possible anomalies.

## Tools and Technologies
- Python
- Pandas – Data manipulation and analysis
- Matplotlib – Data visualisation
- Seaborn – Statistical visualisation
- Plotly – Interactive visualisation
- VS Code – Development environment

## Dataset
The project uses the Titanic passenger dataset, which contains information about passengers, including age, gender, passenger class, ticket fare, and survival status.

Dataset source: https://github.com/datasciencedojo/datasets/blob/master/titanic.csv

## Project Workflow

### 1. Data Loading and Inspection
- Loaded the dataset using Pandas.
- Examined the first and last rows.
- Checked the dataset shape, column names, and data types.
- Identified missing and duplicate values.

### 2. Data Cleaning
- Filled missing Age values using the median.
- Filled missing Embarked values using the mode.
- Removed the Cabin column because it contained a large number of missing values.
- Saved the cleaned dataset separately.

### 3. Statistical Analysis
Calculated:
- Mean
- Median
- Mode
- Standard deviation
- Variance
- Minimum and maximum
- Quartiles

### 4. Data Visualisation
Created the following visualisations:
- Age distribution histogram
- Fare distribution boxplot
- Survival count plot
- Age versus fare scatter plot
- Correlation heatmap
- Pairplot

### 5. Pattern Recognition
Analysed survival rates based on:
- Gender
- Passenger class
- Age group
- Ticket fare

### 6. Interactive Visualisation
Used Plotly to create interactive histograms, bar charts, and scatter plots.

## Key Findings
The analysis explores how passenger characteristics such as gender, age, passenger class, and ticket fare are associated with survival.

The exact numerical findings are available in the generated analysis output and visualisations.

## Project Structure
```text
Task-2-Exploratory-Data-Analysis/
│
├── dataset/
│   ├── Titanic-Dataset.csv
│   └── Titanic-Cleaned.csv
│
├── screenshots/
│   ├── age_histogram.png
│   ├── fare_boxplot.png
│   ├── survival_countplot.png
│   ├── age_fare_scatterplot.png
│   ├── correlation_heatmap.png
│   ├── titanic_pairplot.png
│   ├── data_insights.txt
│   └── Interactive HTML charts
│
├── eda_analysis.py
├── requirements.txt
└── README.md
```

## How to Run the Project

1. Clone or download this repository.
2. Install Python.
3. Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

4. Run the Python file:

```bash
python eda_analysis.py
```

## Learning Outcomes
Through this project, I gained practical experience in:
- Exploratory Data Analysis.
- Data cleaning and preprocessing.
- Descriptive statistics.
- Data visualisation.
- Pattern recognition.
- Interactive visualisation using Plotly.
- Working with Python libraries for data analysis.

## Conclusion
This project provided practical experience in understanding and analysing real-world data. It helped develop foundational skills in data analysis and visualisation, which are important steps in the machine learning workflow.
## Visualisation Results

### Age Distribution
![Age Histogram](screenshots/age_histogram.png)

### Fare Distribution
![Fare Boxplot](screenshots/fare_boxplot.png)

### Survival Count
![Survival Count](screenshots/survival_countplot.png)

### Correlation Heatmap
![Correlation Heatmap](screenshots/correlation_heatmap.png)