
# ==========================================
# PROJECT: TITANIC DATASET - EDA
# ==========================================

# Step 1: Import Pandas library
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Load the Titanic dataset
df = pd.read_csv("dataset/Titanic-Dataset.csv")

# Step 3: Display the first five rows
print("\n FIRST FIVE ROWS")
print(df.head())

# Step 4: Display the last five rows
print("\n LAST FIVE ROWS")
print(df.tail())

# Step 5: Display dataset dimensions
print("\n DATASET SHAPE")
print(df.shape)

# Step 6: Display column information
print("\n DATASET INFORMATION")
df.info()

# Step 7: Display statistical summary
print("\n STATISTICAL SUMMARY")
print(df.describe())


# ==========================================
# STAGE 5: DATA CLEANING
# ==========================================

# Step 1: Check missing values
print("\n MISSING VALUES IN EACH COLUMN")
print(df.isnull().sum())

# Step 2: Check missing value percentages
print("\n MISSING VALUE PERCENTAGE")
print((df.isnull().sum() / len(df)) * 100)

# Step 3: Check duplicate records
print("\n DUPLICATE RECORDS")
print(df.duplicated().sum())


# Step 4: Create a copy of the original dataset
df_clean = df.copy()

# Step 5: Fill missing Age values with median
df_clean["Age"] = df_clean["Age"].fillna(
    df_clean["Age"].median()
)

# Step 6: Fill missing Embarked values with mode
df_clean["Embarked"] = df_clean["Embarked"].fillna(
    df_clean["Embarked"].mode()[0]
)

# Step 7: Drop Cabin column
df_clean = df_clean.drop(columns=["Cabin"])

# Step 8: Check missing values after cleaning
print("\n MISSING VALUES AFTER CLEANING")
print(df_clean.isnull().sum())

# Step 9: Display cleaned dataset information
print("\n CLEANED DATASET INFORMATION")
df_clean.info()


# Step 10: Save cleaned dataset
df_clean.to_csv(
    "dataset/Titanic-Cleaned.csv",
    index=False
)

print("\n Cleaned dataset saved successfully!")


# ==========================================
# STAGE 6: STATISTICAL ANALYSIS
# ==========================================

# Step 1: Calculate Mean
print("\n MEAN (AVERAGE)")
print(df_clean[["Age", "Fare"]].mean())

# Step 2: Calculate Median
print("\n MEDIAN")
print(df_clean[["Age", "Fare"]].median())

# Step 3: Calculate Mode
print("\n MODE")
print(df_clean[["Age", "Fare"]].mode())

# Step 4: Calculate Standard Deviation
print("\n STANDARD DEVIATION")
print(df_clean[["Age", "Fare"]].std())

# Step 5: Calculate Variance
print("\n VARIANCE")
print(df_clean[["Age", "Fare"]].var())

# Step 6: Find Minimum Values
print("\n MINIMUM VALUES")
print(df_clean[["Age", "Fare"]].min())

# Step 7: Find Maximum Values
print("\n MAXIMUM VALUES")
print(df_clean[["Age", "Fare"]].max())

# Step 8: Calculate Quartiles
print("\n QUARTILES")
print(df_clean[["Age", "Fare"]].quantile([0.25, 0.50, 0.75]))

# Step 9: Generate Complete Statistical Summary
print("\n COMPLETE STATISTICAL SUMMARY")
print(df_clean.describe())


# ==========================================
# CATEGORICAL DATA ANALYSIS
# ==========================================

# Count male and female passengers
print("\n PASSENGER GENDER COUNTS")
print(df_clean["Sex"].value_counts())

# Count passengers in each class
print("\n PASSENGER CLASS COUNTS")
print(df_clean["Pclass"].value_counts())

# Count passengers by embarkation port
print("\n EMBARKATION COUNTS")
print(df_clean["Embarked"].value_counts())

# Calculate survival counts
print("\n SURVIVAL COUNTS")
print(df_clean["Survived"].value_counts())


# ==========================================
# STAGE 7: DATA VISUALIZATION
# ==========================================

import os

# Create screenshots folder if it does not exist
os.makedirs("screenshots", exist_ok=True)

# Set visualization style
sns.set_style("whitegrid")

# 1. HISTOGRAM - Age Distribution

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df_clean,
    x="Age",
    bins=20,
    kde=True
)

plt.title("Distribution of Passenger Ages")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.savefig("screenshots/age_histogram.png")
plt.show()
plt.close()


# 2. BOXPLOT - Passenger Fare

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df_clean,
    x="Fare"
)

plt.title("Boxplot of Passenger Fares")
plt.xlabel("Fare")

plt.savefig("screenshots/fare_boxplot.png")
plt.show()
plt.close()


# 3. COUNTPLOT - Passenger Survival

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df_clean,
    x="Survived"
)

plt.title("Number of Survivors and Non-Survivors")
plt.xlabel("Survival Status (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")

plt.savefig("screenshots/survival_countplot.png")
plt.show()
plt.close()


# 4. SCATTERPLOT - Age vs Fare

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df_clean,
    x="Age",
    y="Fare",
    hue="Survived"
)

plt.title("Passenger Age vs Fare")
plt.xlabel("Age")
plt.ylabel("Fare")

plt.savefig("screenshots/age_fare_scatterplot.png")
plt.show()
plt.close()


# 4. SCATTERPLOT - Age vs Fare

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df_clean,
    x="Age",
    y="Fare",
    hue="Survived"
)

plt.title("Passenger Age vs Fare")
plt.xlabel("Age")
plt.ylabel("Fare")

plt.savefig("screenshots/age_fare_scatterplot.png")
plt.show()
plt.close()


# 5. CORRELATION HEATMAP

plt.figure(figsize=(10, 7))

correlation = df_clean.select_dtypes(
    include="number"
).corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap of Titanic Dataset")

plt.savefig("screenshots/correlation_heatmap.png")
plt.show()
plt.close()


# 6. PAIRPLOT

pair_data = df_clean[
    ["Age", "Fare", "Pclass", "Survived"]
]

pair_graph = sns.pairplot(
    pair_data,
    hue="Survived"
)

pair_graph.fig.suptitle(
    "Pairplot of Titanic Dataset",
    y=1.02
)

pair_graph.fig.savefig(
    "screenshots/titanic_pairplot.png"
)

plt.show()
plt.close()


# STAGE 8: DATA INSIGHTS AND PATTERN RECOGNITION

print("\n========== DATA INSIGHTS ==========")

# 1. Survival rate by gender
print("\nSURVIVAL RATE BY GENDER")
gender_survival = df_clean.groupby("Sex")["Survived"].mean() * 100
print(gender_survival)

# 2. Survival rate by passenger class
print("\nSURVIVAL RATE BY PASSENGER CLASS")
class_survival = df_clean.groupby("Pclass")["Survived"].mean() * 100
print(class_survival)

# 3. Survival rate by age group
df_clean["AgeGroup"] = pd.cut(
    df_clean["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teenager", "Young Adult", "Adult", "Senior"],
    include_lowest=True
)

print("\nSURVIVAL RATE BY AGE GROUP")
age_survival = df_clean.groupby("AgeGroup")["Survived"].mean() * 100
print(age_survival)

# 4. Average fare paid by survivors and non-survivors
print("\nAVERAGE FARE BY SURVIVAL STATUS")
fare_survival = df_clean.groupby("Survived")["Fare"].mean()
print(fare_survival)

# 5. Passenger count by gender
print("\nPASSENGER COUNT BY GENDER")
print(df_clean["Sex"].value_counts())

# 6. Passenger count by class
print("\nPASSENGER COUNT BY CLASS")
print(df_clean["Pclass"].value_counts())

# 7. Save the insights into a text file
with open("screenshots/data_insights.txt", "w") as file:
    file.write("SURVIVAL RATE BY GENDER\n")
    file.write(gender_survival.to_string())
    file.write("\n\nSURVIVAL RATE BY CLASS\n")
    file.write(class_survival.to_string())
    file.write("\n\nSURVIVAL RATE BY AGE GROUP\n")
    file.write(age_survival.to_string())
    file.write("\n\nAVERAGE FARE BY SURVIVAL STATUS\n")
    file.write(fare_survival.to_string())

print("\nInsights saved successfully!")


# STAGE 9: INTERACTIVE VISUALISATION USING PLOTLY

import plotly.express as px
import os

# Create folder for interactive graphs
os.makedirs("screenshots", exist_ok=True)

# 1. Interactive histogram of passenger ages
fig1 = px.histogram(
    df_clean,
    x="Age",
    nbins=20,
    title="Interactive Distribution of Passenger Ages",
    labels={"Age": "Passenger Age"},
    color_discrete_sequence=["skyblue"]
)

fig1.write_html("screenshots/interactive_age_histogram.html")
fig1.show()


# 2. Interactive bar chart of survival by gender
gender_data = (
    df_clean.groupby("Sex")["Survived"].mean().reset_index()
)
gender_data["Survival Rate (%)"] = gender_data["Survived"] * 100

fig2 = px.bar(
    gender_data,
    x="Sex",
    y="Survival Rate (%)",
    title="Survival Rate by Gender",
    color="Sex",
    text_auto=".2f"
)

fig2.write_html("screenshots/interactive_gender_survival.html")
fig2.show()


# 3. Interactive scatter plot of age and fare
fig3 = px.scatter(
    df_clean,
    x="Age",
    y="Fare",
    color="Survived",
    hover_data=["Sex", "Pclass"],
    title="Passenger Age vs Fare",
    labels={
        "Age": "Passenger Age",
        "Fare": "Ticket Fare",
        "Survived": "Survival Status"
    }
)

fig3.write_html("screenshots/interactive_age_fare.html")
fig3.show()

print("\nAll interactive Plotly graphs saved successfully!")
