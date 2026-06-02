import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
data = pd.read_csv("final_round1_score.csv")

print("Original Dataset")
print(data.head())

# -------------------
# Data Cleaning
# -------------------

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Replace "Not Set" with NaN
data["score"] = data["score"].replace("Not Set", pd.NA)

# Convert score to numeric
data["score"] = pd.to_numeric(data["score"], errors="coerce")

# Fill missing score values with mean
data["score"] = data["score"].fillna(data["score"].mean())

# Fill missing team names
data["team_name"] = data["team_name"].fillna("Unknown")

# Remove duplicate records
data.drop_duplicates(inplace=True)

# -------------------
# Dataset Information
# -------------------

print("\nDataset Info:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

# -------------------
# Visualization 1
# Score Distribution
# -------------------

plt.figure(figsize=(8,5))
plt.hist(data["score"], bins=10)
plt.title("Score Distribution")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.show()

# -------------------
# Visualization 2
# Academic Year Count
# -------------------

plt.figure(figsize=(8,5))
data["academic_year"].value_counts().plot(kind="bar")
plt.title("Students by Academic Year")
plt.xlabel("Academic Year")
plt.ylabel("Count")
plt.show()

# -------------------
# Visualization 3
# Year Distribution
# -------------------

plt.figure(figsize=(6,6))
data["year"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%"
)
plt.title("Year Distribution")
plt.ylabel("")
plt.show()

# -------------------
# Visualization 4
# Score by Year
# -------------------

plt.figure(figsize=(8,5))
sns.boxplot(x="year", y="score", data=data)
plt.title("Score by Year")
plt.show()

# -------------------
# Visualization 5
# Correlation Heatmap
# -------------------

plt.figure(figsize=(6,4))
sns.heatmap(
    data[["score", "year"]].corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.show()

# Save Cleaned Dataset
data.to_csv("cleaned_dataset.csv", index=False)

print("\nCleaned Dataset Saved Successfully")