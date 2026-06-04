import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("final_round1_score.csv")

# Convert score column to numeric
df['score'] = pd.to_numeric(df['score'], errors='coerce')

# ==========================
# Basic Exploration
# ==========================

print("First 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns)

print("\nData Types")
print(df.dtypes)

print("\nMissing Values")
print(df.isnull().sum())

print("\nStatistical Summary")
print(df.describe())

# ==========================
# Average Score
# ==========================

print("\nAverage Score:", df['score'].mean())
print("Highest Score:", df['score'].max())
print("Lowest Score:", df['score'].min())

# ==========================
# Top 10 Students
# ==========================

top_students = df.sort_values(
    by='score',
    ascending=False
).head(10)

print("\nTop 10 Students")
print(top_students[['student_name', 'team_name', 'score']])

# ==========================
# Score Distribution
# ==========================

plt.figure(figsize=(8,5))
sns.histplot(df['score'], bins=10, kde=True)

plt.title("Score Distribution")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.show()

# ==========================
# Team-wise Average Score
# ==========================

team_avg = df.groupby('team_name')['score'].mean().sort_values(ascending=False)

plt.figure(figsize=(12,6))
team_avg.plot(kind='bar')

plt.title("Average Score by Team")
plt.xlabel("Team Name")
plt.ylabel("Average Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ==========================
# Academic Year Analysis
# ==========================

plt.figure(figsize=(8,5))
sns.boxplot(
    x='academic_year',
    y='score',
    data=df
)

plt.title("Score Distribution by Academic Year")
plt.xticks(rotation=20)
plt.show()

# ==========================
# Year-wise Analysis
# ==========================

plt.figure(figsize=(6,5))
sns.barplot(
    x='year',
    y='score',
    data=df,
    estimator='mean'
)

plt.title("Average Score by Graduation Year")
plt.ylabel("Average Score")
plt.show()

# ==========================
# Top Teams
# ==========================

top_teams = df.groupby('team_name')['score'].mean().sort_values(ascending=False)

print("\nTop Performing Teams")
print(top_teams.head(10))

# ==========================
# Correlation
# ==========================

numeric_df = df[['score', 'year']]

plt.figure(figsize=(5,4))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Matrix")
plt.show()

print("\nEDA Completed Successfully!")