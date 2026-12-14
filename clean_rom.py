import pandas as pd

# Load dataset
df = pd.read_csv("smartphone.csv")

# 1️⃣ Fill ROM by Brand + Model median
df["ROM"] = df.groupby(["Brand", "Model"])["ROM"].transform(
    lambda x: x.fillna(x.median())
)

# 2️⃣ Fill remaining ROM by Brand median
df["ROM"] = df.groupby("Brand")["ROM"].transform(
    lambda x: x.fillna(x.median())
)

# 3️⃣ Final fallback: global median
df["ROM"] = df["ROM"].fillna(df["ROM"].median())

# Save cleaned dataset
df.to_csv("smartphones_cleaned.csv", index=False)

print("ROM missing values filled successfully!")
print("Remaining missing ROM:", df["ROM"].isna().sum())
