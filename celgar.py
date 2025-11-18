from sklearn.preprocessing import PowerTransformer as pow_tran
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Titanic Dataset.csv")
df.head(10)

min_age = df["Age"].min()
print(f"The Minimum age: {min_age}")

max_age = df["Age"].max()
print(f"The Maximum age: {max_age}")

bins = [0,15,30,45,60,75]

df["binned_age"] = pd.cut(df["Age"],bins)
print(df[["binned_age", "Age"]].head())

df["binned_age"].value_counts().plot(kind = "bar")
plt.title("Dance Class Age Distribution")
plt.xlabel("Ages")
plt.ylabel("Count")

labels = ["PassengerId", "Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]

for label in labels:
    print(f"Distribution of {label}")
    sns.displot(df[label])
    plt.show()
    print("Skewness-", df[label].skew())

df["log_SibSp"] = np.log(df["SibSp"])
df["log_Parch"] = np.log(df["Parch"])
df["log_Fare"] = np.log(df["Fare"])