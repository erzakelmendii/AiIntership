import pandas as pd
import os


df = pd.read_csv("data/train.csv", header=None, names=["label", "title", "description"])


label_map = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
df["label"] = df["label"].map(label_map)


df["text"] = df["title"].fillna("") + " " + df["description"].fillna("")


df = df[["text", "label"]]


os.makedirs("data", exist_ok=True)
df.to_csv("data/dataset.csv", index=False)

print("Saved cleaned dataset to data/dataset.csv")
print(df.head())

