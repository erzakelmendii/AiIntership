
from sklearn.datasets import fetch_20newsgroups
import pandas as pd
import os


CATS = ['alt.atheism','comp.graphics','sci.space','talk.politics.misc']


train = fetch_20newsgroups(subset='train', categories=CATS, remove=('headers','footers','quotes'))
test  = fetch_20newsgroups(subset='test',  categories=CATS, remove=('headers','footers','quotes'))

texts  = list(train.data) + list(test.data)
labels = list(train.target) + list(test.target)
target_names = train.target_names

df = pd.DataFrame({
    "text": texts,
    "label": [target_names[i] for i in labels]
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/dataset.csv", index=False)
print("Saved data/dataset.csv")
print("Samples per class:")
print(df['label'].value_counts())

