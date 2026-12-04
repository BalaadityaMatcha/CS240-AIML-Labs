import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("tree_survey_data.csv")
df.dropna(inplace = True)
df = df.loc[df["Tree Height"] > 0]
df
df = df.loc[df["Tree Trunk Thickness"] > 0]
df = df.loc[df["Tree Leaf Size"] > 0]
df = df.loc[df["Left Sub Leaf Size"] > 0]
df = df.loc[df["Right Sub Leaf Size"] > 0]
df = df.loc[df["Middle Sub Leaf Size"] > 0]

df.plot()
plt.show()

df = df[df["Surveyor"] != 'Charlie']

(ali, bob) = df.groupby("Surveyor")
bob = bob[1]
bob

df.loc[bob.index, ["Tree Height", "Tree Trunk Thickness", "Tree Leaf Size", "Left Sub Leaf Size", "Right Sub Leaf Size", "Middle Sub Leaf Size"]] /= 10
df

df.plot()
plt.show()
