import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("dataset_23_features.csv")

#Drop label
df_corr = df.drop(columns=[" Label"])

#Compute correlation matrix
corr_matrix = df_corr.corr()

#Plot heatmap
plt.figure(figsize=(16, 12))
sns.heatmap(
    corr_matrix, 
    annot=False,
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap of Selected 23 Features", fontsize=18)
plt.tight_layout()
plt.show()