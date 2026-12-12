import pandas as pd

m = pd.read_csv("results/final/per_drug_metrics.csv")
ridge = m[m["model"] == "ridge"].set_index("label")
mlp = m[m["model"] == "mlp"].set_index("label")

print("drugs:", len(ridge))
print("ridge mean spearman:", round(ridge["spearman"].mean(), 3))
print("ridge mean r2:", round(ridge["r2"].mean(), 3))
print("drugs where ridge r2 is above mlp r2:", int((ridge["r2"] > mlp["r2"]).sum()))
