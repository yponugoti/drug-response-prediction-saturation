import pandas as pd

m = pd.read_csv("data/final/drug_manifest.csv")
panel = pd.read_csv("data/final/gene_panel.csv")
ok = m[m["eligible"]]

print("total drugs listed:", len(m))
print("eligible:", len(ok))
print("excluded:", len(m) - len(ok))
print("cell lines per eligible drug: min", ok["n_cells"].min(), "max", ok["n_cells"].max(), "median", ok["n_cells"].median())
print("gene panel size:", len(panel))
