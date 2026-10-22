"""
Run from the pet_gnn_pipeline folder:  python real_only_stats.py
Assumes the cleaned files keep the order real rows first, synthetic rows after
(00_generate_synthetic.py concatenates real + synthetic, so this should hold).
It prints a check so you can confirm that assumption. Reads files only.
"""
import pandas as pd

N_REAL_GUARDIANS = 101
N_REAL_PETS = 39

g = pd.read_csv("data/guardians_clean.csv")
p = pd.read_csv("data/providers_pets_clean.csv")

print("ORDER CHECK (photo links should exist only for the real pets)")
with_photo = p.loc[p["photo_urls"].notna(), "pet_id"].tolist()
print("  pets with a photo:", len(with_photo))
print("  first / last of them:", with_photo[:2], with_photo[-2:])
print("  last 'real' pet row:", p["pet_id"].iloc[N_REAL_PETS - 1],
      "| first 'synthetic' row:", p["pet_id"].iloc[N_REAL_PETS])

rp = p.iloc[:N_REAL_PETS]
rg = g.iloc[:N_REAL_GUARDIANS]


def show(title, series):
    print(f"\n{title}")
    vc = series.value_counts()
    for k, v in vc.items():
        print(f"  {k}: {v} ({v / len(series) * 100:.1f}%)")


print("\n" + "=" * 60)
print(f"REAL PETS ONLY (n = {len(rp)})")
show("pet_type", rp["pet_type"])
show("provider_type", rp["provider_type"])
show("pet_sex", rp["pet_sex"])
show("area", rp["area"])
print("\nmissing care_instructions:", int(rp["care_instructions"].isna().sum()))
print("missing photo_urls:", int(rp["photo_urls"].isna().sum()))

print("\n" + "=" * 60)
print(f"REAL GUARDIANS ONLY (n = {len(rg)})")
show("area", rg["area"])
show("pref_pet_type", rg["pref_pet_type"])