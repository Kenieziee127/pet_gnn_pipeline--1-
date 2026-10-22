import json
import urllib.request
from collections import Counter

with urllib.request.urlopen("http://localhost:8000/pets") as r:
    d = json.load(r)
if not isinstance(d, list):
    d = next(v for v in d.values() if isinstance(v, list))

for field in ["pet_type", "pet_age", "pet_sex", "pet_size", "area",
              "provider_type", "friendly_with_children", "outdoor_frequency",
              "exercise", "housing"]:
    print(field, dict(Counter(p.get(field) for p in d)))
print("duplicate ids:", len(d) - len({p["pet_id"] for p in d}))