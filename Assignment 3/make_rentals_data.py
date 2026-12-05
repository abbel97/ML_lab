# make_rentals_data.py - synthetic Addis Ababa rental listings for the Unit 3 advanced assignment
# Writes rentals.csv (3,000 listings) and rentals_truth.csv (500 more listings with the noise-free mean log-rent)
import numpy as np
import pandas as pd

rng = np.random.default_rng(303)
SUB = pd.DataFrame({
    "sub_city": ["Bole", "Kirkos", "Arada", "Lideta", "Yeka", "Addis Ketema", "Nifas Silk-Lafto",
                 "Gulele", "Kolfe Keranio", "Lemi Kura", "Akaky Kaliti"],
    "offset": [0.35, 0.30, 0.25, 0.15, 0.10, 0.05, 0.00, -0.05, -0.10, -0.15, -0.20],   # location premium (log scale)
    "km": [6, 3, 2, 3, 7, 3, 9, 5, 9, 13, 14],                                            # typical distance to the centre
    "share": [0.16, 0.10, 0.06, 0.06, 0.11, 0.05, 0.10, 0.06, 0.10, 0.10, 0.10],
})
SIGMA = 0.15                                                   # noise SD of log-rent

def listings(n, seed):
    r = np.random.default_rng(seed)
    s = r.choice(len(SUB), n, p=SUB.share.values)
    off = SUB.offset.values[s]
    size = np.clip(np.round(r.lognormal(np.log(85), 0.38, n)), 30, 250)
    beds = np.clip(np.round(size / 38 + r.normal(0, 0.4, n)), 1, 5).astype(int)
    age = np.clip(np.round(6 + 45 * (off + 0.2) + r.normal(0, 5, n)), 0, 60).astype(int)   # central areas are older
    dist = np.round(np.clip(SUB.km.values[s] + r.normal(0, 1.5, n), 0.5, None), 1)
    floor = r.integers(0, 13, n)
    condo = (r.random(n) < np.where(off < 0.05, 0.5, 0.2)).astype(int)
    parking = (r.random(n) < np.clip(0.25 + size / 400, 0, 0.9)).astype(int)
    furnished = (r.random(n) < 0.3).astype(int)
    photos = r.integers(0, 21, n)
    owner = (r.random(n) < 0.45).astype(int)
    mu = (6.10 + off + 0.85 * np.log(size) - 0.010 * age - 0.012 * (dist - SUB.km.values[s])
          + 0.010 * np.minimum(floor, 6) + 0.08 * parking + 0.12 * furnished - 0.12 * condo)
    eps = r.normal(0, SIGMA, n)
    rent = np.round(np.exp(mu + eps), -2)
    # a listing rents within 30 days if it is not overpriced for what it is, and is well presented
    z = 0.4 - 9 * eps + 0.07 * photos - 0.5 * owner + 0.3 * furnished + 2.0 * off
    rented = (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    df = pd.DataFrame({"sub_city": SUB.sub_city.values[s], "size_m2": size.astype(int), "bedrooms": beds,
                       "floor": floor, "building_age": age, "distance_km": dist, "condominium": condo,
                       "parking": parking, "furnished": furnished, "photos": photos,
                       "listed_by": np.where(owner == 1, "owner", "agent"),
                       "monthly_rent": rent.astype(int), "rented_30d": rented})
    return df, mu

data, _ = listings(3000, 1)
data.insert(0, "listing_id", rng.permutation(np.arange(10001, 13001)))
data.to_csv("rentals.csv", index=False)
truth, mu = listings(500, 2)
truth["mean_log_rent"] = np.round(mu, 5)
truth.drop(columns=["monthly_rent", "rented_30d"]).to_csv("rentals_truth.csv", index=False)

print(f"{len(data):,} listings; median rent {data.monthly_rent.median():,.0f} birr; "
      f"rented within 30 days {data.rented_30d.mean():.1%}; truth file {len(truth)} rows")