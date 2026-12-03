import requests
import pandas as pd
import re

from bs4 import BeautifulSoup
from pathlib import Path


# 1. Define webpage and output file path
URL = "https://www.counterwatch.gg/stats/overwatch/heroes"

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FILE = PROJECT_DIR / "data" / "hero_win_rates.csv"

# 2. Retrieve webpage
response = requests.get(URL, timeout=30)
response.raise_for_status()
response.encoding = "utf-8"

soup = BeautifulSoup(response.text, "html.parser")

# 3. Extract individual hero statistics
heroes = []

pattern = re.compile(
    r"^(.+?)\s+(Tank|Damage|Support)\s+(\d+(?:\.\d+)?)%\s+([SABCDF])$"
)

for link in soup.find_all("a"):

    text = link.get_text(" ", strip=True)
    match = pattern.fullmatch(text)

    if match:
        hero, role, win_rate, tier = match.groups()

        heroes.append({
            "hero": hero,
            "role": role,
            "win_rate": float(win_rate) / 100
        })

# 4. Construct and organize DataFrame
df = pd.DataFrame(
    heroes, columns=["hero", "role", "win_rate"]
)

df = df.drop_duplicates()

role_order = ["Tank", "Damage", "Support"]

df["role"] = pd.Categorical(
    df["role"],
    categories=role_order,
    ordered=True
)

df = df.sort_values(
    by=["role", "hero"]
).reset_index(drop=True)

# 5. Validate scraped data
expected_counts = {
    "Tank": 15,
    "Damage": 23,
    "Support": 16
}

actual_counts = df["role"].value_counts().to_dict()

if len(df) != 54:
    raise ValueError(f"Expected 54 heroes, found {len(df)}.")

if actual_counts != expected_counts:
    raise ValueError("Unexpected hero role counts.")

if df["hero"].duplicated().any():
    raise ValueError("Duplicate hero names detected.")

if not df["win_rate"].between(0, 1).all():
    raise ValueError("Invalid win rate detected.")

# 6. Export CSV file
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

# 7. Display results
print(df.to_string(index=False))

print("\nHero counts by role:")
print(df["role"].value_counts())

print(f"\nTotal heroes: {len(df)}")
print(f"\nCSV successfully saved to:\n{OUTPUT_FILE}")
