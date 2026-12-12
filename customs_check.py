
import pandas as pd
from database import load_table

# Load database tables
declarations = load_table("customs_declarations")
shipments = load_table("shipments")
products = load_table("products")

# Merge declarations with shipments
data = declarations.merge(
    shipments[
        ["id", "product_id", "shipment_type", "ship_date", "arrival_date"]
    ],
    left_on="shipment_id",
    right_on="id",
    suffixes=("_decl", "_ship")
)

# Convert dates
for col in ["release_date", "ship_date", "arrival_date"]:
    data[col] = pd.to_datetime(data[col], errors="coerce")

# 1. Date analysis by shipment type
print("\n--- DATE CHECK BY SHIPMENT TYPE ---")

for shipment_type, group in data.groupby("shipment_type"):
    print(f"\n{shipment_type}")
    print("Total:", len(group))
    print("Release before shipment:",
          (group["release_date"] < group["ship_date"]).sum())
    print("Release after arrival:",
          (group["release_date"] > group["arrival_date"]).sum())
    print(
        "Release between shipment and arrival:",
        (
            (group["release_date"] >= group["ship_date"]) &
            (group["release_date"] <= group["arrival_date"])
        ).sum()
    )

# 2. Duplicate declaration numbers
print("\n--- DUPLICATE DECLARATION RECORD COMPARISON ---")

duplicates = declarations[
    declarations["declaration_no"].duplicated(keep=False)
].sort_values("declaration_no")

comparison_columns = [
    col for col in declarations.columns if col != "id"
]

groups = duplicates.groupby("declaration_no")

identical_groups = sum(
    len(group.drop_duplicates(subset=comparison_columns)) == 1
    for _, group in groups
)

different_groups = len(groups) - identical_groups

print("Duplicate groups:", len(groups))
print("Identical groups:", identical_groups)
print("Groups with differences:", different_groups)

# 3. HS code comparison
print("\n--- HS MISMATCH DETAILS ---")

data = data.merge(
    products[["id", "hs_code"]],
    left_on="product_id",
    right_on="id",
    suffixes=("", "_product")
)

declaration_hs = data["hs_code"].astype(str).str.strip()
product_hs = data["hs_code_product"].astype(str).str.strip()

mismatches = data[declaration_hs != product_hs]

print("Total mismatches:", len(mismatches))
print(
    "7-digit declaration codes:",
    (declaration_hs.loc[mismatches.index].str.len() == 7).sum()
)
print(
    "8-digit declaration codes:",
    (declaration_hs.loc[mismatches.index].str.len() == 8).sum()
)

print(
    mismatches[
        [
            "id_decl",
            "declaration_no",
            "shipment_type",
            "hs_code",
            "hs_code_product"
        ]
    ].to_string(index=False)
)
