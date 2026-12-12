import pandas as pd

files = [
    "customs_quality_report.xlsx",
    "employee_duplicates_report.xlsx",
    "invoice_quality_report_v2.xlsx",
    "near_duplicates_customers_report.xlsx",
    "payment_quality_report.xlsx",
    "product_duplicates_report.xlsx",
    "shipment_quality_report.xlsx",
    "shipment_duplicates_detailed_report.xlsx",
    "supplier_duplicates_report.xlsx",
]

for file in files:
    print("\n" + "=" * 70)
    print("FILE:", file)

    try:
        excel = pd.ExcelFile(file)

        for sheet in excel.sheet_names:
            df = pd.read_excel(file, sheet_name=sheet)

            print("\nSheet:", sheet)
            print("Rows:", len(df))
            print("Columns:", list(df.columns))

    except Exception as e:
        print("ERROR:", e)