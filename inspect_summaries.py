import pandas as pd

reports = {
    "customs_quality_report.xlsx": ["Issue Summary", "Duplicate Summary"],
    "invoice_quality_report_v2.xlsx": ["Summary", "Issue Summary"],
    "payment_quality_report.xlsx": ["Summary", "Issue Summary"],
    "product_duplicates_report.xlsx": ["Summary"],
    "shipment_quality_report.xlsx": ["Statistics", "Summary"],
    "shipment_duplicates_detailed_report.xlsx": ["Summary"],
    "supplier_duplicates_report.xlsx": ["Summary"],
}

for file, sheets in reports.items():
    print("\n" + "=" * 75)
    print("FILE:", file)

    for sheet in sheets:
        print("\n---", sheet, "---")

        try:
            df = pd.read_excel(file, sheet_name=sheet)
            print(df.to_string(index=False))
        except Exception as e:
            print("ERROR:", e)
