# 📂 RetainIQ Data Folder

Place your **Online Retail II** CSV file here before running the app.

## Expected file name
```
online_retail_II.csv
```

## How to get the dataset
Download from UCI ML Repository:
https://archive.ics.uci.edu/ml/datasets/Online+Retail+II

Or use any retail transaction CSV with these columns:
| Column | Type | Description |
|---|---|---|
| Invoice | str | Invoice number (prefix C = cancellation) |
| StockCode | str | Product code |
| Description | str | Product name |
| Quantity | int | Units purchased |
| InvoiceDate | datetime | Transaction date/time |
| Price | float | Unit price (GBP) |
| Customer ID | str | Unique customer identifier |
| Country | str | Country of customer |

## After placing the file
Run the app:
```bash
cd /home/claude/retainiq
streamlit run app.py
```

The app will auto-detect `data/online_retail_II.csv` on startup.
No upload needed via the browser sidebar.
