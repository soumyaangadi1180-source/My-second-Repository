
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "dataset" / "gold_prices.csv"
VISUAL_DIR = BASE_DIR / "visualizations"
REPORT_DIR = BASE_DIR / "reports"

VISUAL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# 1. Load dataset
df = pd.read_csv(DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

# 2. Data cleaning
df["Gold_Price_INR"] = pd.to_numeric(
    df["Gold_Price_INR"], errors="coerce"
)
df = df.dropna(subset=["Date", "Gold_Price_INR"])

if df.empty or (df["Gold_Price_INR"] <= 0).any():
    raise ValueError("Dataset must contain positive gold prices.")

# 3. Calculate monthly returns
df["Monthly_Return_%"] = (
    df["Gold_Price_INR"].pct_change() * 100
)

# 4. Moving average
df["3_Month_Average"] = (
    df["Gold_Price_INR"].rolling(window=3).mean()
)

# 5. Year-wise analysis
df["Year"] = df["Date"].dt.year

yearly = df.groupby("Year").agg(
    Average_Price=("Gold_Price_INR", "mean"),
    Minimum_Price=("Gold_Price_INR", "min"),
    Maximum_Price=("Gold_Price_INR", "max")
).round(2)

yearly["Yearly_Change_%"] = (
    yearly["Average_Price"].pct_change() * 100
).round(2)

# 6. Overall analysis
first_price = df["Gold_Price_INR"].iloc[0]
last_price = df["Gold_Price_INR"].iloc[-1]

total_change = ((last_price - first_price) / first_price) * 100

average_price = df["Gold_Price_INR"].mean()
highest_price = df["Gold_Price_INR"].max()
lowest_price = df["Gold_Price_INR"].min()

average_return = df["Monthly_Return_%"].mean()
volatility = df["Monthly_Return_%"].std()

# 7. Display results
print("\n========== GOLD PRICE TREND ANALYSIS ==========")

print("\nFirst Recorded Price:", first_price)
print("Latest Recorded Price:", last_price)
print("Average Gold Price:", round(average_price, 2))
print("Highest Gold Price:", highest_price)
print("Lowest Gold Price:", lowest_price)

print("\nTotal Price Change: {:.2f}%".format(total_change))
print("Average Monthly Return: {:.2f}%".format(average_return))
print("Monthly Return Volatility: {:.2f}%".format(volatility))

print("\n========== YEAR-WISE ANALYSIS ==========")
print(yearly)

# 8. Investment insights from historical data
print("\n========== INVESTMENT INSIGHTS ==========")

if total_change > 0:
    print("Gold prices increased over the selected period.")
elif total_change < 0:
    print("Gold prices decreased over the selected period.")
else:
    print("Gold prices remained unchanged.")

if not np.isnan(volatility):
    if volatility > 3:
        print("Price movements show relatively high volatility.")
    else:
        print("Price movements show relatively low volatility.")

print("\nNote: Historical performance does not guarantee future returns.")

# 9. Save analysis reports
df.to_csv(REPORT_DIR / "monthly_analysis.csv", index=False)
yearly.to_csv(REPORT_DIR / "yearly_analysis.csv")

# 10. Visualization 1 - Gold price trend
plt.figure(figsize=(11, 5))
plt.plot(df["Date"], df["Gold_Price_INR"],
         marker="o", label="Gold Price")
plt.title("Gold Price Trend in India")
plt.xlabel("Date")
plt.ylabel("Price (INR per 10 grams)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(VISUAL_DIR / "gold_price_trend.png")
plt.show()

# 11. Visualization 2 - Moving average
plt.figure(figsize=(11, 5))
plt.plot(df["Date"], df["Gold_Price_INR"],
         label="Actual Price")
plt.plot(df["Date"], df["3_Month_Average"],
         label="3-Month Moving Average")
plt.title("Gold Price Moving Average Analysis")
plt.xlabel("Date")
plt.ylabel("Price (INR per 10 grams)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(VISUAL_DIR / "moving_average.png")
plt.show()

# 12. Visualization 3 - Monthly returns
returns = df.dropna(subset=["Monthly_Return_%"])

plt.figure(figsize=(11, 5))
plt.bar(returns["Date"], returns["Monthly_Return_%"])
plt.axhline(0, linewidth=1)
plt.title("Monthly Gold Price Returns")
plt.xlabel("Date")
plt.ylabel("Return (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(VISUAL_DIR / "monthly_returns.png")
plt.show()

# 13. Visualization 4 - Year-wise average price
plt.figure(figsize=(9, 5))
plt.bar(yearly.index.astype(str), yearly["Average_Price"])
plt.title("Year-wise Average Gold Price")
plt.xlabel("Year")
plt.ylabel("Average Price (INR per 10 grams)")
plt.tight_layout()
plt.savefig(VISUAL_DIR / "yearly_comparison.png")
plt.show()

# 14. Visualization 5 - Return distribution
if not returns.empty:
    plt.figure(figsize=(9, 5))
    sns.histplot(returns["Monthly_Return_%"], kde=True)
    plt.title("Distribution of Monthly Gold Returns")
    plt.xlabel("Monthly Return (%)")
    plt.tight_layout()
    plt.savefig(VISUAL_DIR / "return_distribution.png")
    plt.show()

print("\n========================================")
print("PROJECT ANALYSIS COMPLETED SUCCESSFULLY!")
print("Reports saved in reports folder.")
print("Charts saved in visualizations folder.")
print("========================================")
