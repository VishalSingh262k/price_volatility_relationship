# Importing required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from arch import arch_model
from statsmodels.tsa.api import VAR

"""Data Loading"""

# Loading datasets
FTSE100 = pd.read_csv("FTSE 100 Historical Price Data.csv")
HistoricalInflationRate = pd.read_csv("historical-inflation-rate-by-year.csv")
FEDFundsRate = pd.read_csv("fed-funds-rate-historical-chart.csv")
EnergyPrices = pd.read_excel("Energy Prices.xlsx")
SP500 = pd.read_csv("S&P 500 Historical Data.csv")

"""Exploratory Data Analysis"""

# Printing dataframe information
print("Showing FTSE100 info:\n", FTSE100.info(), "\n")
print("Showing HistoricalInflationRate info:\n", HistoricalInflationRate.info(), "\n")
print("Showing FEDFundsRate info:\n", FEDFundsRate.info(), "\n")
print("Showing EnergyPrices info:\n", EnergyPrices.info(), "\n")
print("Showing SP500 info:\n", SP500.info(), "\n")

# Printing first rows
print("Displaying FTSE100 head:\n", FTSE100.head(), "\n")
print("Displaying HistoricalInflationRate head:\n", HistoricalInflationRate.head(), "\n")
print("Displaying FEDFundsRate head:\n", FEDFundsRate.head(), "\n")
print("Displaying EnergyPrices head:\n", EnergyPrices.head(), "\n")
print("Displaying SP500 head:\n", SP500.head(), "\n")

# Printing last rows
print("Displaying FTSE100 tail:\n", FTSE100.tail(), "\n")
print("Displaying HistoricalInflationRate tail:\n", HistoricalInflationRate.tail(), "\n")
print("Displaying FEDFundsRate tail:\n", FEDFundsRate.tail(), "\n")
print("Displaying EnergyPrices tail:\n", EnergyPrices.tail(), "\n")
print("Displaying SP500 tail:\n", SP500.tail(), "\n")

# Printing descriptive statistics
print("Summarising FTSE100:\n", FTSE100.describe(), "\n")
print("Summarising HistoricalInflationRate:\n", HistoricalInflationRate.describe(), "\n")
print("Summarising FEDFundsRate:\n", FEDFundsRate.describe(), "\n")
print("Summarising EnergyPrices:\n", EnergyPrices.describe(), "\n")
print("Summarising SP500:\n", SP500.describe(), "\n")

# Checking duplicates
print("Counting FTSE100 duplicates:", FTSE100.duplicated().sum())
print("Counting HistoricalInflationRate duplicates:", HistoricalInflationRate.duplicated().sum())
print("Counting FEDFundsRate duplicates:", FEDFundsRate.duplicated().sum())
print("Counting EnergyPrices duplicates:", EnergyPrices.duplicated().sum())
print("Counting SP500 duplicates:", SP500.duplicated().sum())

# Dropping duplicates
FTSE100.drop_duplicates(inplace=True)
HistoricalInflationRate.drop_duplicates(inplace=True)
FEDFundsRate.drop_duplicates(inplace=True)
EnergyPrices.drop_duplicates(inplace=True)
SP500.drop_duplicates(inplace=True)

# Verifying duplicates after dropping
print("Rechecking FTSE100 duplicates:", FTSE100.duplicated().sum())
print("Rechecking HistoricalInflationRate duplicates:", HistoricalInflationRate.duplicated().sum())
print("Rechecking FEDFundsRate duplicates:", FEDFundsRate.duplicated().sum())
print("Rechecking EnergyPrices duplicates:", EnergyPrices.duplicated().sum())
print("Rechecking SP500 duplicates:", SP500.duplicated().sum())

# Checking null values
print("Checking FTSE100 nulls:\n", FTSE100.isnull().sum(), "\n")
print("Checking HistoricalInflationRate nulls:\n", HistoricalInflationRate.isnull().sum(), "\n")
print("Checking FEDFundsRate nulls:\n", FEDFundsRate.isnull().sum(), "\n")
print("Checking EnergyPrices nulls:\n", EnergyPrices.isnull().sum(), "\n")
print("Checking SP500 nulls:\n", SP500.isnull().sum(), "\n")

# Dropping null values
FTSE100.dropna(inplace=True)
HistoricalInflationRate.dropna(inplace=True)
FEDFundsRate.dropna(inplace=True)
EnergyPrices.dropna(inplace=True)
SP500.dropna(inplace=True)

# Verifying null values after cleaning
print("Rechecking FTSE100 nulls:\n", FTSE100.isnull().sum(), "\n")
print("Rechecking HistoricalInflationRate nulls:\n", HistoricalInflationRate.isnull().sum(), "\n")
print("Rechecking FEDFundsRate nulls:\n", FEDFundsRate.isnull().sum(), "\n")
print("Rechecking EnergyPrices nulls:\n", EnergyPrices.isnull().sum(), "\n")
print("Rechecking SP500 nulls:\n", SP500.isnull().sum(), "\n")

# Printing column names
print("Listing FTSE100 columns:\n", FTSE100.columns, "\n")
print("Listing HistoricalInflationRate columns:\n", HistoricalInflationRate.columns, "\n")
print("Listing FEDFundsRate columns:\n", FEDFundsRate.columns, "\n")
print("Listing EnergyPrices columns:\n", EnergyPrices.columns, "\n")
print("Listing SP500 columns:\n", SP500.columns, "\n")

"""Data Processing"""

# Converting FTSE100 date column
FTSE100["Date"] = pd.to_datetime(FTSE100["Date"], errors="coerce")
FTSE100.sort_values("Date", inplace=True)
FTSE100.reset_index(drop=True, inplace=True)

# Converting FTSE100 price column
FTSE100["Price"] = pd.to_numeric(FTSE100["Price"], errors="coerce")

# Sorting top 10 inflation values
Top10Inflation = HistoricalInflationRate.sort_values(
    "Macrotrends Data Download", ascending=False
).head(10)

# Sorting top 10 FED funds values
Top10FEDFundsRate = FEDFundsRate.sort_values(
    "Macrotrends Data Download", ascending=False
).head(10)

# Converting SP500 price column
SP500["Price"] = pd.to_numeric(SP500["Price"], errors="coerce")

"""Data Visualisation"""

# Plotting FTSE100 pairplot
sns.pairplot(FTSE100)
plt.suptitle("Pairplot of FTSE100 Data", y=1.02)
plt.show()

# Plotting top 10 FTSE closing prices
Top10ClosingPrices = FTSE100.nlargest(10, "Price")
plt.figure(figsize=(12, 6))
plt.plot(Top10ClosingPrices["Date"], Top10ClosingPrices["Price"])
plt.xlabel("Date")
plt.ylabel("Closing Price")
plt.title("FTSE 100 Top 10 Closing Prices Over Time")
plt.grid(True)
plt.show()

# Plotting HistoricalInflationRate pairplot
sns.pairplot(HistoricalInflationRate, vars=["Macrotrends Data Download", "Unnamed: 1"])
plt.suptitle("Pairplot of Historical Inflation Rate Data", y=1.02)
plt.show()

# Plotting top 10 inflation values
plt.figure(figsize=(10, 6))
plt.plot(Top10Inflation["Unnamed: 1"], Top10Inflation["Macrotrends Data Download"])
plt.xlabel("Time/Index")
plt.ylabel("Inflation Rate")
plt.title("Top 10 Inflation Rates")
plt.grid(True)
plt.show()

# Plotting SP500 pairplot
sns.pairplot(SP500)
plt.suptitle("Pairplot of SP500 Data", y=1.02)
plt.show()

# Plotting top 10 FED funds rates
plt.figure(figsize=(12, 6))
plt.plot(Top10FEDFundsRate["Macrotrends Data Download"], Top10FEDFundsRate["Unnamed: 1"])
plt.xlabel("Macrotrends Data Download")
plt.ylabel("FED Funds Rate")
plt.title("Top 10 FED Funds Rate Over Time")
plt.grid(False)
plt.show()

# Plotting top 10 SP500 prices
Top10PricesSP500 = SP500.nlargest(10, "Price")
plt.figure(figsize=(12, 6))
plt.plot(Top10PricesSP500["Price"], Top10PricesSP500["Date"])
plt.xlabel("Price")
plt.ylabel("Date")
plt.title("SP500 Top 10 Prices Over Time")
plt.show()

"""VAR and GARCH Model's Implementation"""

# Selecting energy price columns for VAR modelling
y = EnergyPrices[["Data 1: Crude Oil", "Unnamed: 2"]].apply(pd.to_numeric, errors="coerce")

# Dropping NaN values after conversion
y = y.dropna()

# Training VAR model
VARModel = sm.tsa.VAR(y)
VARModelFit = VARModel.fit(maxlags=12)

# Printing VAR summary
print(VARModelFit.summary())

# Forecasting future values
forecast = VARModelFit.forecast(y=y.values[-12:], steps=5)

# Plotting impulse response function
IRF = VARModelFit.irf(10)
IRF.plot(
    orth=False,
    impulse="Data 1: Crude Oil",
    response="Unnamed: 2",
    figsize=(10, 6)
)
plt.show()

# Converting date columns for GARCH modelling
FTSE100["Date"] = pd.to_datetime(FTSE100["Date"], errors="coerce")
SP500["Date"] = pd.to_datetime(SP500["Date"], errors="coerce")

# Dropping missing values again
FTSE100.dropna(inplace=True)
SP500.dropna(inplace=True)
EnergyPrices.dropna(inplace=True)

# Defining price column names
FTSEPrice = "Price"
SP500Price = "Price"
OilPrice = "Data 1: Crude Oil"

# Converting crude oil price column to numeric
EnergyPrices["Data 1: Crude Oil"] = pd.to_numeric(EnergyPrices["Data 1: Crude Oil"], errors="coerce")

# Calculating log returns
FTSEReturns = np.log(FTSE100[FTSEPrice].pct_change() + 1).dropna()
SP500Returns = np.log(SP500[SP500Price].pct_change() + 1).dropna()
OilReturns = np.log(EnergyPrices[OilPrice].pct_change() + 1).dropna()

# Training GARCH models
FTSEArchModel = arch_model(FTSEReturns, vol="GARCH", p=1, q=1)
FTSEModelFit = FTSEArchModel.fit(disp="normal")

SP500ArchModel = arch_model(SP500Returns, vol="GARCH", p=1, q=1)
SP500ModelFit = SP500ArchModel.fit(disp="normal")

OilArchModel = arch_model(OilReturns, vol="GARCH", p=1, q=1)
OilModelFit = OilArchModel.fit(disp="normal")

# Printing model summaries
print("FTSE GARCH Model Summary:")
print(FTSEModelFit.summary())

print("\nSP500 GARCH Model Summary:")
print(SP500ModelFit.summary())

print("\nOil GARCH Model Summary:")
print(OilModelFit.summary())

# Plotting conditional volatility for FTSE
plt.plot(FTSEModelFit.conditional_volatility)
plt.xlabel("Time Period")
plt.ylabel("Conditional Volatility")
plt.title("FTSE Returns - GARCH Model - Conditional Volatility")
plt.show()

# Plotting conditional volatility for SP500
plt.plot(SP500ModelFit.conditional_volatility)
plt.xlabel("Time Period")
plt.ylabel("Conditional Volatility")
plt.title("SP500 Returns - GARCH Model - Conditional Volatility")
plt.show()

# Plotting conditional volatility for Oil
plt.plot(OilModelFit.conditional_volatility)
plt.xlabel("Time Period")
plt.ylabel("Conditional Volatility")
plt.title("Oil Returns - GARCH Model - Conditional Volatility")
plt.show()
