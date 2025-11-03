# svix_replication
Tools for replicating the single-term SVIX from Martin (2017).

## Prerequisites
- Python 3.8+  
- (Optional but recommended) [`virtualenv`](https://docs.python.org/3/library/venv.html)

## Setup
1. **Create & activate** a virtual environment  
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # Linux/MacOS
   .\.venv\Scripts\activate  # Windows
   
2. **Install** packages
    pip install -e .

3. **Configure WRDS credentials** (if using WRDS data, will be prompted automatically, if not done manually here)
    python -c "import wrds; wrds.Connection()"

4. **Set** needed configurations in main.py if needed

5. **Run** the main script
    # For standard index SVIX calculations
    python main.py

    # Stock SVIX calculations
    python main_stock.py

    # Investment and Crash probability scripts can be found in the src/ code

## Data Sources
# Required Data Files (data/source/)
# All links were accessed last on the Sep 14 2025

**cay_current.csv** - 
- Consumption-wealth ratio data from [Lettau & Ludvigson]
- Obtained from: https://sites.google.com/view/martinlettau/data

**crash_martin.csv**
- Martin (2017) crash probability benchmark results
- Obtained from: https://personal.lse.ac.uk/martiniw/

**lower_bound_martin.csv**
- Martin (2017) lower bound benchmark results
- Obtained from: https://personal.lse.ac.uk/martiniw/

**martin_results_all.csv**
- Complete Martin (2017) replication dataset
- Obtained from: https://personal.lse.ac.uk/martiniw/

**yield_curves.csv**
- US Treasury yield curve data
- Obtained from: https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve&field_tdr_date_value=2025

**cboe_vix.csv**
- CBOE VIX index data for comparison
- Obtained from: https://www.cboe.com/tradable_products/vix/vix_historical_data/

**SVIX_replication_data.Rdata**
- Stock SVIX data from Martin & Wagner 2019
- Obtained from: https://onlinelibrary.wiley.com/action/downloadSupplement?doi=10.1111%2Fjofi.12778&file=jofi12778-sup-0002-code.zip

## Key Scripts
**main.py**
- Main SVIX calculation pipeline

**erp_puzzle.py**
- Hansen-Jagannathan bound analysis

**main_stock.py**
- Individual stock variance calculations

**src/svix_replication/crash/crash_main.py**
- Crash probability analysis

**src/svix_replication/investment/investment_main.py**
- Investment strategy backtesting



