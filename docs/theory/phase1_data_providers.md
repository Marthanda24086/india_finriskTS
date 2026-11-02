# Teaching Note: Data Providers, Time-Safety, and Validation Architecture

## 1. Provider Pattern & Interface Segregation
Financial ML pipelines fail most often due to data ingestion instability (APIs change, tickers are delisted, column formats shift).
To isolate downstream feature engineering from upstream retrieval quirks, we introduce an abstract `DataProvider` interface:
```python
class DataProvider(ABC):
    @abstractmethod
    def fetch(self, ticker: str, start: str, end: str) -> pd.DataFrame: ...
    @abstractmethod
    def describe(self) -> dict[str, Any]: ...
```

Two initial implementations:
1. `YahooProvider`: Wraps `yfinance`. Fast and programmatic, but unofficial. Subject to rate limits and silent column shifts. Must be validated at runtime.
2. `CsvImportProvider`: Ingests clean CSVs exported from official NSE India sources.

## 2. Immutability & Provenance (Audit Trail)
In quantitative research, raw data must be treated as an immutable append-only ledger:
- When data is downloaded, it is hashed (SHA-256) and written to `data/raw/{ticker}_{start}_{end}.parquet`.
- An entry is recorded in `data/raw/manifest.json`:
  ```json
  {
    "ticker": "^NSEI",
    "sha256": "...",
    "source": "YahooProvider",
    "retrieved_at": "2026-11-02T15:00:00Z",
    "row_count": 4200
  }
  ```
- If an upstream provider alters past data (e.g. retroactive restatements or dividend adjustments), the SHA-256 hash alerts researchers immediately.

## 3. Time-Safety (Rule R4)
The cardinal rule of time-series ML is **no lookahead bias**:
- **Forecast Origin $t$**: The point in time at which a forecast is made. For Indian markets, the trading session closes at 15:30 IST. Any price, volume, or indicator calculated for day $t$ is strictly available only after 15:30 IST on day $t$.
- **Target Horizon $t+1 \dots t+h$**: The 5-day variance spans trading days $t+1, t+2, t+3, t+4, t+5$. Under no circumstance can information from $t+1$ enter features computed at origin $t$.
- **Calendar Alignment & Missing Data**:
  - Never forward-fill price returns! A forward-filled price creates an artificial $r_t = 0$ return, which falsely deflates estimated volatility.
  - Secondary index levels (like India VIX) can be forward-filled for up to 3 days to accommodate minor holiday discrepancies, but each forward-filled row is flagged with `is_stale = True`.
  - No back-filling is ever permitted.

## 4. The 9 Data Quality Checks
Before any data enters `data/interim/`, it passes through `DataValidator`:
1. Duplicate dates check.
2. Monotonic index check (dates must strictly increase).
3. Positive price check ($P > 0$).
4. OHLC consistency check ($\text{Low} \le \min(\text{Open}, \text{Close}) \le \max(\text{Open}, \text{Close}) \le \text{High}$).
5. Stale price runs ($\ge 3$ consecutive days with identical close).
6. Missing volume reporting (indices often have 0/NaN volume).
7. Calendar gaps ($> 4$ calendar days gap checked against trading calendar).
8. Extreme returns ($|r_t| > 0.15$ flagged for human inspection, never deleted).
9. Cross-instrument alignment check (mismatched dates across pairs).
