# Data Quality & Validation Report

Generated from live data downloaded on 2026-11-02 20:47:07 UTC.

### Validation Report: NIFTY 50
- **Date Range**: 2008-01-01 to 2026-10-30
- **Total Rows**: 4619
- **Status**: PASSED

| Severity | Check | Description | Details |
|---|---|---|---|
| INFO | zero_or_missing_volume | Zero/missing volume present (normal for market indices) | zero_count: 1261, nan_count: 0 |
| WARNING | calendar_gaps | Found 1 calendar gaps larger than 5 days | max_gap_days: 6, gap_occurrences: 1 |
| WARNING | extreme_returns | Found 1 returns with absolute magnitude > 15% | extreme_count: 1, max_abs_return: 0.16334315490680712 |

---

### Validation Report: NIFTY Bank
- **Date Range**: 2008-01-01 to 2026-10-30
- **Total Rows**: 4634
- **Status**: PASSED

| Severity | Check | Description | Details |
|---|---|---|---|
| INFO | zero_or_missing_volume | Zero/missing volume present (normal for market indices) | zero_count: 2400, nan_count: 0 |
| WARNING | calendar_gaps | Found 1 calendar gaps larger than 5 days | max_gap_days: 6, gap_occurrences: 1 |
| WARNING | extreme_returns | Found 2 returns with absolute magnitude > 15% | extreme_count: 2, max_abs_return: 0.1831300075395312 |

---

### Validation Report: India VIX
- **Date Range**: 2008-03-03 to 2026-10-30
- **Total Rows**: 4572
- **Status**: PASSED

| Severity | Check | Description | Details |
|---|---|---|---|
| INFO | zero_or_missing_volume | Zero/missing volume present (normal for market indices) | zero_count: 4572, nan_count: 0 |
| WARNING | calendar_gaps | Found 1 calendar gaps larger than 5 days | max_gap_days: 6, gap_occurrences: 1 |
| WARNING | extreme_returns | Found 108 returns with absolute magnitude > 15% | extreme_count: 108, max_abs_return: 0.5045560342908677 |

---

