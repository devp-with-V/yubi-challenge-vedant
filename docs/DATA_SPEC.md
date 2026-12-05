# Data Specification

Synthetic rows include identifiers, categorical credit/liquidity fields, coupon and maturity features, observed (possibly missing/stale) price, true spread in basis points, and true price. Price is produced by discounted cash flows against Nelson–Siegel zero rates.

`data/raw/Illiquid_Scrips05Dec2026.csv`, if supplied, is BSE **equity** data from one session—not bond truth. Its safe aggregate summary (zero-turnover/zero-change shares and price/turnover quantiles) can tune synthetic liquidity/staleness. Raw values are never committed.

