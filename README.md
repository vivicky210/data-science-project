# Online Retail — Customer Concentration & RFM Segmentation

**Chung Wan Kei (Viki)** · MSc in Data Science, University of Macau · CISC7204 Practice 09

---

## 1. The problem

A UK-based online giftware retailer has one year of transaction-level sales data
(Dec 2010 – Dec 2011) but no segmentation of its ~4,300 identified customers. The
business question this project answers is:

> **How concentrated is revenue across customers, and can RFM segmentation turn
> that concentration into an actionable retention priority?**

This matters commercially because retention budgets are finite. If a small slice of
the customer base carries most of the revenue, then a segmentation that identifies
*which* slice is decaying is worth more than a blanket discount campaign. The analysis
is deliberately descriptive and reproducible — it produces a decision-ready priority
list, not a predictive model.

**Sub-questions:**

1. How clean is the raw file, and how much of it can be attributed to a known customer?
2. What fraction of revenue comes from the top 10% / 20% / 30% of customers?
3. If customers are scored on Recency, Frequency and Monetary value, which segments
   carry the revenue — and which are quietly slipping away?

---

## 2. Dataset source and usage permissions

| | |
|---|---|
| **Name** | Online Retail |
| **Source** | UCI Machine Learning Repository — <https://doi.org/10.24432/C5BW33> |
| **Citation** | Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. |
| **Licence** | **CC BY 4.0** — free to share and adapt for any purpose, including commercially, **with attribution** |
| **Size** | 541,909 rows × 8 columns (23.7 MB as `.xlsx`) |
| **Period** | 2010-12-01 to 2011-12-09 |
| **Contents** | Invoice number, stock code, description, quantity, invoice timestamp, unit price, customer ID, country |

**Permissions note.** The dataset is published under CC BY 4.0, which permits
redistribution and derivative works provided the source is credited. This repository
therefore: (a) cites the DOI and author in this README, in `analysis.py`, and in the
portfolio page; (b) **does not commit the raw file** — `download_data.py` fetches it
from UCI instead, so the repository carries no redistributed copy; and (c) licenses
the *code* under MIT while explicitly excluding the dataset from that licence (see
`LICENSE`).

**Known caveats of the source data.** It is a single UK retailer over a single year,
so results describe one firm, not the retail sector. Rows with a missing `CustomerID`
(24.93%) cannot be tied to a customer at all. Non-positive quantities and prices
represent cancellations, returns, adjustments and accounting entries rather than sales.

---

## 3. Methods and tools used

**Tools.** Python 3.12 · pandas 2.2 · NumPy 1.26 · Matplotlib 3.11 · openpyxl
(exact pins in [`requirements.txt`](requirements.txt)). Plain scripts rather than a
notebook, so the pipeline is inspectable and re-runnable end to end.

**Pipeline** (all in [`analysis.py`](analysis.py)):

1. **Load with intent.** `InvoiceNo` and `StockCode` are read as strings — both are
   identifiers where leading zeros and the `C` cancellation prefix carry meaning.
2. **Audit before cleaning.** The script *reports* every quality problem (missing IDs,
   cancellations, non-positive quantity/price, duplicate rows) instead of silently
   dropping rows. Cleaning decisions are then explicit and auditable.
3. **Two views of the same data.**
   - *Monthly view* — keeps cancellations so returns can be plotted as a real cost.
   - *Clean completed-sales view* — excludes cancellations, and requires
     `Quantity > 0` **and** `UnitPrice > 0`. **19,960 invoices / £10,666,685.**
4. **Concentration curve.** Customers are ranked by total spend, and cumulative
   revenue share is plotted against cumulative customer share, with a perfect-equality
   diagonal as reference. Top-10/20/30% shares are read off the curve.
5. **RFM segmentation.** For each customer: recency = days from their last invoice to
   the snapshot date (day after the final transaction); frequency = distinct invoices;
   monetary = total spend. Each dimension is cut into **quintiles** and scored 1–5.
   Scores are assigned on **ranked** values (`.rank(method="first")`) rather than raw
   values, because recency and frequency are integers with heavy ties and a naive
   `qcut` would fail on non-unique bin edges.
6. **Segment rules.** Customers are then labelled by an explicit, readable rule set —
   Champions (R≥4, F≥4, M≥4), Loyal (F≥4, R≥3), At risk (R≤2, M≥3), Hibernating
   (R≤2, M≤2), everything else Promising.
7. **Outputs.** Four figures plus `rfm_segments.csv` and
   `key_metrics.json`. **Every number quoted in this README is read from that
   JSON file** — nothing is typed in by hand.

---

## 4. Key findings and one limitation

### Finding 1 — Revenue is highly concentrated — but *less* extreme than the textbook 80/20 rule

![Revenue concentration across customers](customer_pareto.png)

Across 4,338 identified customers, the **top 10% alone generate 61.4%** of revenue,
the top 20% generate 74.6%, and the top 30% generate 82.8%. Measured against perfect
equality (where the top 10% would hold exactly 10%), the skew is severe: **the first
decile of customers carries 61.4% — nearly three times the 21.4% held by the next
three deciles combined.**

| Top share of customers | This dataset | Strict "80/20" Pareto (α≈1.16) | Perfect equality |
|---:|---:|---:|---:|
| 10% | **61.4%** | ~72.7% | 10% |
| 20% | **74.6%** | 80.0% | 20% |
| 30% | **82.8%** | ~84.6% | 30% |

The interesting result is that the real data is **milder than the rule of thumb**, not
worse. A textbook 80/20 distribution would put ~73% of revenue on the top decile; this
retailer puts 61.4% there. The practical reading: the "80/20 rule" is a serviceable
first guess for this business, but it is not a law — worth checking against the actual
curve before, say, sizing a VIP programme on the assumption that the top 20% carry 80%
of revenue. The 74.6% figure is what the plan should be built on.

### Finding 2 — RFM turns the curve into two very different problems

![RFM segments: customers vs. revenue](rfm_segments.png)

| Segment | Customers | % of customers | Revenue | % of revenue | Median days since last order | Median orders | Revenue / customer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Champions | 947 | 21.8% | £5,747,087 | 64.5% | 11 | 7 | £6,069 |
| Loyal | 504 | 11.6% | £938,969 | 10.5% | 39 | 4 | £1,863 |
| Promising / needs attention | 1,152 | 26.6% | £878,029 | 9.9% | 31 | 2 | £762 |
| **At risk** | **709** | **16.3%** | **£1,095,390** | **12.3%** | **130** | 2 | £1,545 |
| Hibernating | 1,026 | 23.7% | £251,933 | 2.8% | 219 | 1 | £246 |

**The headline.** The **709 "At risk" customers are worth more in aggregate
(£1.10M, 12.3% of revenue) than the entire 504-customer "Loyal" segment (£0.94M,
10.5%)** — despite having ordered half as often and not having purchased for a median
of 130 days. Per head the Loyal customer is still the more valuable one (£1,863 vs
£1,545); the At-risk tier is larger in total because there are 40% more people in it.
That distinction is exactly why the read-out is aggregate *and* per-customer.

So the concentration found in Finding 1 hides two separate actions: **protect the 947
Champions** (64.5% of revenue, median 11 days since last order) and **win back the 709
At-risk customers**, whose £1.10M is already decaying. The 1,026 Hibernating customers
are 23.7% of the base but just 2.8% of revenue — the lowest-value place to spend
retention budget.

### Finding 3 — A long tail of one-time buyers, and a single-market business

![Top 10 markets by revenue](country_revenue.png)

- **1,493 customers (34.4%) placed exactly one order.** Median lifetime orders is 2 and
  median spend is £674.49 against a mean of £2,054.27 — a mean/median ratio above 3,
  the same skew seen in the Pareto curve.
- **The United Kingdom is 84.6% of revenue.** The next largest market, the Netherlands,
  is 2.7%; EIRE (£283k), Germany (£229k) and France (£210k) follow. Any geo-specific
  conclusion is really a conclusion about the UK.

### Finding 4 — Seasonality, with a trend and a genuine returns problem

![Monthly revenue and cancellations](monthly_revenue.png)

Revenue rises from £537k in April 2011 to a **peak of £1,509k in November 2011**,
with a clear lift from September onward — consistent with pre-Christmas ordering for a
giftware retailer. Cancellations are typically £40–90k per month but spike to
**£205k in December 2011**. **Caveat on the final bar:** the file ends on 2011-12-09,
so December is a 9-day partial month and its £643k is not comparable to the full
months. The elevated cancellation share in those 9 days, however, is worth a business
look — it points at post-Christmas-season returns rather than a data artefact.

### One limitation

**24.93% of rows (135,080) carry no `CustomerID`, and they account for £1,755,277 —
16.46% of clean revenue — that cannot be attributed to any customer.** RFM is therefore
computed on a base covering only **83.5%** of revenue, and every customer-level
percentage above is a statement about that identifiable base, not about the business as
a whole. If guest checkouts are systematically different — plausibly one-off, smaller,
or gift purchases — then concentration among identifiable customers is *overstated*,
and the At-risk figure of £1.10M is a floor rather than a total.

**What I would do about it:** report the unidentified revenue as a first-class
segment (as done here) rather than dropping it, and quantify the bias by comparing the
basket size and seasonality of identified versus unidentified transactions in a later
iteration.

*A second, smaller limitation: RFM quintiles are rank-relative within this single year
for this single retailer, so segment boundaries are not transferable — "Champions here"
is not "Champions at another firm".*

---

## 5. Instructions for running the analysis

**Requirements:** Python 3.10+ and internet access for the one-time data download.

```bash
# 1. Clone and enter the project
git clone https://github.com/vivicky210/data-science-project.git
cd data-science-project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset from UCI (~24 MB, not stored in this repo)
python download_data.py
#    -> data/Online Retail.xlsx

# 4. Run the analysis
python analysis.py
```

**Expected output** (~40 s on a laptop):

```
monthly_revenue.png      Monthly revenue and cancellations
customer_pareto.png      Revenue concentration curve
rfm_segments.png         RFM segment shares: customers vs. revenue
country_revenue.png      Top 10 markets by revenue
rfm_segments.csv         Segment-level table (publishable)
key_metrics.json         Every number quoted in this README
```

The script also prints the full audit, revenue, RFM, concentration, geography and
segment metrics to stdout, with no warnings.

**Repository layout**

```
data-science-project/
├── analysis.py            # the full pipeline: audit -> tables -> figures -> metrics
├── download_data.py       # fetches the dataset from UCI (not committed)
├── requirements.txt       # pinned dependencies
├── LICENSE                # MIT (code); dataset is CC BY 4.0, see README §2
├── .gitignore             # excludes data/, *.json, caches
├── *.png          # generated PNGs (committed — embedded in this README)
└── *.csv          # generated CSV carried in the repo; JSON is regenerable
```

**Reproducibility note.** `data/` and `key_metrics.json` are generated
artefacts and are git-ignored; the PNGs and `rfm_segments.csv` are committed
because this README and the portfolio page embed or quote them.

---

## Dataset citation

> Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository.
> <https://doi.org/10.24432/C5BW33> — licensed CC BY 4.0.
