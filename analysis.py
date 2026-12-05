"""
Online Retail — Customer Concentration & RFM Segmentation
=========================================================
A reproducible analysis of the UCI "Online Retail" dataset (a UK-based
online retailer, 2010-12-01 to 2011-12-09).

Research question
-----------------
How concentrated is revenue across customers, and can RFM segmentation
turn that concentration into an actionable retention priority?

Usage
-----
    python analysis.py                  # downloads nothing, expects data/Online Retail.xlsx
    python download_data.py             # fetch the dataset from UCI first

Outputs
-------
    figures/monthly_revenue.png
    figures/customer_pareto.png
    figures/rfm_segments.png
    figures/country_revenue.png
    outputs/rfm_segments.csv            # aggregated per segment (publishable)
    outputs/key_metrics.json            # every number quoted in the README

Author: Chung Wan Kei (Viki) — MSc Data Science, University of Macau
Dataset: Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning
         Repository. https://doi.org/10.24432/C5BW33 — CC BY 4.0
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_XLSX = ROOT / "data" / "Online Retail.xlsx"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"
FIG_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

# Small, deliberate palette (colour-blind friendly)
C_SALES = "#2f6fb5"
C_RETURN = "#c0504d"
C_ACCENT = "#e0a13c"
C_MUTED = "#9aa5b1"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
    }
)

metrics: dict[str, object] = {}


def log(section: str, **values: object) -> None:
    metrics[section] = values
    print(f"\n=== {section} ===")
    for k, v in values.items():
        print(f"  {k:38s} {v}")


# --------------------------------------------------------------------------
# 1. Load
# --------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    if not DATA_XLSX.exists():
        raise SystemExit(
            f"Dataset not found at {DATA_XLSX}.\n"
            "Run `python download_data.py` first (needs internet access)."
        )
    df = pd.read_excel(DATA_XLSX, dtype={"InvoiceNo": str, "StockCode": str})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


# --------------------------------------------------------------------------
# 2. Data quality audit  (reported, not silently dropped)
# --------------------------------------------------------------------------
def audit(df: pd.DataFrame) -> dict[str, pd.Series]:
    is_cancel = df["InvoiceNo"].str.upper().str.startswith("C")
    no_customer = df["CustomerID"].isna()
    bad_qty = df["Quantity"] <= 0
    bad_price = df["UnitPrice"] <= 0

    log(
        "audit",
        rows_total=int(len(df)),
        date_min=str(df["InvoiceDate"].min().date()),
        date_max=str(df["InvoiceDate"].max().date()),
        unique_invoices=int(df["InvoiceNo"].nunique()),
        unique_stockcodes=int(df["StockCode"].nunique()),
        unique_customers_with_id=int(df["CustomerID"].nunique()),
        unique_countries=int(df["Country"].nunique()),
        rows_missing_customerid=int(no_customer.sum()),
        pct_rows_missing_customerid=round(100 * no_customer.mean(), 2),
        cancelled_invoices=int(df.loc[is_cancel, "InvoiceNo"].nunique()),
        cancelled_rows=int(is_cancel.sum()),
        rows_nonpositive_quantity=int(bad_qty.sum()),
        rows_nonpositive_unitprice=int(bad_price.sum()),
        duplicated_rows=int(df.duplicated().sum()),
    )
    return {"is_cancel": is_cancel, "no_customer": no_customer}


# --------------------------------------------------------------------------
# 3. Build the analysis tables
# --------------------------------------------------------------------------
def build_tables(df: pd.DataFrame, flags: dict[str, pd.Series]):
    work = df.assign(
        IsCancelled=flags["is_cancel"],
        Month=df["InvoiceDate"].dt.to_period("M"),
        Revenue=lambda d: d["Quantity"] * d["UnitPrice"],
    )

    # (a) monthly view keeps cancellations so we can show returns
    monthly_sales = (
        work.loc[~work["IsCancelled"]].groupby("Month")["Revenue"].sum().sort_index()
    )
    monthly_returns = (
        work.loc[work["IsCancelled"]].groupby("Month")["Revenue"].sum().sort_index()
    )

    # (b) clean completed-sales view for the customer analysis
    clean = work.loc[
        (~work["IsCancelled"])
        & (work["Quantity"] > 0)
        & (work["UnitPrice"] > 0)
    ].copy()

    log(
        "revenue",
        revenue_clean_completed=round(float(clean["Revenue"].sum()), 2),
        revenue_cancelled_returns=round(float(monthly_returns.sum()), 2),
        revenue_of_rows_missing_customerid=round(
            float(clean.loc[clean["CustomerID"].isna(), "Revenue"].sum()), 2
        ),
        pct_revenue_attributable_to_known_customers=round(
            100
            * float(clean.loc[clean["CustomerID"].notna(), "Revenue"].sum())
            / float(clean["Revenue"].sum()),
            2,
        ),
        invoices_clean=int(clean["InvoiceNo"].nunique()),
    )
    return work, clean, monthly_sales, monthly_returns


def build_rfm(clean: pd.DataFrame) -> pd.DataFrame:
    tx = clean.dropna(subset=["CustomerID"]).copy()
    tx["CustomerID"] = tx["CustomerID"].astype(int)

    snapshot = tx["InvoiceDate"].max().normalize() + pd.Timedelta("1D")
    rfm = (
        tx.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda s: (snapshot - s.max().normalize()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
            FirstPurchase=("InvoiceDate", "min"),
            Country=("Country", lambda s: s.mode().iat[0]),
        )
        .reset_index()
    )

    # Quintile scores on RANKED values: Recency and Frequency are integers with
    # many ties, so ranking first guarantees five distinct bin edges.
    rfm["R"] = pd.qcut(
        rfm["Recency"].rank(method="first", ascending=False), 5, labels=[1, 2, 3, 4, 5]
    ).astype(int)  # smaller recency -> higher rank -> score 5
    rfm["F"] = pd.qcut(
        rfm["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]
    ).astype(int)
    rfm["M"] = pd.qcut(
        rfm["Monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]
    ).astype(int)

    def segment(row) -> str:
        if row["R"] >= 4 and row["F"] >= 4 and row["M"] >= 4:
            return "Champions"
        if row["F"] >= 4 and row["R"] >= 3:
            return "Loyal"
        if row["R"] <= 2 and row["M"] >= 3:
            return "At risk"
        if row["R"] <= 2 and row["M"] <= 2:
            return "Hibernating"
        return "Promising / needs attention"

    rfm["Segment"] = rfm.apply(segment, axis=1)
    return rfm


def segment_table(rfm: pd.DataFrame) -> pd.DataFrame:
    order = ["Champions", "Loyal", "Promising / needs attention", "At risk", "Hibernating"]
    seg = (
        rfm.groupby("Segment")
        .agg(
            Customers=("CustomerID", "nunique"),
            Revenue=("Monetary", "sum"),
            MedianRecencyDays=("Recency", "median"),
            MedianOrders=("Frequency", "median"),
        )
        .reindex(order)
    )
    seg["Customers"] = seg["Customers"].fillna(0).astype(int)
    seg["Revenue"] = seg["Revenue"].fillna(0.0)
    seg["MedianRecencyDays"] = seg["MedianRecencyDays"].fillna(0).astype(int)
    seg["MedianOrders"] = seg["MedianOrders"].fillna(0).astype(int)
    seg["PctCustomers"] = (100 * seg["Customers"] / seg["Customers"].sum()).round(1)
    seg["PctRevenue"] = (100 * seg["Revenue"] / seg["Revenue"].sum()).round(1)
    seg["RevenuePerCustomer"] = np.where(
        seg["Customers"] > 0, (seg["Revenue"] / seg["Customers"].replace(0, np.nan)).round(0), 0
    )
    return seg.reset_index()


# --------------------------------------------------------------------------
# 4. Figures
# --------------------------------------------------------------------------
def fig_monthly(monthly_sales: pd.Series, monthly_returns: pd.Series) -> None:
    idx = monthly_sales.index.union(monthly_returns.index).sort_values()
    sales = monthly_sales.reindex(idx).fillna(0.0)
    rets = monthly_returns.reindex(idx).fillna(0.0)
    labels = [str(p) for p in idx]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(idx))
    ax.bar(x, sales / 1000, color=C_SALES, width=0.62, label="Completed sales")
    ax.bar(x - 0.0, -rets / 1000, color=C_RETURN, width=0.62, label="Cancellations (returns)")

    peak = int(np.argmax(sales.values))
    ax.annotate(
        f"Peak: {labels[peak]}\n{sales.iloc[peak] / 1000:,.0f}k",
        xy=(peak, sales.iloc[peak] / 1000),
        xytext=(peak - 3.4, sales.iloc[peak] / 1000 * 0.92),
        arrowprops=dict(arrowstyle="->", color=C_MUTED, lw=0.9),
        fontsize=9,
        color="#333333",
    )
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("Revenue (thousand GBP)")
    ax.set_title("Monthly revenue and cancellations, Dec 2010 – Dec 2011")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(FIG_DIR / "monthly_revenue.png")
    plt.close(fig)


def fig_pareto(clean: pd.DataFrame) -> dict[str, float]:
    rev = clean.dropna(subset=["CustomerID"]).groupby("CustomerID")["Revenue"].sum()
    rev = rev.sort_values(ascending=False)
    cum = rev.cumsum() / rev.sum()
    n = len(rev)

    curve = np.concatenate([[0.0], np.arange(1, n + 1) / n])
    cum_curve = np.concatenate([[0.0], cum.to_numpy()])

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot(curve * 100, cum_curve * 100, color=C_SALES, lw=2)
    ax.plot([0, 100], [0, 100], color=C_MUTED, lw=1, ls="--", label="Perfect equality")

    out = {}
    for share in (0.10, 0.20, 0.30):
        k = int(round(n * share))
        v = float(cum.iloc[k - 1] * 100)
        out[f"top_{int(share * 100)}pct_customers_revenue_share"] = round(v, 1)
        ax.plot([share * 100], [v], "o", color=C_ACCENT, ms=6)
        ax.annotate(
            f"top {int(share * 100)}% → {v:.0f}%",
            xy=(share * 100, v),
            xytext=(share * 100 + 6, v - 11),
            fontsize=9,
            arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.8),
        )

    ax.set_xlabel("Customers, ranked by spend (%)")
    ax.set_ylabel("Cumulative revenue (%)")
    ax.set_title(f"Revenue concentration across {n:,} customers")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 101)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.savefig(FIG_DIR / "customer_pareto.png")
    plt.close(fig)
    out["customers_total"] = int(n)
    return out


def fig_segments(seg: pd.DataFrame) -> None:
    y = np.arange(len(seg))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)

    axes[0].barh(y, seg["PctCustomers"], color=C_MUTED, height=0.6)
    axes[0].set_title("Share of customers (%)")
    axes[0].set_xlim(0, max(seg["PctCustomers"]) * 1.25)
    for yy, v in zip(y, seg["PctCustomers"]):
        axes[0].text(v + 0.6, yy, f"{v:.1f}%", va="center", fontsize=9)

    axes[1].barh(y, seg["PctRevenue"], color=C_SALES, height=0.6)
    axes[1].set_title("Share of revenue (%)")
    axes[1].set_xlim(0, max(seg["PctRevenue"]) * 1.25)
    for yy, v in zip(y, seg["PctRevenue"]):
        axes[1].text(v + 0.6, yy, f"{v:.1f}%", va="center", fontsize=9)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(seg["Segment"], fontsize=9)
    axes[0].grid(axis="y", visible=False)
    axes[1].grid(axis="y", visible=False)
    fig.suptitle("RFM segments: who they are vs. what they are worth", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rfm_segments.png")
    plt.close(fig)


def fig_country(clean: pd.DataFrame) -> dict[str, float]:
    by_country = clean.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
    top = by_country.head(10).iloc[::-1]
    total = by_country.sum()
    uk_share = float(by_country.get("United Kingdom", 0.0) / total * 100)

    colors = [C_SALES if c == "United Kingdom" else C_MUTED for c in top.index]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.barh(np.arange(len(top)), top.values / 1000, color=colors, height=0.62)
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels(top.index, fontsize=9)
    ax.set_xlabel("Revenue (thousand GBP)")
    ax.set_title(f"Top 10 markets by revenue — United Kingdom = {uk_share:.1f}% of total")
    ax.grid(axis="y", visible=False)
    for bar, v in zip(bars, top.values / 1000):
        ax.text(v + total / 1000 * 0.004, bar.get_y() + bar.get_height() / 2,
                f"{v:,.0f}k", va="center", fontsize=8.5)
    ax.set_xlim(0, (top.values / 1000).max() * 1.16)
    fig.savefig(FIG_DIR / "country_revenue.png")
    plt.close(fig)
    return {
        "uk_revenue_share_pct": round(uk_share, 1),
        "top2_country": str(by_country.index[1]),
        "top2_country_share_pct": round(float(by_country.iloc[1] / total * 100), 1),
        "countries_with_revenue": int((by_country > 0).sum()),
    }


# --------------------------------------------------------------------------
# 5. Main
# --------------------------------------------------------------------------
def main() -> None:
    df = load_raw()
    flags = audit(df)
    work, clean, monthly_sales, monthly_returns = build_tables(df, flags)

    rfm = build_rfm(clean)
    seg = segment_table(rfm)

    fig_monthly(monthly_sales, monthly_returns)
    pareto = fig_pareto(clean)
    fig_segments(seg)
    country = fig_country(clean)

    log(
        "rfm",
        customers_scored=int(len(rfm)),
        median_recency_days=float(rfm["Recency"].median()),
        median_orders=float(rfm["Frequency"].median()),
        median_spend_gbp=round(float(rfm["Monetary"].median()), 2),
        mean_spend_gbp=round(float(rfm["Monetary"].mean()), 2),
        one_time_customers=int((rfm["Frequency"] == 1).sum()),
        pct_one_time_customers=round(100 * float((rfm["Frequency"] == 1).mean()), 1),
    )
    log("concentration", **pareto)
    log("geography", **country)
    log(
        "segments",
        **{
            f"{row.Segment} | customers": int(row.Customers)
            for row in seg.itertuples()
        },
        **{
            f"{row.Segment} | revenue %": float(row.PctRevenue)
            for row in seg.itertuples()
        },
    )

    seg.to_csv(OUT_DIR / "rfm_segments.csv", index=False)
    (OUT_DIR / "key_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n--- segment table ---")
    print(seg.to_string(index=False))
    print(f"\nFigures written to {FIG_DIR}")
    print(f"Metrics written to {OUT_DIR / 'key_metrics.json'}")


if __name__ == "__main__":
    main()
