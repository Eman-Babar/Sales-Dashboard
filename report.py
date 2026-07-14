import os
from datetime import datetime
from fpdf import FPDF
import pandas as pd

# =====================================================
# REPORT.PY — Professional PDF Report Generator
# =====================================================

REPORTS_DIR = "reports"
os.makedirs(REPORTS_DIR, exist_ok=True)

# ── Colors ──
PURPLE     = (99,  102, 241)
DARK       = (30,  27,  75)
LIGHT_GRAY = (248, 250, 252)
MID_GRAY   = (100, 116, 139)
WHITE      = (255, 255, 255)
GREEN      = (34,  197, 94)
RED        = (239, 68,  68)


class SalesReport(FPDF):

    def __init__(self, df: pd.DataFrame):
        super().__init__()
        self.df        = df.copy()
        self.generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.set_auto_page_break(auto=True, margin=15)

    # ── Header on every page ──
    def header(self):
        self.set_fill_color(*DARK)
        self.rect(0, 0, 210, 18, "F")
        self.set_font("Arial", "B", 11)
        self.set_text_color(*WHITE)
        self.set_y(4)
        self.cell(0, 10, "Sales Data Science Dashboard - Report", align="C")
        self.set_text_color(0, 0, 0)
        self.ln(14)

    # ── Footer on every page ──
    def footer(self):
        self.set_y(-13)
        self.set_font("Arial", "I", 8)
        self.set_text_color(*MID_GRAY)
        self.cell(0, 10,
                  f"Generated: {self.generated}  |  Page {self.page_no()}",
                  align="C")
        self.set_text_color(0, 0, 0)

    # ── Section heading ──
    def section_title(self, title: str):
        self.ln(4)
        self.set_fill_color(*PURPLE)
        self.set_text_color(*WHITE)
        self.set_font("Arial", "B", 12)
        self.cell(0, 9, f"  {title}", ln=True, fill=True)
        self.set_text_color(0, 0, 0)
        self.ln(3)

    # ── KPI metric box ──
    def kpi_box(self, label: str, value: str, x: float, y: float, w=45, h=20):
        self.set_xy(x, y)
        self.set_fill_color(*LIGHT_GRAY)
        self.rect(x, y, w, h, "F")
        self.set_font("Arial", "B", 11)
        self.set_text_color(*PURPLE)
        self.set_xy(x, y + 2)
        self.cell(w, 7, value, align="C")
        self.set_font("Arial", "", 8)
        self.set_text_color(*MID_GRAY)
        self.set_xy(x, y + 10)
        self.cell(w, 5, label, align="C")
        self.set_text_color(0, 0, 0)

    # ── Table header row ──
    def table_header(self, cols: list, widths: list):
        self.set_fill_color(*DARK)
        self.set_text_color(*WHITE)
        self.set_font("Arial", "B", 9)
        for col, w in zip(cols, widths):
            self.cell(w, 8, col, border=0, fill=True, align="C")
        self.ln()
        self.set_text_color(0, 0, 0)

    # ── Table data row ──
    def table_row(self, values: list, widths: list, fill: bool = False):
        self.set_fill_color(*LIGHT_GRAY)
        self.set_font("Arial", "", 8)
        for val, w in zip(values, widths):
            self.cell(w, 7, str(val), border=0, fill=fill, align="C")
        self.ln()


# ─────────────────────────────────────────────
# PAGE 1 — Executive Summary
# ─────────────────────────────────────────────
def _page_summary(pdf: SalesReport):
    df = pdf.df

    pdf.section_title("Executive Summary")

    # KPI boxes — row 1
    total_rev  = df["Revenue"].sum()
    total_ord  = len(df)
    avg_order  = df["Revenue"].mean()
    max_order  = df["Revenue"].max()

    y = pdf.get_y()
    pdf.kpi_box("Total Revenue",   f"PKR {total_rev:,.0f}", 10,  y, 88, 22)
    pdf.kpi_box("Total Orders",    str(total_ord),          102, y, 44, 22)
    pdf.kpi_box("Avg Order Value", f"PKR {avg_order:,.0f}", 150, y, 50, 22)
    pdf.ln(28)

    # KPI boxes — row 2
    best_prod = df.groupby("Product_Name")["Revenue"].sum().idxmax()
    best_cat  = df.groupby("Category")["Revenue"].sum().idxmax()
    uniq_prod = df["Product_Name"].nunique()

    y = pdf.get_y()
    pdf.kpi_box("Best Product",   best_prod[:18],  10,  y, 88, 22)
    pdf.kpi_box("Best Category",  best_cat[:18],   102, y, 44, 22)
    pdf.kpi_box("Unique Products",str(uniq_prod),  150, y, 50, 22)
    pdf.ln(30)

    # Date range
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    d_min = df["Date"].min().strftime("%Y-%m-%d")
    d_max = df["Date"].max().strftime("%Y-%m-%d")
    pdf.set_font("Arial", "", 10)
    pdf.set_text_color(*MID_GRAY)
    pdf.cell(0, 8, f"Data Range: {d_min}  to  {d_max}  |  "
                   f"Report generated: {pdf.generated}", ln=True, align="C")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)


# ─────────────────────────────────────────────
# PAGE 2 — Category Analysis
# ─────────────────────────────────────────────
def _page_category(pdf: SalesReport):
    df = pdf.df
    pdf.section_title("Category Analysis")

    cat_df = df.groupby("Category").agg(
        Orders  = ("Order_ID",     "count"),
        Revenue = ("Revenue",      "sum"),
        Avg_Rev = ("Revenue",      "mean"),
        Qty     = ("Quantity",     "sum"),
        Products= ("Product_Name", "nunique"),
    ).reset_index().sort_values("Revenue", ascending=False)

    cat_df["Share_%"] = (cat_df["Revenue"] / cat_df["Revenue"].sum() * 100).round(1)

    cols   = ["Category","Orders","Total Revenue","Avg Revenue","Total Qty","Products","Share %"]
    widths = [40, 22, 36, 32, 24, 24, 22]
    pdf.table_header(cols, widths)

    for i, (_, row) in enumerate(cat_df.iterrows()):
        pdf.table_row([
            row["Category"],
            int(row["Orders"]),
            f"PKR {row['Revenue']:,.0f}",
            f"PKR {row['Avg_Rev']:,.0f}",
            int(row["Qty"]),
            int(row["Products"]),
            f"{row['Share_%']}%",
        ], widths, fill=(i % 2 == 0))

    pdf.ln(6)

    # Revenue share bar (text-based)
    pdf.section_title("Revenue Share - Visual")
    pdf.set_font("Arial", "", 9)
    bar_w = 150
    for _, row in cat_df.iterrows():
        pct      = row["Share_%"]
        filled   = int(bar_w * pct / 100)
        label    = f"{row['Category']:<18}  {pct:>5.1f}%"
        pdf.set_text_color(*DARK)
        pdf.cell(55, 7, label)
        pdf.set_fill_color(*PURPLE)
        pdf.cell(filled, 5, "", fill=True)
        pdf.set_fill_color(220, 220, 220)
        pdf.cell(bar_w - filled, 5, "", fill=True)
        pdf.ln(7)
    pdf.set_text_color(0, 0, 0)


# ─────────────────────────────────────────────
# PAGE 3 — Top Products
# ─────────────────────────────────────────────
def _page_products(pdf: SalesReport):
    df = pdf.df
    pdf.section_title("Product Performance")

    prod_df = df.groupby("Product_Name").agg(
        Category= ("Category",  "first"),
        Orders  = ("Order_ID",  "count"),
        Revenue = ("Revenue",   "sum"),
        Avg_Price=("Price",     "mean"),
        Total_Qty=("Quantity",  "sum"),
    ).reset_index().sort_values("Revenue", ascending=False).head(15)

    prod_df["Rank"] = range(1, len(prod_df) + 1)

    cols   = ["#","Product","Category","Orders","Revenue","Avg Price","Total Qty"]
    widths = [10, 50, 32, 20, 36, 28, 24]
    pdf.table_header(cols, widths)

    for i, (_, row) in enumerate(prod_df.iterrows()):
        pdf.table_row([
            int(row["Rank"]),
            row["Product_Name"][:22],
            row["Category"],
            int(row["Orders"]),
            f"PKR {row['Revenue']:,.0f}",
            f"PKR {row['Avg_Price']:,.0f}",
            int(row["Total_Qty"]),
        ], widths, fill=(i % 2 == 0))

    pdf.ln(8)

    # Descriptive stats
    pdf.section_title("Revenue Descriptive Statistics")
    stats = df["Revenue"].describe()
    stat_data = [
        ("Count",   int(stats["count"])),
        ("Mean",    f"PKR {stats['mean']:,.2f}"),
        ("Std Dev", f"PKR {stats['std']:,.2f}"),
        ("Min",     f"PKR {stats['min']:,.2f}"),
        ("25%",     f"PKR {stats['25%']:,.2f}"),
        ("Median",  f"PKR {stats['50%']:,.2f}"),
        ("75%",     f"PKR {stats['75%']:,.2f}"),
        ("Max",     f"PKR {stats['max']:,.2f}"),
    ]
    pdf.set_font("Arial", "", 9)
    for label, val in stat_data:
        pdf.set_fill_color(*LIGHT_GRAY)
        pdf.cell(60, 7, f"  {label}", fill=True)
        pdf.cell(60, 7, str(val))
        pdf.ln()


# ─────────────────────────────────────────────
# PAGE 4 — Recent Transactions
# ─────────────────────────────────────────────
def _page_transactions(pdf: SalesReport):
    df = pdf.df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values("Date", ascending=False).head(20)

    pdf.section_title("Recent 20 Transactions")

    cols   = ["Order ID","Product","Category","Qty","Price","Revenue","Date"]
    widths = [18, 48, 30, 14, 24, 28, 28]
    pdf.table_header(cols, widths)

    for i, (_, row) in enumerate(df.iterrows()):
        date_str = pd.to_datetime(row["Date"]).strftime("%Y-%m-%d") \
                   if pd.notna(row["Date"]) else "—"
        pdf.table_row([
            int(row["Order_ID"]),
            str(row["Product_Name"])[:22],
            row["Category"],
            int(row["Quantity"]),
            f"PKR {row['Price']:,.0f}",
            f"PKR {row['Revenue']:,.0f}",
            date_str,
        ], widths, fill=(i % 2 == 0))


# ─────────────────────────────────────────────
# MAIN — generate_report()
# ─────────────────────────────────────────────
def generate_report(df: pd.DataFrame) -> str:
    """
    Generate a professional PDF report.
    Returns: file path of saved PDF
    """
    if df.empty:
        raise ValueError("DataFrame is empty - report can't be generated")

    pdf = SalesReport(df)

    # Page 1 — Summary
    pdf.add_page()
    _page_summary(pdf)

    # Page 2 — Category
    pdf.add_page()
    _page_category(pdf)

    # Page 3 — Products + Stats
    pdf.add_page()
    _page_products(pdf)

    # Page 4 — Recent Transactions
    pdf.add_page()
    _page_transactions(pdf)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path      = os.path.join(REPORTS_DIR, f"sales_report_{timestamp}.pdf")
    pdf.output(path)
    return path