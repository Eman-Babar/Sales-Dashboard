import sqlite3
import pandas as pd
from datetime import datetime

# =====================================================
# DATABASE.PY — Realtime Sales Data Manager
# =====================================================

DB_PATH = "sales.db"

def get_conn():
    """Fresh connection on every call— thread-safe."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")  # concurrent reads safe
    return conn

# ── Table create on first run ──
def init_db():
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sales (
            Order_ID     INTEGER PRIMARY KEY AUTOINCREMENT,
            Product_Name TEXT    NOT NULL,
            Category     TEXT    NOT NULL,
            Quantity     INTEGER NOT NULL,
            Price        REAL    NOT NULL,
            Revenue      REAL    NOT NULL,
            Date         TEXT    NOT NULL,
            Created_At   TEXT    DEFAULT (datetime('now','localtime'))
        )
    """)
    conn.commit()
    conn.close()

init_db()


# ─────────────────────────────────────────────
# CREATE
# ─────────────────────────────────────────────
def add_sale(product, category, quantity, price, date):
    """Add single sale — revenue auto-calculate."""
    revenue = round(float(quantity) * float(price), 2)
    conn    = get_conn()
    conn.execute("""
        INSERT INTO sales (Product_Name, Category, Quantity, Price, Revenue, Date)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (str(product).strip().title(), str(category).strip(),
          int(quantity), float(price), revenue, str(date)))
    conn.commit()
    conn.close()
    return revenue


def bulk_insert(df: pd.DataFrame):
    """
    Bulk insert the cleaned DataFrame into the database from the CSV file.
    Ignore duplicate Order_IDs
    Returns: (inserted_count, skipped_count)
    """
    required = ["Product_Name","Category","Quantity","Price","Revenue","Date"]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    conn      = get_conn()
    inserted  = 0
    skipped   = 0

    for _, row in df.iterrows():
        try:
            conn.execute("""
                INSERT INTO sales (Product_Name, Category, Quantity, Price, Revenue, Date)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                str(row["Product_Name"]).strip().title(),
                str(row["Category"]).strip(),
                int(row["Quantity"]),
                float(row["Price"]),
                float(row["Revenue"]),
                str(row["Date"])[:10]
            ))
            inserted += 1
        except Exception:
            skipped += 1

    conn.commit()
    conn.close()
    return inserted, skipped


# ─────────────────────────────────────────────
# READ
# ─────────────────────────────────────────────
def get_sales() -> list:
    """Fetch all sales — oldest first."""
    conn = get_conn()
    cur  = conn.execute(
        "SELECT Order_ID, Product_Name, Category, Quantity, Price, Revenue, Date "
        "FROM sales ORDER BY Date ASC, Order_ID ASC"
    )
    rows = cur.fetchall()
    conn.close()
    return rows


def get_sales_df() -> pd.DataFrame:
    """Sales as DataFrame — date parsed."""
    cols = ["Order_ID","Product_Name","Category","Quantity","Price","Revenue","Date"]
    rows = get_sales()
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows, columns=cols)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def get_sales_by_category(category: str) -> pd.DataFrame:
    conn = get_conn()
    cur  = conn.execute(
        "SELECT * FROM sales WHERE Category=? ORDER BY Date ASC",
        (category,)
    )
    rows = cur.fetchall()
    conn.close()
    cols = ["Order_ID","Product_Name","Category","Quantity","Price","Revenue","Date","Created_At"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def get_sales_by_date_range(start: str, end: str) -> pd.DataFrame:
    conn = get_conn()
    cur  = conn.execute(
        "SELECT Order_ID, Product_Name, Category, Quantity, Price, Revenue, Date "
        "FROM sales WHERE Date BETWEEN ? AND ? ORDER BY Date ASC",
        (str(start), str(end))
    )
    rows = cur.fetchall()
    conn.close()
    cols = ["Order_ID","Product_Name","Category","Quantity","Price","Revenue","Date"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def search_sales(keyword: str) -> pd.DataFrame:
    conn    = get_conn()
    pattern = f"%{keyword}%"
    cur     = conn.execute(
        "SELECT Order_ID, Product_Name, Category, Quantity, Price, Revenue, Date "
        "FROM sales WHERE Product_Name LIKE ? OR Category LIKE ? ORDER BY Date DESC",
        (pattern, pattern)
    )
    rows = cur.fetchall()
    conn.close()
    cols = ["Order_ID","Product_Name","Category","Quantity","Price","Revenue","Date"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def get_summary_stats() -> dict:
    conn = get_conn()
    cur  = conn.execute("""
        SELECT
            COUNT(*)              AS total_orders,
            COALESCE(SUM(Revenue),0)  AS total_revenue,
            COALESCE(AVG(Revenue),0)  AS avg_revenue,
            COALESCE(MAX(Revenue),0)  AS max_revenue,
            COUNT(DISTINCT Product_Name) AS unique_products,
            COUNT(DISTINCT Category)     AS unique_categories,
            MIN(Date) AS first_sale,
            MAX(Date) AS last_sale
        FROM sales
    """)
    row = cur.fetchone()
    conn.close()
    if not row:
        return {}
    return {
        "total_orders"      : row[0],
        "total_revenue"     : round(row[1], 2),
        "avg_revenue"       : round(row[2], 2),
        "max_revenue"       : round(row[3], 2),
        "unique_products"   : row[4],
        "unique_categories" : row[5],
        "first_sale"        : row[6],
        "last_sale"         : row[7],
    }


# ─────────────────────────────────────────────
# UPDATE
# ─────────────────────────────────────────────
def update_sale(order_id: int, product: str, category: str,
                quantity: int, price: float, date: str):
    """Update existing sale — revenue will be recalculated."""
    revenue = round(float(quantity) * float(price), 2)
    conn    = get_conn()
    conn.execute("""
        UPDATE sales
        SET Product_Name=?, Category=?, Quantity=?, Price=?, Revenue=?, Date=?
        WHERE Order_ID=?
    """, (str(product).strip().title(), str(category).strip(),
          int(quantity), float(price), revenue, str(date), int(order_id)))
    conn.commit()
    conn.close()
    return revenue


# ─────────────────────────────────────────────
# DELETE
# ─────────────────────────────────────────────
def delete_sale(order_id: int):
    """Delete single sale by Order_ID."""
    conn = get_conn()
    conn.execute("DELETE FROM sales WHERE Order_ID=?", (int(order_id),))
    conn.commit()
    conn.close()


def delete_all_sales():
    """Delete all sales — database reset."""
    conn = get_conn()
    conn.execute("DELETE FROM sales")
    conn.execute("DELETE FROM sqlite_sequence WHERE name='sales'")
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────
def get_categories() -> list:
    conn = get_conn()
    cur  = conn.execute("SELECT DISTINCT Category FROM sales ORDER BY Category")
    cats = [r[0] for r in cur.fetchall()]
    conn.close()
    return cats


def get_products() -> list:
    conn = get_conn()
    cur  = conn.execute("SELECT DISTINCT Product_Name FROM sales ORDER BY Product_Name")
    prods = [r[0] for r in cur.fetchall()]
    conn.close()
    return prods


def record_count() -> int:
    conn  = get_conn()
    cur   = conn.execute("SELECT COUNT(*) FROM sales")
    count = cur.fetchone()[0]
    conn.close()
    return count