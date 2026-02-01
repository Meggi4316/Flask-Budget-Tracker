import hashlib
from pathlib import Path
from datetime import datetime

from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # needed so matplotlib works without a GUI
import matplotlib.pyplot as plt

# tell Flask where templates and static are
app = Flask(__name__, template_folder="templates", static_folder="static")

# set up folders for data, transactions, and charts
BASE_DIR = Path(__file__).resolve().parent
DATA_DIRS = [
    BASE_DIR / "data",
    BASE_DIR / "static" / "transactions"
]
CHART_DIR = BASE_DIR / "static" / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)
for d in DATA_DIRS:
    d.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTS = {".csv"}

# uploaded files go into ./data
UPLOAD_DIR = BASE_DIR / "data"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ---------- Jinja filter for Australian dates ----------
@app.template_filter("au_date")
def au_date(value):
    """Format dates as DD/MM/YYYY so it shows Australian format."""
    try:
        return value.strftime("%d/%m/%Y")
    except Exception:
        try:
            dt = pd.to_datetime(value, errors="coerce")
            if pd.isna(dt):
                return ""
            return dt.strftime("%d/%m/%Y")
        except Exception:
            return str(value)


def list_csv_files():
    """Return all CSV file names from ./data and ./static/transactions."""
    files = []
    for d in DATA_DIRS:
        files.extend([p.name for p in d.glob("*.csv")])
    return sorted(set(files))


def _find_col(df: pd.DataFrame, options):
    """Try to find a column by name or partial match (useful for different bank CSVs)."""
    lower_map = {c.lower(): c for c in df.columns}
    for opt in options:
        if opt.lower() in lower_map:
            return lower_map[opt.lower()]
    for c in df.columns:
        cl = c.lower()
        if any(opt.lower() in cl for opt in options):
            return c
    return None


def load_transactions(filename: str) -> pd.DataFrame:
    """Load CSV and rename columns to: date, merchant, category, amount."""
    if not filename:
        raise FileNotFoundError("No file selected.")

    # search both data/ and static/transactions/
    for d in DATA_DIRS:
        file_path = (d / filename).resolve()
        if file_path.exists():
            break
    else:
        raise FileNotFoundError(f"File not found: {filename}")

    if file_path.suffix.lower() not in ALLOWED_EXTS:
        raise ValueError("Only .csv files are supported.")

    df = pd.read_csv(file_path)
    if df.empty:
        raise ValueError("CSV has no rows.")

    # try to find the correct columns, even if banks name them differently
    date_col   = _find_col(df, ["Date", "Transaction Date", "Posted", "Value Date"])
    desc_col   = _find_col(df, ["Description", "Details", "Merchant", "Narration", "Name", "Payee"])
    cat_col    = _find_col(df, ["Category", "Type", "Class", "Tag"])
    amount_col = _find_col(df, ["Amount", "Transaction Amount", "Value"])
    debit_col  = _find_col(df, ["Debit"])
    credit_col = _find_col(df, ["Credit"])

    # work out the "amount" column (sometimes banks split into debit/credit)
    if amount_col is None and (debit_col is not None or credit_col is not None):
        df["_debit"] = pd.to_numeric(df.get(debit_col, 0), errors="coerce").fillna(0.0)
        df["_credit"] = pd.to_numeric(df.get(credit_col, 0), errors="coerce").fillna(0.0)
        df["amount"] = df["_credit"] - df["_debit"]
    elif amount_col is not None:
        df["amount"] = pd.to_numeric(df[amount_col], errors="coerce")
    else:
        raise ValueError("No amount column found (expected Amount or Debit/Credit).")

    # parse dates into datetime objects
    if date_col is None:
        guess = [c for c in df.columns if "date" in c.lower()]
        date_col = guess[0] if guess else None
    if date_col is None:
        raise ValueError("No date column found.")
    df["date"] = pd.to_datetime(df[date_col], errors="coerce")

    # merchant and category fallbacks
    df["merchant"] = df[desc_col].astype(str).str.strip() if desc_col else "—"
    df["category"] = df[cat_col].astype(str).str.strip() if cat_col else "Uncategorised"
    df.loc[df["category"].eq(""), "category"] = "Uncategorised"

    # only keep the columns we need
    keep = ["date", "merchant", "category", "amount"]
    df = df[keep].dropna(subset=["date", "amount"]).copy()
    return df.sort_values("date")


def compute_summary(df: pd.DataFrame):
    """Calculate total income, expenses, net, and per-category spend."""
    income = df.loc[df["amount"] > 0, "amount"].sum()
    expenses = df.loc[df["amount"] < 0, "amount"].sum()  # negative
    net = income + expenses
    per_cat = (
        df.loc[df["amount"] < 0]
          .groupby("category")["amount"].sum()
          .abs()
          .sort_values(ascending=False)
    )
    return {
        "income": round(float(income), 2),
        "expenses": round(float(expenses), 2),
        "net": round(float(net), 2),
        "per_category": per_cat.to_dict()
    }


def apply_filters(df, category=None, start=None, end=None, search=None):
    """Filter by category, date range, or merchant search term."""
    out = df.copy()
    if category and category != "All":
        out = out[out["category"] == category]
    if start:
        out = out[out["date"] >= pd.to_datetime(start)]
    if end:
        out = out[out["date"] <= pd.to_datetime(end)]
    if search:
        s = search.lower()
        out = out[out["merchant"].str.lower().str.contains(s)]
    return out


def sort_df(df, sort="date", order="desc"):
    """Sort by column (date, amount, merchant, category)."""
    sort = (sort or "date").lower()
    order = (order or "desc").lower()
    valid = {"date", "amount", "merchant", "category"}
    if sort not in valid:
        sort = "date"
    ascending = (order == "asc")
    return df.sort_values(sort, ascending=ascending)


def save_category_chart(per_category: dict, key: str) -> str | None:
    """Save a bar chart of spending by category and return path for <img> tag."""
    if not per_category:
        return None
    labels = list(per_category.keys())
    values = list(per_category.values())

    plt.figure(figsize=(8, 4.5))
    plt.bar(labels, values)
    plt.ylabel("Amount spent")
    plt.title("Expenses by Category")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    # simpler: use timestamp in filename so browser doesn't cache old charts
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    fname = f"category_spend_{timestamp}.png"
    fpath = CHART_DIR / fname
    plt.savefig(fpath, dpi=150)
    plt.close()
    return url_for('static', filename=f'charts/{fname}')


def money(x: float) -> str:
    """Format numbers into $ currency strings."""
    return f"${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


# ---------- ROUTES ----------
@app.route("/", endpoint="home")
def home():
    files = list_csv_files()
    return render_template("index.html", files=files)


@app.route("/analysis", endpoint="analysis")
def analysis():
    """Main analysis page: load CSV, apply filters, show summary + charts."""
    files = list_csv_files()
    if not files:
        return render_template(
            "analysis.html",
            error="No CSV files found. Upload a file first.",
            files=[], filename="",
            cards={}, per_category={}, transactions=[],
            categories=["All"], chosen_category="All",
            start="", end="", search="", sort="date", order="desc",
            chart_url=None
        )

    filename = request.args.get("file") or files[0]
    try:
        df = load_transactions(filename)
    except Exception as e:
        return render_template(
            "analysis.html",
            error=str(e), files=files, filename=filename,
            cards={}, per_category={}, transactions=[],
            categories=["All"], chosen_category="All",
            start="", end="", search="", sort="date", order="desc",
            chart_url=None
        )

    category = request.args.get("category") or "All"
    start = request.args.get("start") or ""
    end = request.args.get("end") or ""
    search = request.args.get("search") or ""
    sort = request.args.get("sort") or "date"
    order = request.args.get("order") or "desc"

    categories = ["All"] + sorted(df["category"].dropna().unique().tolist())

    filtered = apply_filters(df, category, start, end, search)
    filtered = sort_df(filtered, sort, order)

    summary = compute_summary(filtered)

    cards = {
        "Total Income": money(summary["income"]),
        "Total Expenses": money(summary["expenses"]),
        "Net Position": money(summary["net"])
    }

    chart_url = save_category_chart(summary["per_category"], key=filename + start + end + search + category)

    return render_template(
        "analysis.html",
        error=None, files=files, filename=filename,
        cards=cards, per_category=summary["per_category"],
        transactions=filtered.to_dict(orient="records"),
        categories=categories, chosen_category=category,
        start=start, end=end, search=search,
        sort=sort, order=order,
        chart_url=chart_url
    )


@app.route("/upload", methods=["GET", "POST"], endpoint="upload_file")
def upload_file():
    """Upload route to save CSVs into the ./data folder."""
    if request.method == "POST":
        if "file" not in request.files:
            return "No file part", 400
        f = request.files["file"]
        if f.filename == "":
            return "No file selected", 400

        ext = Path(f.filename).suffix.lower()
        if ext not in ALLOWED_EXTS:
            return "Only CSV files are allowed", 400

        filename = secure_filename(f.filename)
        save_path = UPLOAD_DIR / filename
        f.save(save_path)

        return render_template("upload_success.html", filename=filename)

    return render_template("upload.html")


if __name__ == "__main__":
    app.run(debug=True)


