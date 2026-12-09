"""CSV Data Analyzer - Flask + Pandas backend with a custom HTML/JS interface.

Run with:  python app.py   then open http://127.0.0.1:5000
"""
import io
import json
import sqlite3

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request

from nl2sql import NLError, api_key_set, generate_sql

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload limit

# Single-user local app: the dataset lives in memory on the server.
STATE = {"name": None, "original": None, "df": None}


# ------------------------------------------------------------------ helpers
class UserError(Exception):
    """An error caused by the request, shown to the user as a message."""

    def __init__(self, message, **extra):
        super().__init__(message)
        self.extra = extra


@app.errorhandler(UserError)
def handle_user_error(err):
    return jsonify({"error": str(err), **err.extra}), 400


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "File is too large (limit 50 MB)."}), 413


def records(df: pd.DataFrame) -> list:
    """DataFrame -> list of dicts with NaN converted to null."""
    return json.loads(df.to_json(orient="records", date_format="iso"))


def current_df() -> pd.DataFrame:
    if STATE["df"] is None:
        raise UserError("Upload a CSV file first.")
    return STATE["df"]


def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    if not raw.strip():
        raise UserError("The file is empty.")
    for enc in ("utf-8", "latin-1"):
        try:
            # sep=None lets pandas detect commas, semicolons, tabs, etc.
            return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise UserError(f"Could not parse this CSV: {exc}")
    raise UserError("Could not decode the file (tried UTF-8 and Latin-1).")


def overview(df: pd.DataFrame) -> dict:
    n = len(df)
    missing = df.isna().sum()
    columns = []
    for col in df.columns:
        m = int(missing[col])
        columns.append(
            {
                "name": str(col),
                "dtype": str(df[col].dtype),
                "missing": m,
                "missing_pct": round(m / n * 100, 2) if n else 0,
                "unique": int(df[col].nunique(dropna=True)),
                "numeric": bool(pd.api.types.is_numeric_dtype(df[col])),
            }
        )
    try:
        desc = df.describe(include="all").T.reset_index()
        desc = desc.rename(columns={"index": "column"})
        order = ["column", "count", "unique", "top", "freq", "mean", "std", "min", "25%", "50%", "75%", "max"]
        desc = desc[[c for c in order if c in desc.columns]]
        describe = records(desc)
    except ValueError:
        describe = []
    return {
        "rows": n,
        "cols": df.shape[1],
        "missing_cells": int(missing.sum()),
        "duplicates": int(df.duplicated().sum()),
        "columns": columns,
        "describe": describe,
        "preview": records(df.head(20)),
        "column_names": [str(c) for c in df.columns],
    }


def apply_filters(df, search, filters, only_nulls):
    out = df
    if search:
        mask = (
            out.astype(str)
            .apply(lambda c: c.str.contains(search, case=False, regex=False, na=False))
            .any(axis=1)
        )
        out = out[mask]

    for f in filters or []:
        col, op, val = f.get("column"), f.get("op"), str(f.get("value", "")).strip()
        if col not in out.columns:
            continue
        s = out[col]
        if op == "is_null":
            out = out[s.isna()]
        elif op == "not_null":
            out = out[s.notna()]
        elif val == "":
            continue
        elif op in ("gt", "gte", "lt", "lte"):
            num = pd.to_numeric(val, errors="coerce")
            if pd.isna(num):
                raise UserError(f"'{val}' is not a number (column '{col}').")
            sn = pd.to_numeric(s, errors="coerce")
            cmp = {"gt": sn > num, "gte": sn >= num, "lt": sn < num, "lte": sn <= num}
            out = out[cmp[op]]
        elif op == "equals":
            out = out[s.notna() & (s.astype(str).str.lower() == val.lower())]
        elif op == "contains":
            out = out[s.astype(str).str.contains(val, case=False, regex=False, na=False) & s.notna()]
        else:
            raise UserError(f"Unknown filter type: {op}")

    if only_nulls:
        out = out[out.isna().any(axis=1)]
    return out


def filtered_from_request(body: dict) -> pd.DataFrame:
    df = current_df()
    out = apply_filters(df, body.get("search", ""), body.get("filters", []), body.get("only_nulls", False))
    sort_col = body.get("sort_col")
    if sort_col in out.columns:
        out = out.sort_values(sort_col, ascending=body.get("sort_dir") != "desc", na_position="last")
    return out


# ------------------------------------------------------------------ routes
@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.post("/api/upload")
def upload():
    file = request.files.get("file")
    if file is None or not file.filename:
        raise UserError("No file received.")
    df = read_csv_bytes(file.read())
    if df.shape[1] == 0:
        raise UserError("No columns found in this file.")
    STATE.update(name=file.filename, original=df, df=df.copy())
    return jsonify({"name": file.filename, "overview": overview(df)})


@app.get("/api/overview")
def get_overview():
    return jsonify({"name": STATE["name"], "overview": overview(current_df())})


@app.post("/api/reset")
def reset():
    current_df()
    STATE["df"] = STATE["original"].copy()
    return jsonify({"overview": overview(STATE["df"]), "message": "Restored the original data."})


@app.post("/api/data")
def data():
    body = request.get_json(force=True)
    out = filtered_from_request(body)
    page_size = max(1, min(int(body.get("page_size", 50)), 500))
    pages = max(1, -(-len(out) // page_size))
    page = max(1, min(int(body.get("page", 1)), pages))
    chunk = out.iloc[(page - 1) * page_size : page * page_size]
    return jsonify(
        {
            "columns": [str(c) for c in out.columns],
            "rows": records(chunk),
            "total": len(out),
            "all_rows": len(current_df()),
            "page": page,
            "pages": pages,
        }
    )


@app.post("/api/export")
def export():
    out = filtered_from_request(request.get_json(force=True))
    return Response(out.to_csv(index=False), mimetype="text/csv")


@app.get("/api/download")
def download():
    return Response(current_df().to_csv(index=False), mimetype="text/csv")


@app.post("/api/dedupe")
def dedupe():
    df = current_df()
    removed = int(df.duplicated().sum())
    STATE["df"] = df.drop_duplicates().reset_index(drop=True)
    return jsonify({"message": f"Removed {removed} duplicate row(s).", "overview": overview(STATE["df"])})


@app.post("/api/clean")
def clean():
    body = request.get_json(force=True)
    df = current_df()
    col, action, value = body.get("column"), body.get("action"), body.get("value", "")
    if col not in df.columns:
        raise UserError("Choose a valid column.")
    new = df.copy()
    is_num = pd.api.types.is_numeric_dtype(new[col])
    before = int(new[col].isna().sum())

    if action == "drop":
        new = new.dropna(subset=[col])
    elif action in ("mean", "median", "zero"):
        if not is_num:
            raise UserError(f"'{col}' is not a numeric column.")
        fill = {"mean": new[col].mean(), "median": new[col].median(), "zero": 0}[action]
        new[col] = new[col].fillna(fill)
    elif action == "mode":
        mode = new[col].mode(dropna=True)
        if mode.empty:
            raise UserError("This column has no values to take the most frequent one from.")
        new[col] = new[col].fillna(mode.iloc[0])
    elif action == "custom":
        fill = pd.to_numeric(value, errors="coerce") if is_num else str(value)
        if value == "" or (is_num and pd.isna(fill)):
            raise UserError("Enter a valid value for this column type.")
        new[col] = new[col].fillna(fill)
    else:
        raise UserError("Unknown action.")

    STATE["df"] = new.reset_index(drop=True)
    return jsonify({"message": f"Handled {before} missing value(s) in '{col}'.", "overview": overview(STATE["df"])})


def execute_select(query: str) -> pd.DataFrame:
    """Run a read-only SELECT query against the current data (table name: data)."""
    query = query.strip().rstrip(";").strip()
    if not query.lower().startswith(("select", "with")):
        raise UserError("Only SELECT queries are allowed.")
    conn = sqlite3.connect(":memory:")
    try:
        current_df().to_sql("data", conn, index=False, if_exists="replace")
        conn.execute("PRAGMA query_only = ON")
        return pd.read_sql_query(query, conn)
    except UserError:
        raise
    except Exception as exc:
        raise UserError(f"Query failed: {exc}")
    finally:
        conn.close()


def result_payload(out: pd.DataFrame) -> dict:
    shown = out.head(1000)
    return {"columns": [str(c) for c in shown.columns], "rows": records(shown), "total": len(out)}


@app.post("/api/sql")
def run_sql():
    query = request.get_json(force=True).get("query") or ""
    return jsonify(result_payload(execute_select(query)))


@app.get("/api/ask/status")
def ask_status():
    return jsonify({"ai": api_key_set()})


@app.post("/api/ask")
def ask():
    question = (request.get_json(force=True).get("question") or "").strip()[:500]
    if not question:
        raise UserError("Type a question first.")
    df = current_df()
    try:
        sql, method, note = generate_sql(question, df)
    except NLError as exc:
        raise UserError(str(exc))
    try:
        out = execute_select(sql)
    except UserError as exc:
        raise UserError(str(exc), sql=sql, method=method)
    return jsonify({"sql": sql, "method": method, "note": note, **result_payload(out)})


@app.get("/api/chart")
def chart():
    df = current_df()
    col, kind = request.args.get("column"), request.args.get("kind", "counts")
    if col not in df.columns:
        raise UserError("Choose a valid column.")
    if kind == "hist":
        values = pd.to_numeric(df[col], errors="coerce").dropna().astype(float)
        if values.empty:
            raise UserError(f"'{col}' has no numeric values.")
        bins = max(2, min(int(request.args.get("bins", 10)), 50))
        counts, edges = np.histogram(values, bins=bins)
        labels = [f"{edges[i]:.4g} – {edges[i + 1]:.4g}" for i in range(len(counts))]
        return jsonify({"labels": labels, "values": [int(c) for c in counts]})
    vc = df[col].value_counts(dropna=False).head(20)
    labels = ["(missing)" if pd.isna(i) else str(i) for i in vc.index]
    return jsonify({"labels": labels, "values": [int(v) for v in vc.values]})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
