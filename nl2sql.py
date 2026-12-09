"""Turn a plain-English question into a SQLite SELECT query for the table `data`.

Two modes:
  1. AI mode   - if the ANTHROPIC_API_KEY environment variable is set, the question
                 and the column names/types (never the data rows) are sent to Claude.
  2. Basic mode - a built-in rule-based parser that understands common questions
                 (lowest/highest, average by, count, missing values, more/less than...).
"""
import json
import os
import re
import urllib.error
import urllib.request

import pandas as pd

API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-sonnet-5-5"  # override with the ANTHROPIC_MODEL environment variable


class NLError(Exception):
    """The question could not be converted into SQL."""


def api_key_set() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


# ------------------------------------------------------------------ helpers
def q(name) -> str:
    """Quote a column name for SQL."""
    return '"' + str(name).replace('"', '""') + '"'


def lit(value) -> str:
    """Quote a text value for SQL."""
    return "'" + str(value).replace("'", "''") + "'"


def norm(text) -> str:
    return re.sub(r"\s+", " ", str(text).lower().replace("_", " ")).strip()


def is_num(df, col) -> bool:
    return pd.api.types.is_numeric_dtype(df[col])


# ------------------------------------------------------------------ AI mode
def schema_text(df: pd.DataFrame) -> str:
    return "\n".join(
        f'- {q(c)} ({"number" if is_num(df, c) else "text"})' for c in df.columns
    )


def llm_sql(question: str, df: pd.DataFrame) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    system = (
        "You convert a user's question into ONE SQLite SELECT query for a table named data.\n"
        f"Columns:\n{schema_text(df)}\n\n"
        "Rules:\n"
        "- Output only the SQL query, with no explanation and no markdown.\n"
        "- Use only the columns listed, wrapped in double quotes.\n"
        "- Only SELECT (or WITH ... SELECT) is allowed.\n"
        "- For text comparisons use LOWER() on both sides.\n"
        "- When asked 'who' or for records, select all columns (SELECT *).\n"
        "- If the question cannot be answered from these columns, output exactly CANNOT_ANSWER."
    )
    body = {
        "model": os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL),
        "max_tokens": 400,
        "system": system,
        "messages": [{"role": "user", "content": question}],
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read()).get("error", {}).get("message", "")
        except Exception:
            detail = ""
        raise NLError(f"AI request failed ({exc.code}). {detail}".strip())
    except Exception as exc:
        raise NLError(f"Could not reach the AI service: {exc}")

    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
    text = re.sub(r"^```(?:sql)?\s*|\s*```$", "", text, flags=re.I).strip()
    if not text or text.upper().startswith("CANNOT_ANSWER"):
        raise NLError("The AI could not turn that question into a query for this data.")
    return text


# ------------------------------------------------------------------ basic mode
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
LOW = r"lowest|least|less|lower|minimum|min|smallest|fewest|bottom|cheapest"
HIGH = r"highest|most|more|maximum|max|largest|biggest|top|greatest|best"
LT = r"(?:less|lower|smaller|fewer|below|under)\s+than|<"
GT = r"(?:more|greater|higher|larger|bigger|above|over)\s+than|exceeds?|>"


def find_columns(question: str, df: pd.DataFrame) -> list:
    """Columns mentioned in the question, in order of appearance."""
    text = norm(question)
    hits = []
    for col in df.columns:
        m = re.search(r"\b" + re.escape(norm(col)) + r"(?:s|es)?\b", text)
        if m:
            hits.append((m.start(), col))
    return [c for _, c in sorted(hits)]


def value_conditions(question: str, df: pd.DataFrame) -> list:
    """Conditions for category values named in the question (e.g. 'IT', 'Kochi')."""
    text = question.lower()
    conds = []
    for col in df.columns:
        if is_num(df, col):
            continue
        values = df[col].dropna().astype(str).unique()
        if len(values) > 100:
            continue
        for v in sorted(values, key=len, reverse=True):
            if len(v) >= 2 and re.search(r"(?<!\w)" + re.escape(v.lower()) + r"(?!\w)", text):
                conds.append(f"LOWER({q(col)}) = {lit(v.lower())}")
                break
    return conds


def numbers_in(question: str) -> list:
    text = question.lower().replace(",", "")
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]
    return nums


def fmt(n: float) -> str:
    return str(int(n)) if float(n).is_integer() else str(n)


def rule_based_sql(question: str, df: pd.DataFrame) -> str:
    ql = question.lower().strip().rstrip("?.! ")
    cols = find_columns(question, df)
    nums = [c for c in cols if is_num(df, c)]
    target = nums[0] if nums else None
    conds = value_conditions(question, df)
    where = (" WHERE " + " AND ".join(conds)) if conds else ""
    and_conds = (" AND " + " AND ".join(conds)) if conds else ""

    # group-by column ("... by department", "per city", "for each department")
    group = None
    gm = re.search(r"\b(?:by|per|for each|in each|each|grouped by)\s+(.+)$", ql)
    if gm:
        for c in find_columns(gm.group(1), df):
            if c != target:
                group = c
                break

    # 1. missing values
    if re.search(r"\b(missing|null|nulls|empty|blank|nan)\b", ql):
        miss_cols = cols or list(df.columns)
        cond = " OR ".join(f"{q(c)} IS NULL" for c in miss_cols)
        base = f"({cond})" + and_conds
        if re.search(r"\b(how many|count|number of)\b", ql):
            return f"SELECT COUNT(*) AS rows_with_missing FROM data WHERE {base}"
        return f"SELECT * FROM data WHERE {base}"

    # 2. distinct values
    if re.search(r"\b(unique|distinct)\b", ql) and cols:
        return f"SELECT DISTINCT {q(cols[0])} FROM data{where}"

    # 3. comparisons with a number
    if target is not None:
        n = numbers_in(ql)
        between = re.search(r"between\s+(-?[\d.,]+)\s+and\s+(-?[\d.,]+)", ql)
        if between:
            a, b = (float(x.replace(",", "")) for x in between.groups())
            return f"SELECT * FROM data WHERE {q(target)} BETWEEN {fmt(min(a, b))} AND {fmt(max(a, b))}{and_conds}"
        if n and re.search(LT, ql):
            return f"SELECT * FROM data WHERE {q(target)} < {fmt(n[-1])}{and_conds}"
        if n and re.search(GT, ql):
            return f"SELECT * FROM data WHERE {q(target)} > {fmt(n[-1])}{and_conds}"

    # 4. aggregates: average / total
    agg = None
    if re.search(r"\b(average|avg|mean)\b", ql):
        agg = ("AVG", "average")
    elif re.search(r"\b(total|sum)\b", ql):
        agg = ("SUM", "total")
    if agg:
        if target is None:
            raise NLError("Which numeric column do you mean? Try e.g. 'average salary by department'.")
        func, label = agg
        expr = f"ROUND({func}({q(target)}), 2) AS {q(label + '_' + str(target))}"
        if group:
            return f"SELECT {q(group)}, {expr} FROM data{where} GROUP BY {q(group)}"
        return f"SELECT {expr} FROM data{where}"

    # 5. counts
    if re.search(r"\b(how many|count|number of)\b", ql):
        if group:
            return f"SELECT {q(group)}, COUNT(*) AS total FROM data{where} GROUP BY {q(group)} ORDER BY total DESC"
        return f"SELECT COUNT(*) AS total FROM data{where}"

    # 6. lowest / highest
    low = re.search(rf"\b({LOW})\b", ql)
    high = re.search(rf"\b({HIGH})\b", ql)
    if (low or high) and target is None:
        raise NLError("Which numeric column do you mean? Try e.g. 'who has the lowest salary'.")
    if low or high:
        use_low = bool(low) and (not high or low.start() < high.start())
        direction = "ASC" if use_low else "DESC"
        func = "MIN" if use_low else "MAX"
        limit = None
        m = re.search(r"\b(?:top|bottom|first|last)\s+(\d+|" + "|".join(NUMBER_WORDS) + r")\b", ql) or \
            re.search(r"\b(\d+|" + "|".join(NUMBER_WORDS) + r")\s+(?:" + LOW + "|" + HIGH + r")\b", ql)
        if m:
            token = m.group(1)
            limit = int(token) if token.isdigit() else NUMBER_WORDS[token]
        if limit:
            return (f"SELECT * FROM data WHERE {q(target)} IS NOT NULL{and_conds} "
                    f"ORDER BY {q(target)} {direction} LIMIT {limit}")
        inner = f"SELECT {func}({q(target)}) FROM data{where}"
        return f"SELECT * FROM data WHERE {q(target)} = ({inner}){and_conds}"

    # 7. plain listing with a condition
    if conds or re.search(r"\b(show|list|display|all|everyone|everything)\b", ql):
        return f"SELECT * FROM data{where}"

    raise NLError(
        "I couldn't understand that question in basic mode. Try something like "
        "'who has the lowest salary', 'average salary by department', 'how many in Kochi' "
        "or 'age more than 30'. For free-form questions, set up AI mode (see the README)."
    )


# ------------------------------------------------------------------ entry point
def generate_sql(question: str, df: pd.DataFrame):
    """Return (sql, method, note). method is 'ai' or 'rules'."""
    if api_key_set():
        try:
            return llm_sql(question, df), "ai", ""
        except NLError as ai_error:
            try:
                return rule_based_sql(question, df), "rules", f"AI mode failed ({ai_error}). Used basic mode instead."
            except NLError:
                raise ai_error
    return rule_based_sql(question, df), "rules", ""
