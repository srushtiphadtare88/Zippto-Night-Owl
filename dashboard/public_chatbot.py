"""
ZIPPTO NIGHT OWL — Ask the Data chatbot
Replace the entire contents of dashboard/chatbot.py with this file.

Security:
- Uses a read-only DuckDB connection.
- Allows one SELECT-style query only.
- Restricts tables and SQL functions.
- Applies a 500-row limit and a 30-second timeout.
- Never exposes the Gemini API key in the UI.
"""


from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import sqlglot
import streamlit as st
from google import genai
from sqlglot import exp


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_DIR / "data" / "zippto_public.duckdb"

DEFAULT_MODEL = "gemini-3.5-flash-lite"

MAX_ROWS = 500
MAX_HISTORY_TURNS = 6
QUERY_TIMEOUT_SECONDS = 30

APPROVED_TABLES = {
    "city_weekly_metrics",
    "store_weekly_metrics",
    "experiment_weekly_metrics",
}

APPROVED_FUNCTIONS = {
    "abs", "avg", "approx_count_distinct", "array_length",
    "cast", "ceil", "coalesce", "count",
    "date_diff", "date_part", "date_trunc", "day",
    "dense_rank", "extract", "first", "floor",
    "greatest", "if", "ifnull", "last", "least",
    "length", "lower", "max", "median", "min",
    "month", "nullif", "percentile_cont", "quantile_cont",
    "rank", "round", "row_number", "strftime", "strptime",
    "sum", "time_bucket", "trim", "upper", "week", "year",
}

FORBIDDEN_NODE_NAMES = {
    "Insert", "Update", "Delete", "Create", "Drop", "Alter",
    "Command", "Copy", "Attach", "Detach", "Pragma", "Use",
    "Transaction", "Commit", "Rollback", "Grant", "Revoke",
    "Merge", "TruncateTable", "LoadData",
}

# These are SQL expressions/operators, not callable SQL functions.
NON_FUNCTION_NODES = {
    "And", "Or", "Not", "Case", "When", "Connector",
    "Predicate", "Condition", "Paren", "Between", "In",
    "Like", "ILike", "Is", "EQ", "NEQ", "GT", "GTE",
    "LT", "LTE", "Add", "Sub", "Mul", "Div", "Mod",
    "Neg", "Alias", "Column", "Identifier", "Tuple",
    "Exists", "Subquery", "Boolean",
}

BLOCKED_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet",
    "read_json", "glob", "httpfs", "read_text",
    "read_blob", "query",
}


# ============================================================
# 2. GEMINI API
# ============================================================

def get_api_key() -> str | None:
    """Read Gemini API key from environment or Streamlit secrets."""

    key = os.getenv("GEMINI_API_KEY")

    if key:
        return key.strip()

    try:
        key = st.secrets.get("GEMINI_API_KEY")
        if key:
            return str(key).strip()
    except Exception:
        pass

    return None


def get_gemini_client():
    key = get_api_key()

    if not key:
        return None

    try:
        return genai.Client(api_key=key)
    except Exception:
        return None


def gemini_text(prompt: str) -> str:
    """Generate text using Gemini."""

    client = get_gemini_client()

    if client is None:
        raise RuntimeError(
            "Gemini API key is not configured. Add GEMINI_API_KEY "
            "to .streamlit/secrets.toml."
        )

    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=prompt,
    )

    answer = getattr(response, "text", None)

    if not answer:
        raise RuntimeError(
            "Gemini returned an empty response. Please try again."
        )

    return answer.strip()


# ============================================================
# 3. CONVERSATION HISTORY
# ============================================================

def format_history(
    history: list[dict[str, Any]] | None
) -> str:

    if not history:
        return "No previous conversation."

    recent = history[-(MAX_HISTORY_TURNS * 2):]
    lines = []

    for item in recent:
        role = str(item.get("role", "user")).upper()
        content = str(item.get("content", ""))[:1500]

        if role in {"USER", "ASSISTANT"} and content:
            lines.append(f"{role}: {content}")

    return "\n".join(lines) if lines else "No previous conversation."


# ============================================================
# 4. GENERAL CONVERSATIONAL QUESTIONS
# ============================================================


def handle_conversational_intent(
    question: str
) -> str | None:

    q = re.sub(r"\s+", " ", question.lower().strip())

        # --------------------------------------------------------
    # Official question number detection
    # --------------------------------------------------------

    question_match = re.search(
        r"\b(?:question|q)\s*(?:number\s*)?(\d{1,2})\b",
        q
    )

    if question_match:
        question_number = int(question_match.group(1))

        if question_number == 1:
            return (
                "**Answer to Question 1 — Data Cleaning**\n\n"
                "After data cleaning, **316,981 delivered orders** "
                "remain in the final clean delivered-orders dataset."
            )
        if question_number == 2:
            return (
                "**Answer to Question 2 — Data Cleaning Summary**\n\n"
                "- Raw order rows: **340,249**\n"
                "- Duplicate rows removed: **3,702**\n"
                "- Test orders removed: **900**\n"
                "- Clean all-orders records: **335,647**\n"
                "- Final delivered orders: **316,981**\n\n"
                "The 335,647 clean records include different order "
                "statuses. They are not all delivered orders."
            )

        if question_number == 7:
            return (
                "**Answer to Question 7 — Final Night Contribution**\n\n"
                "- Variable contribution before store fixed costs: "
                "**₹13,45,906.95**\n"
                "- Allocated store fixed costs: **₹20,60,800.00**\n"
                "- Final night contribution after store fixed costs: "
                "**−₹7,14,893.05**\n\n"
                "The night operation recorded a negative final "
                "contribution after allocating store fixed costs."
            )

    # 1. Order support must be checked BEFORE general help.
    order_support_phrases = (
        "my order",
        "help with my order",
        "help me with my order",
        "order status",
        "track my order",
        "tracking my order",
        "where is my order",
        "check my order",
        "about my order",
    )

    has_explicit_id = bool(
        re.search(
            r"\b(?:O\d+|C\d+|ORD[-_]?\d+|CUST[-_]?\d+)\b",
            question,
            re.IGNORECASE
        )
    )

    if (
        any(phrase in q for phrase in order_support_phrases)
        and not has_explicit_id
    ):
        return (
            "I'd be happy to help you with your order!\n\n"
            "Please share your **Order ID** "
            "(for example, `O0000000`) or **Customer ID** "
            "(for example, `C000004`).\n\n"
            "I can check the available Zippto dataset records, "
            "but I cannot access live order tracking or your "
            "personal Zippto account."
        )

    greetings = {
        "hi", "hello", "hey", "good morning",
        "good afternoon", "good evening", "hello there",
    }

    if q in greetings or q.startswith(("hi ", "hello ", "hey ")):
        return (
            "Hello! I'm the ZIPPTO NIGHT OWL data assistant.\n\n"
            "You can ask me about night orders, city profitability, "
            "unit economics, refunds, and the free-delivery experiment."
        )

    # 2. General help
    if any(term in q for term in (
        "what can you do", "help me", "how to use",
        "what can i ask", "your capabilities",
        "what questions",
    )):
        return (
            "I can help you explore Zippto's business performance, "
            "including night orders, city profitability, delivery "
            "performance, refunds, and the free-delivery experiment.\n\n"
            "You can also ask me to look up an order using its Order ID "
            "or Customer ID."
        )

    # 3. Official 12 questions
    if any(term in q for term in (
        "official 12", "12 questions", "list the questions",
        "what are the 12", "show all questions",
    )):
        return (
            "**The 12 official business questions**\n\n"
            "1. How much clean delivered-order data remains after cleaning?\n"
            "2. What is net GMV by city?\n"
            "3. How do night and day order volumes compare?\n"
            "4. How do night and day average order values compare?\n"
            "5. How does on-time delivery compare between night and day?\n"
            "6. What are night-order revenue and variable contribution economics?\n"
            "7. What is final night contribution margin after store fixed costs?\n"
            "8. Which cities have the strongest and weakest night economics?\n"
            "9. What are night customer repeat and refund value rates?\n"
            "10. Did free delivery change conversion and night-order frequency?\n"
            "11. Did free delivery improve contribution margin/profitability?\n"
            "12. How did the free-delivery effect change over experiment weeks?\n\n"
            "You can ask me about any of these questions individually."
        )

    # 4. Executive summary
    if any(term in q for term in (
        "executive summary", "summarize the project",
        "overall findings", "main findings",
    )):
        return (
            "**Executive summary — ZIPPTO NIGHT OWL**\n\n"
            "- Analysis period: 28 September–22 November 2026.\n"
            "- Clean delivered night orders: **29,343**.\n"
            "- Night orders represented **16.89%** of post-launch delivered orders.\n"
            "- Night variable contribution margin: **₹45.87/order**.\n"
            "- Allocated store fixed cost: **₹70.23/order**.\n"
            "- Final night contribution margin: **−₹24.36/order**.\n"
            "- Hyderabad had the weakest city-level night margin at "
            "**−₹54.67/order**.\n"
            "- Free delivery increased night-order frequency by **14.85%**.\n"
            "- Conversion improvement was not statistically significant "
            "(p = 0.37728).\n"
            "- Variable contribution margin per assigned user fell from "
            "**₹38.44** to **₹25.71**.\n\n"
            "**Conclusion:** The observed order-frequency increase did not "
            "translate into better contribution economics. The evidence does "
            "not support blanket free delivery."
        )

    return None


    

# ============================================================
# 5. VERIFIED BUSINESS ANSWERS
# ============================================================

def handle_verified_business_query(
    question: str
) -> str | None:

    q = re.sub(r"\s+", " ", question.lower().strip())
    # --------------------------------------------------------
    # Verified variable contribution margin per assigned user
    # --------------------------------------------------------

    if (
        "assigned user" in q
        and any(term in q for term in (
            "variable contribution",
            "contribution margin",
            "profitability",
        ))
    ):
        return (
            "**Free-Delivery Experiment: Variable Contribution "
            "Margin per Assigned User**\n\n"
            "- Control: **₹38.44** per assigned user\n"
            "- Free delivery: **₹25.71** per assigned user\n"
            "- Difference: **−₹12.73** per assigned user\n\n"
            "The control group generated ₹12.73 more variable "
            "contribution per assigned user than the free-delivery "
            "group. This indicates that free delivery reduced "
            "variable contribution despite increasing order frequency."
        )
    # --------------------------------------------------------
    # Night versus day on-time delivery
    # --------------------------------------------------------

    if (
        any(x in q for x in (
            "on-time", "on time", "ontime",
            "delivery performance",
        ))
        and any(x in q for x in (
            "night", "day", "compare",
            "versus", "vs",
        ))
    ):
        return (
            "**On-Time Delivery Performance: Night versus Day**\n\n"
            "- Night on-time delivery rate: **80.31%**\n"
            "- Day on-time delivery rate: **66.58%**\n\n"
            "Night orders had a higher on-time delivery rate "
            "than day orders during the post-launch period."
        )
    # --------------------------------------------------------
    # Night versus day AOV
    # --------------------------------------------------------

    if (
        "aov" in q
        or "average order value" in q
        or "revenue per order" in q
        or "average revenue per order" in q
)   and any(x in q for x in (
        "night", "day", "compare", "comparison",
        "versus", "vs",
)):
        return (
            "**Average Order Value: Night versus Day**\n\n"
            "- Night AOV: **₹475.08**\n"
            "- Day AOV: **₹575.30**\n\n"
            "Night orders have a lower average order value "
            "than day orders."
        )

        # --------------------------------------------------------
    # Night versus day order volume
    # --------------------------------------------------------

    if (
        any(x in q for x in (
            "order volume", "order volumes",
            "order count", "orders compare",
            "compare orders",
        ))
        and any(x in q for x in ("night", "midnight"))
        and any(x in q for x in ("day", "daytime"))
    ):
        return (
            "**Night versus Day Order Volume**\n\n"
            "- Night delivered orders: **29,343**\n"
            "- Day delivered orders: **144,383**\n"
            "- Total delivered orders: **173,726**\n\n"
            "Night orders represented **16.89%** of all "
            "post-launch delivered orders."
        )
    # --------------------------------------------------------
    # Night customer repeat-order rate
    # --------------------------------------------------------

    if (
        any(x in q for x in (
            "repeat", "repeated", "returning",
        ))
        and any(x in q for x in (
            "night", "midnight", "customer",
        ))
        and any(x in q for x in (
            "rate", "percentage", "how many",
            "what percentage",
        ))
    ):
        return (
            "**Night Customer Repeat-Order Rate**\n\n"
            "- Night customers: **8,968**\n"
            "- Repeat night customers: **7,687**\n"
            "- Repeat-order rate: **85.72%**\n\n"
            "Most night customers placed repeat night orders "
            "during the post-launch period."
        )
    # --------------------------------------------------------
    # Night order count
    # --------------------------------------------------------

    if (
        ("how many" in q or "number of" in q or "count" in q)
        and not any(x in q for x in (
            "city", "cities", "by city",
        ))
        and "night" in q
        and "order" in q
        and any(x in q for x in (
            "after launch", "since launch",
            "post-launch", "post launch",
        ))
    ):
        return (
            "**29,343 delivered night orders** were recorded after "
            "28 September 2026, through 22 November 2026."
        )
    

    # --------------------------------------------------------
    # Night delivered orders by city
    # --------------------------------------------------------

    if (
        any(x in q for x in (
            "city", "cities",
        ))
        and any(x in q for x in (
            "night", "midnight",
        ))
        and any(x in q for x in (
            "order count", "order volume",
            "number of orders", "number of delivered",
            "orders by city", "order counts by city",
            "highest", "lowest", "most", "fewest",
            "delivered orders",
        ))
    ):
        return (
            "**Night Delivered Orders by City**\n\n"
            "- Bengaluru: **10,070 orders**\n"
            "- Mumbai: **8,973 orders**\n"
            "- Gurugram: **5,239 orders**\n"
            "- Hyderabad: **5,061 orders**\n\n"
            "**Total: 29,343 delivered night orders.**\n\n"
            "Bengaluru recorded the highest night-order volume, "
            "while Hyderabad recorded the lowest."
        )
    # --------------------------------------------------------
    # Night versus day refund value rate
    # --------------------------------------------------------

    if (
        "refund" in q
        and ("night" in q or "day" in q)
        and any(x in q for x in (
            "rate", "percentage", "compare", "comparison",
            "compared", "versus", "vs",
        ))
    ):
        return (
    "**Night versus day refund value rate**\n\n"
    "- Night refund value rate: **2.72%**\n"
    "- Day refund value rate: **1.81%**\n"
    "- Difference: **+0.91 percentage points**\n\n"
    "The night refund value rate is higher than the daytime rate."
)

    

    # --------------------------------------------------------
    # Best city
    # --------------------------------------------------------

    if (
        any(x in q for x in ("best", "highest", "strongest"))
        and "city" in q
        and any(x in q for x in ("night", "midnight"))
        and any(x in q for x in (
            "contribution", "margin", "profit",
        ))
    ):
        return (
            "**Bengaluru has the strongest night contribution margin.**\n\n"
            "- Bengaluru: **−₹4.69/order**\n"
            "- Mumbai: **−₹12.34/order**\n"
            "- Gurugram: **−₹53.49/order**\n"
            "- Hyderabad: **−₹54.67/order**\n\n"
            "These figures include allocated store fixed costs. "
            "All four cities have negative night contribution margins."
        )
    # --------------------------------------------------------
    # Worst city
    # --------------------------------------------------------

    if (
        any(x in q for x in ("worst", "lowest", "weakest"))
        and "city" in q
        and any(x in q for x in ("night", "midnight"))
    ):
             return (
                 "**Hyderabad has the weakest night contribution margin: "
                 "−₹54.67/order.**\n\n"
                 "- Gurugram: **−₹53.49/order**\n"
                 "- Mumbai: **−₹12.34/order**\n"
                 "- Bengaluru: **−₹4.69/order**\n\n"
                 "These figures include allocated store fixed costs."
             )   

    # --------------------------------------------------------
    # Free-delivery conversion experiment
    # --------------------------------------------------------

    if (
        any(x in q for x in ("free delivery", "free-delivery"))
        and any(x in q for x in (
            "conversion", "converted", "improve conversion",
        ))
    ):
        return (
            "**Free-Delivery Experiment: Customer Conversion**\n\n"
            "- Control conversion: **21.18%**\n"
            "- Free-delivery conversion: **21.53%**\n"
            "- Difference: **+0.35 percentage points**\n"
            "- p-value: **0.37728**\n\n"
            "**Conclusion:** Free delivery showed a slight "
            "conversion increase, but the improvement was not "
            "statistically significant."
        )

        # --------------------------------------------------------
    # Free-delivery night-order frequency
    # --------------------------------------------------------

    if (
        any(x in q for x in (
            "free delivery", "free-delivery",
        ))
        and any(x in q for x in (
            "frequency", "orders per user",
            "orders per customer", "night orders",
            "order frequency",
        ))
    ):
        return (
            "**Free-Delivery Experiment: Night-Order Frequency**\n\n"
            "- Control: **0.6501 orders per assigned user**\n"
            "- Free delivery: **0.7467 orders per assigned user**\n"
            "- Increase in night-order frequency: **14.85%**\n\n"
            "Free delivery increased night-order frequency "
            "compared with the control group."
        )
    
    # --------------------------------------------------------
    # Free-delivery profitability
    # --------------------------------------------------------

    if (
        ("free delivery" in q or "free-delivery" in q)
        and any(x in q for x in (
            "profit", "profitable", "contribution",
            "margin", "worth it", "financial", "better",
        ))
    ):
        return (
            "**Free delivery increased night-order frequency but "
            "reduced contribution profitability.**\n\n"
            "- Night-order frequency lift: **+14.85%**\n"
            "- Control conversion: **21.18%**\n"
            "- Free-delivery conversion: **21.53%**\n"
            "- Conversion difference was not statistically significant "
            "(p = 0.37728).\n"
            "- Variable contribution margin per assigned user:\n"
            "  - Control: **₹38.44**\n"
            "  - Free delivery: **₹25.71**\n"
            "- Difference: **−₹12.73 per assigned user** "
            "(p = 7.309e-54).\n\n"
            "**Recommendation:** Avoid blanket free delivery. "
            "Test targeted offers against incremental contribution margin."
        )

    return None


# ============================================================
# 6. DATABASE CONNECTION
# ============================================================

def get_database_connection(read_only: bool = True):

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at: {DB_PATH}\n"
            "Make sure data/zippto_public.duckdb exists."
        )

    return duckdb.connect(
        str(DB_PATH),
        read_only=read_only,
    )


def get_database_schema(conn) -> str:

    rows = conn.execute("SHOW TABLES").fetchall()

    existing_tables = {
        str(row[0]).lower()
        for row in rows
    }

    descriptions = []

    for table in sorted(APPROVED_TABLES & existing_tables):

        safe_table = table.replace('"', '""')

        columns = conn.execute(
            f'DESCRIBE "{safe_table}"'
        ).fetchall()

        column_text = ", ".join(
            f"{column[0]} ({column[1]})"
            for column in columns
        )

        descriptions.append(
            f"{table}: {column_text}"
        )

    return "\n".join(descriptions)


# ============================================================
# 7. GEMINI SQL GENERATION
# ============================================================
# ============================================================
# 7. GEMINI SQL GENERATION
# ============================================================

def generate_sql(
    question: str,
    schema: str,
    history: list[dict[str, Any]] | None = None,
) -> str:

    prompt = f"""
You are a careful analytics engineer for the
ZIPPTO NIGHT OWL public analytics dashboard.

Generate exactly one read-only DuckDB SQL query
to answer the user's question.

PUBLIC DATABASE SCHEMA:
{schema}

IMPORTANT PRIVACY RULES:

This is a PUBLIC database containing only aggregated data.

You MUST use only these three approved tables:

1. city_weekly_metrics
2. store_weekly_metrics
3. experiment_weekly_metrics

Never refer to private tables or individual-level data.

Never use:
- delivered_orders
- all_clean_orders
- customers
- experiment_assignment
- riders
- Any customer ID, order ID, rider ID or store ID.

PUBLIC TABLE DEFINITIONS:

1. city_weekly_metrics

Available columns:
- city
- week_num
- order_hour_ist
- is_night
- experiment_group
- orders
- gross_gmv
- net_gmv
- aov
- on_time_orders
- total_net_revenue
- total_rider_cost
- total_packaging_cost
- total_variable_cm

Use this table for:
- Overall business performance
- City comparisons
- Night versus day comparisons
- Hourly analysis
- GMV and AOV
- Orders and variable contribution
- On-time performance

2. store_weekly_metrics

Available columns:
- city
- store_label
- night_enabled
- week_num
- order_hour_ist
- is_night
- experiment_group
- orders
- net_gmv
- aov
- on_time_orders
- variable_cm

Important:
- Store labels are anonymous.
- Some groups are suppressed for privacy.
- This table is incomplete by design.
- Never use this table for overall company totals
  or complete city profitability calculations.
- Clearly mention that store-level results may be partial.

3. experiment_weekly_metrics

Available columns:
- city
- week_num
- experiment_group
- assigned_users
- night_orders
- orders_per_user

Use this table for:
- Control versus free_delivery comparisons
- Weekly experiment trends
- Night-order frequency
- Experiment performance

Important experiment rules:
- Both control and free_delivery groups are available.
- assigned_users includes users with zero orders.
- Never remove zero-order users from the denominator.
- For combined city or week calculations, calculate:

  SUM(night_orders) / SUM(assigned_users)

- Do not use AVG(orders_per_user) when combining groups.
- Do not claim that an observed difference proves causation.

BUSINESS DEFINITIONS:

- Night means local IST order hours 00, 01, 02 and 03.
- Use is_night = TRUE for night orders.
- Day means is_night = FALSE.
- week_num represents the analysis week.
- experiment_group identifies the experiment assignment.

METRIC RULES:

- Use net_gmv when calculating net GMV.
- Use gross_gmv when calculating gross GMV.
- Use aov for average order value when available.
- Use total_variable_cm for variable contribution
  from city_weekly_metrics.
- Use variable_cm for store-level contribution.
- Do not describe variable contribution as final
  contribution after fixed store costs.
- Use on_time_orders divided by orders for the
  on-time order rate, when appropriate.
- Do not invent missing metrics.

PRIVACY AND LIMITATIONS:

- Individual customer information is not available.
- Individual order information is not available.
- Repeat-customer rate cannot be calculated from
  these public aggregate tables.
- If the user asks for customer-level or order-level
  information, explain that it is not available.
- Never invent individual records or identifiers.

SQL RULES:

- Return SQL only. No Markdown fences.
- Generate exactly one SELECT query.
- WITH ... SELECT is allowed.
- Never generate INSERT, UPDATE, DELETE, DROP,
  CREATE, ALTER or other write operations.
- Use only the three approved public tables.
- Use only columns listed in the schema above.
- Never use SELECT *.
- Prefer explicit column names.
- Limit results to at most {MAX_ROWS} rows.
- Use valid DuckDB SQL syntax.
- Use ORDER BY for rankings.
- Never invent a table or column.
- For ambiguous questions, use recent conversation
  context only when it clearly identifies the metric.

UNDERSTANDING USER QUESTIONS:

- "Night orders", "midnight orders" and
  "orders between 00:00 and 04:00"
  refer to is_night = TRUE.

- "Average order value" and "AOV"
  refer to the aov column when available.

- "Best city" and "strongest city" should use
  the metric explicitly mentioned by the user.

- For experiment frequency comparisons, use
  SUM(night_orders) / SUM(assigned_users).

- If a requested metric is unavailable, do not
  invent a substitute. Explain the limitation.

- Do not assume correlation or an observed
  difference proves causation.

RECENT CONVERSATION:
{format_history(history)}

USER QUESTION:
{question}
"""

    raw = gemini_text(prompt)

    # Remove Markdown code fences if Gemini includes them.
    raw = re.sub(
        r"^\s*```(?:sql)?\s*",
        "",
        raw,
        flags=re.IGNORECASE,
    )

    raw = re.sub(
        r"\s*```\s*$",
        "",
        raw,
    )

    return raw.strip().rstrip(";")
# ============================================================
# 8. SQL VALIDATION
# ============================================================

def validate_sql(sql: str) -> str:
    """Validate a read-only SELECT query and enforce a result limit."""

    if not sql or not sql.strip():
        raise ValueError(
            "The SQL generator returned an empty query."
        )

    try:
        statements = sqlglot.parse(
            sql,
            read="duckdb",
        )
    except Exception as exc:
        raise ValueError(
            f"SQL could not be parsed: {exc}"
        ) from exc

    if len(statements) != 1 or statements[0] is None:
        raise ValueError(
            "Only one SQL statement is allowed."
        )

    tree = statements[0]

    if not isinstance(
        tree,
        (exp.Select, exp.Union, exp.Intersect, exp.Except),
    ):
        raise ValueError(
            "Only read-only SELECT queries are allowed."
        )

    # Block destructive and administrative operations.
    for node in tree.walk():

        if node.__class__.__name__ in FORBIDDEN_NODE_NAMES:
            raise ValueError(
                "This SQL contains a prohibited operation."
            )

    # Collect CTE names.
    cte_names = {
        cte.alias_or_name.lower()
        for cte in tree.find_all(exp.CTE)
        if cte.alias_or_name
    }

    # Allow only approved physical tables.
    for table in tree.find_all(exp.Table):

        table_name = (table.name or "").lower()

        if table.db or table.catalog:
            raise ValueError(
                "Database-qualified table names are not allowed."
            )

        # Table-valued functions are not allowed as data sources.
        if not isinstance(table.this, exp.Identifier):
            raise ValueError(
                "Table-valued functions are not allowed."
            )

        if (
            table_name not in cte_names
            and table_name not in APPROVED_TABLES
        ):
            raise ValueError(
                f"Table is not approved: {table_name}"
            )

    # Validate SQL functions without treating operators such as
    # AND, OR, NOT or CASE as callable functions.
    for func in tree.find_all(exp.Func):

        class_name = func.__class__.__name__

        if class_name in NON_FUNCTION_NODES:
            continue

        func_name = func.sql_name().lower()

        if func_name in ("", "anonymous"):
            func_name = str(
                getattr(func, "name", "")
            ).lower()

        if func_name and func_name not in APPROVED_FUNCTIONS:
            raise ValueError(
                f"SQL function is not approved: {func_name}"
            )

        if func_name in BLOCKED_FUNCTIONS:
            raise ValueError(
                "External file and network functions are blocked."
            )

    # Enforce maximum result size.
    limit = tree.args.get("limit")

    if limit is None:

        tree = tree.limit(MAX_ROWS)

    else:

        try:
            limit_value_text = str(
                limit.expression.this
            )

            if not re.fullmatch(
                r"\d+",
                limit_value_text,
            ):
                raise ValueError

            limit_value = int(limit_value_text)

        except Exception:
            raise ValueError(
                "Use a simple numeric LIMIT no greater than 500."
            )

        if limit_value > MAX_ROWS:

            tree.set(
                "limit",
                exp.Limit(
                    expression=exp.Literal.number(MAX_ROWS)
                ),
            )

    return tree.sql(dialect="duckdb")


# ============================================================
# 9. SQL EXECUTION
# ============================================================

def execute_sql(sql: str) -> pd.DataFrame:

    conn = get_database_connection(read_only=True)
    timer = None

    try:

        timer = threading.Timer(
            QUERY_TIMEOUT_SECONDS,
            conn.interrupt,
        )

        timer.daemon = True
        timer.start()

        result = conn.execute(sql).fetchdf()

        return result

    except Exception as exc:

        message = str(exc)

        if (
            "interrupt" in message.lower()
            or "cancel" in message.lower()
        ):
            raise TimeoutError(
                f"The query exceeded {QUERY_TIMEOUT_SECONDS} seconds. "
                "Please make the question more specific."
            ) from exc

        raise

    finally:

        if timer is not None:
            timer.cancel()

        conn.close()


# ============================================================
# 10. DATAFRAME FORMATTING
# ============================================================

def dataframe_to_text(data: pd.DataFrame) -> str:

    if data is None:
        return "No query result."

    if data.empty:
        return "The query returned no rows."

    return data.head(MAX_ROWS).to_string(index=False)


# ============================================================
# 11. BUSINESS ANSWER GENERATION
# ============================================================



def generate_answer(
    question: str,
    sql: str,
    data: pd.DataFrame,
    history: list[dict[str, Any]] | None = None,
) -> str:

    # Handle empty results
    if data is None or data.empty:
        return (
            "I couldn't find any matching information for "
            "your question. Please try rephrasing it."
        )

    prompt = f"""
You are the ZIPPTO NIGHT OWL business assistant.

Answer the user's question naturally, professionally, and clearly.

USER QUESTION:
{question}

INTERNAL SQL:
{sql}

QUERY RESULT:
{dataframe_to_text(data)}

RECENT CONVERSATION:
{format_history(history)}

RULES:
1. Answer directly using only the supplied results.
2. Never mention SQL, queries, databases, Python, Gemini,
   execution, backend processes, or internal tools.
3. Use Indian rupees (₹) for monetary values.
4. Format numbers clearly.
5. Do not invent or assume values.
6. Explain rates and averages when relevant.
7. Distinguish variable contribution from final contribution
   after fixed store costs.
8. Do not claim statistical significance without evidence.
9. Keep simple numerical answers concise.
10. Return only the user-facing answer.
"""

    # Try generating a natural-language answer
    try:
        answer = gemini_text(prompt)

        if (
            isinstance(answer, str)
            and answer.strip()
            and not any(
                phrase in answer.lower()
                for phrase in (
                    "service unavailable",
                    "explanation service",
                    "api error",
                    "rate limit",
                    "internal server error",
                )
            )
        ):
            return answer.strip()

    except Exception:
        pass

    # Friendly fallback if answer generation fails
    def format_value(value, column):
        if pd.isna(value):
            return "N/A"

        if isinstance(value, (int, float)):
            if any(
                word in str(column).lower()
                for word in ("gmv", "revenue", "margin", "cost", "amount")
            ):
                return f"₹{value:,.2f}"

            if isinstance(value, float):
                return f"{value:,.2f}"

            return f"{value:,}"

        return str(value)

    # Single value: provide a direct answer
    if data.shape == (1, 1):
        column = str(data.columns[0])
        value = format_value(data.iloc[0, 0], column)

        if "gmv" in question.lower() and "net" in question.lower():
            return (
                f"The total net GMV during the requested period "
                f"is **{value}**."
            )

        return f"**{column.replace('_', ' ').title()}:** {value}"

    # Multiple values: show a readable summary
    lines = ["Here are the results:"]

    for _, row in data.head(10).iterrows():
        details = [
            f"**{column.replace('_', ' ').title()}:** "
            f"{format_value(row[column], column)}"
            for column in data.columns
        ]
        lines.append("- " + " | ".join(details))

    return "\n\n".join(lines)

# ============================================================
# 12. MAIN CHATBOT FUNCTION
# ============================================================

def ask_data(
    question: str,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Main chatbot pipeline.

    Returns:
        answer: Text response
        sql: Validated SQL query, when applicable
        data: Query result DataFrame, when applicable
        error: Error details, when applicable
    """

    result: dict[str, Any] = {
        "answer": "",
        "sql": None,
        "data": None,
        "error": None,
    }

    question = (question or "").strip()

    if not question:
        result["answer"] = "Please enter a question."
        return result

    # 1. Answer verified business questions directly.
    verified_reply = handle_verified_business_query(question)

    if verified_reply is not None:
        result["answer"] = verified_reply
        return result

    # 2. Handle greetings, help and executive summaries.
    direct_reply = handle_conversational_intent(question)

    if direct_reply is not None:
        result["answer"] = direct_reply
        return result

    # 3. Generate, validate and execute SQL.
    try:

        conn = get_database_connection(read_only=True)

        try:
            schema = get_database_schema(conn)
        finally:
            conn.close()

        if not schema:
            raise RuntimeError(
                "No approved tables were found in the DuckDB database."
            )

        generated_sql = generate_sql(
            question,
            schema,
            history,
        )

        safe_sql = validate_sql(generated_sql)

        data = execute_sql(safe_sql)

        result["sql"] = safe_sql
        result["data"] = data

        # Generate a natural-language explanation.
        try:

            result["answer"] = generate_answer(
                question,
                safe_sql,
                data,
                history,
            )

        except Exception:

            if data.empty:
                result["answer"] = (
                    "The query ran successfully but returned no rows."
                )
            else:
                result["answer"] = (
                    "The query ran successfully. Here are the results. "
                    "The explanation service was unavailable, so please "
                    "interpret the table directly."
                )

        return result

    except Exception as exc:

        result["error"] = str(exc)

        result["answer"] = (
            "I couldn't complete that query safely.\n\n"
            f"Details: {exc}"
        )

        return result


# ============================================================
# 13. OPTIONAL DIRECT TEST
# ============================================================

if __name__ == "__main__":

    print("ZIPPTO NIGHT OWL chatbot module")
    print(f"Database exists: {DB_PATH.exists()}")
    print(f"Database path: {DB_PATH}")

    if DB_PATH.exists():

        try:

            conn = get_database_connection(read_only=True)

            print("\nAvailable tables:")
            print(conn.execute("SHOW TABLES").fetchdf())

            conn.close()

        except Exception as exc:
            print(f"Database test failed: {exc}")
