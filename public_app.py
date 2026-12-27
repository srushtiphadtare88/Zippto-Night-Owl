
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

from dashboard.charts import (
    plot_city_cm,
    plot_hourly_margin_and_orders,
    plot_novelty_curve,
    plot_unit_economics_waterfall,
)
from dashboard.public_chatbot import ask_data


# =========================================================
# 1. CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "data" / "zippto_public.duckdb"

CITIES = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
NIGHT_ENABLED_STORES_PER_CITY = 4
FIXED_COST_PER_STORE_PER_NIGHT = 2300.0

st.set_page_config(
    page_title="Zippto Night Owl Analytics",
    page_icon="🦉",
    layout="wide",
)

st.title("🦉 Zippto Night Owl — Analytics Dashboard")

st.caption(
    "Post-launch analysis | 28 September – 22 November 2026 | "
    "Public dashboard uses privacy-safe aggregate data. "
    "Small groups are suppressed, so interactive totals may be slightly "
    "lower than the full private analysis."
)


# =========================================================
# 2. SESSION STATE
# =========================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# =========================================================
# 3. DATABASE CONNECTION
# =========================================================

@st.cache_resource
def get_connection():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Public database not found: {DB_PATH}"
        )

    return duckdb.connect(
        str(DB_PATH),
        read_only=True,
    )


try:
    con = get_connection()
except Exception as error:
    st.error(f"Could not connect to the public database: {error}")
    st.stop()


# =========================================================
# 4. SIDEBAR FILTERS
# =========================================================

st.sidebar.header("Dashboard Filters")

selected_cities = st.sidebar.multiselect(
    "Cities",
    options=CITIES,
    default=CITIES,
)

hour_band = st.sidebar.selectbox(
    "Hour Band (IST)",
    options=[
        "Night (00:00–04:00)",
        "Day (04:00–24:00)",
        "All Hours (00:00–24:00)",
    ],
    index=0,
)

selected_weeks = st.sidebar.slider(
    "Week Range",
    min_value=1,
    max_value=16,
    value=(9, 16),
)

experiment_group = st.sidebar.selectbox(
    "Experiment Group",
    options=[
        "All Users",
        "free_delivery",
        "control",
    ],
)

if not selected_cities:
    st.warning("Please select at least one city.")
    st.stop()


# =========================================================
# 5. SAFE FILTER CONSTRUCTION
# =========================================================

city_placeholders = ", ".join(["?"] * len(selected_cities))

where_clauses = [
    f"city IN ({city_placeholders})",
    "week_num BETWEEN ? AND ?",
]

filter_params = (
    list(selected_cities)
    + [selected_weeks[0], selected_weeks[1]]
)

if hour_band == "Night (00:00–04:00)":
    where_clauses.append("is_night = TRUE")

elif hour_band == "Day (04:00–24:00)":
    where_clauses.append("is_night = FALSE")

if experiment_group != "All Users":
    where_clauses.append("experiment_group = ?")
    filter_params.append(experiment_group)

where_sql = " AND ".join(where_clauses)

post_launch_weeks = [
    week
    for week in range(
        selected_weeks[0],
        selected_weeks[1] + 1
    )
    if week >= 9
]

number_of_nights = len(post_launch_weeks) * 7

include_store_cost = (
    hour_band != "Day (04:00–24:00)"
    and number_of_nights > 0
)

fixed_cost_multiplier = (
    number_of_nights if include_store_cost else 0
)


# =========================================================
# 6. DASHBOARD TABS
# =========================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Business & Unit Economics",
    "🧪 Free-Delivery Experiment",
    "📋 Official 12 Questions",
    "💬 Ask the Data",
])


# =========================================================
# TAB 1: BUSINESS & UNIT ECONOMICS
# =========================================================

with tab1:

    st.subheader("Business Performance Overview")

    # -----------------------------------------------------
    # KPI QUERY — PUBLIC AGGREGATE TABLE ONLY
    # -----------------------------------------------------

    kpi_query = f"""
        SELECT
            COALESCE(SUM(orders), 0) AS orders,
            COALESCE(SUM(gross_gmv), 0) AS gross_gmv,
            COALESCE(SUM(net_gmv), 0) AS net_gmv,

            COALESCE(
                SUM(gross_gmv) / NULLIF(SUM(orders), 0),
                0
            ) AS aov,

            COALESCE(
                100.0 * SUM(on_time_orders)
                / NULLIF(SUM(orders), 0),
                0
            ) AS on_time_pct,

            COALESCE(
                SUM(total_net_revenue)
                / NULLIF(SUM(orders), 0),
                0
            ) AS avg_net_rev,

            COALESCE(
                SUM(total_rider_cost)
                / NULLIF(SUM(orders), 0),
                0
            ) AS avg_rider,

            COALESCE(
                SUM(total_packaging_cost)
                / NULLIF(SUM(orders), 0),
                0
            ) AS avg_pkg,

            COALESCE(
                SUM(total_variable_cm), 0
            ) AS total_var_cm

        FROM city_weekly_metrics
        WHERE {where_sql}
    """

    kpi_df = con.execute(
        kpi_query,
        filter_params,
    ).df()

    row = kpi_df.iloc[0]
    orders_count = int(row["orders"])

    # Fixed store cost for selected cities and nights.
    fixed_cost = (
        len(selected_cities)
        * NIGHT_ENABLED_STORES_PER_CITY
        * FIXED_COST_PER_STORE_PER_NIGHT
        * fixed_cost_multiplier
    )

    cm_per_order = (
        (
            float(row["total_var_cm"]) - fixed_cost
        ) / orders_count
        if orders_count > 0
        else 0.0
    )

    store_cost_per_order = (
        fixed_cost / orders_count
        if orders_count > 0
        else 0.0
    )

    # -----------------------------------------------------
    # KPI CARDS
    # -----------------------------------------------------

    c1, c2, c3, c4, c5, c6 = st.columns(6)

    c1.metric(
        "Delivered Orders",
        f"{orders_count:,}"
    )

    c2.metric(
        "Net GMV",
        f"₹{row['net_gmv']:,.0f}"
    )

    c3.metric(
        "AOV (GMV)",
        f"₹{row['aov']:,.2f}"
    )

    c4.metric(
        "CM / Order",
        f"₹{cm_per_order:,.2f}"
    )

    c5.metric(
        "Repeat Rate",
        "85.72%",
        help=(
            "Validated aggregate result from the complete "
            "private analysis. Customer-level records are "
            "not exposed in this public dashboard."
        ),
    )

    c6.metric(
        "On-Time Delivery",
        f"{row['on_time_pct']:.2f}%"
    )

    st.caption(
        "Repeat rate (85.72%) is a validated aggregate from the "
        "complete analysis. Individual customer records remain private."
    )

    # -----------------------------------------------------
    # UNIT ECONOMICS WATERFALL
    # -----------------------------------------------------

    st.subheader("Unit Economics")

    left, right = st.columns(2)

    with left:

        st.plotly_chart(
            plot_unit_economics_waterfall(
                avg_net_rev=float(row["avg_net_rev"]),
                avg_rider=float(row["avg_rider"]),
                avg_pkg=float(row["avg_pkg"]),
                avg_store=store_cost_per_order,
                title=f"Unit Economics — {hour_band}",
            ),
            use_container_width=True,
        )

    # -----------------------------------------------------
    # CITY CONTRIBUTION MARGIN
    # -----------------------------------------------------

    with right:

        city_query = f"""
            SELECT
                city,
                SUM(orders) AS orders,
                SUM(total_variable_cm) AS var_cm

            FROM city_weekly_metrics

            WHERE {where_sql}

            GROUP BY city
        """

        city_df = con.execute(
            city_query,
            filter_params,
        ).df()

        if not city_df.empty:

            city_df["fixed_cost"] = (
                NIGHT_ENABLED_STORES_PER_CITY
                * FIXED_COST_PER_STORE_PER_NIGHT
                * fixed_cost_multiplier
            )

            city_df["cm_per_order"] = (
                (
                    city_df["var_cm"] - city_df["fixed_cost"]
                )
                / city_df["orders"].replace(0, pd.NA)
            ).fillna(0)

            st.plotly_chart(
                plot_city_cm(city_df),
                use_container_width=True,
            )

        else:
            st.info(
                "No city data matches the selected filters."
            )

    # -----------------------------------------------------
    # HOURLY PERFORMANCE
    # -----------------------------------------------------

    st.subheader("Hourly Orders and Contribution Margin")

    hourly_query = f"""
        SELECT
            order_hour_ist,
            is_night,
            SUM(orders) AS orders,
            SUM(total_variable_cm) AS var_cm

        FROM city_weekly_metrics

        WHERE {where_sql}

        GROUP BY order_hour_ist, is_night

        ORDER BY order_hour_ist
    """

    hourly_df = con.execute(
        hourly_query,
        filter_params,
    ).df()

    if not hourly_df.empty:

        night_orders = hourly_df.loc[
            hourly_df["is_night"] == True,
            "orders"
        ].sum()

        total_fixed_cost = (
            len(selected_cities)
            * NIGHT_ENABLED_STORES_PER_CITY
            * FIXED_COST_PER_STORE_PER_NIGHT
            * fixed_cost_multiplier
        )

        hourly_df["cm_per_order"] = (
            hourly_df["var_cm"]
            / hourly_df["orders"].replace(0, pd.NA)
        ).fillna(0)

        if night_orders > 0 and total_fixed_cost > 0:

            night_mask = hourly_df["is_night"] == True

            allocated_cost = (
                total_fixed_cost
                * hourly_df.loc[night_mask, "orders"]
                / night_orders
            )

            hourly_df.loc[night_mask, "cm_per_order"] = (
                (
                    hourly_df.loc[night_mask, "var_cm"]
                    - allocated_cost
                )
                / hourly_df.loc[night_mask, "orders"]
            )

        st.plotly_chart(
            plot_hourly_margin_and_orders(hourly_df),
            use_container_width=True,
        )

    else:
        st.info(
            "No hourly data matches the selected filters."
        )

    # -----------------------------------------------------
    # STORE-LEVEL DRILL DOWN
    # ANONYMOUS AND SUPPRESSED
    # -----------------------------------------------------

    st.subheader("🔍 Store-Level Drill-Down")

    st.caption(
        "Stores are shown with anonymous labels. Small store groups are "
        "suppressed for privacy, so this section is a partial breakdown "
        "and must not be used to calculate city or overall totals."
    )

    drill_city = st.selectbox(
        "Select City",
        options=selected_cities,
    )

    store_where_clauses = [
        "city = ?",
        "week_num BETWEEN ? AND ?",
    ]

    store_params = [
        drill_city,
        selected_weeks[0],
        selected_weeks[1],
    ]

    if hour_band == "Night (00:00–04:00)":
        store_where_clauses.append("is_night = TRUE")

    elif hour_band == "Day (04:00–24:00)":
        store_where_clauses.append("is_night = FALSE")

    if experiment_group != "All Users":
        store_where_clauses.append(
            "experiment_group = ?"
        )
        store_params.append(experiment_group)

    store_where_sql = " AND ".join(
        store_where_clauses
    )

    store_query = f"""
        SELECT
            city,
            store_label,
            night_enabled,

            SUM(orders) AS orders,
            SUM(net_gmv) AS net_gmv,

            SUM(net_gmv)
                / NULLIF(SUM(orders), 0) AS aov,

            100.0 * SUM(on_time_orders)
                / NULLIF(SUM(orders), 0) AS on_time_pct,

            SUM(variable_cm) AS variable_cm

        FROM store_weekly_metrics

        WHERE {store_where_sql}

        GROUP BY city, store_label, night_enabled

        ORDER BY variable_cm DESC
    """

    store_df = con.execute(
        store_query,
        store_params,
    ).df()

    if not store_df.empty:

        store_df["fixed_store_cost"] = (
            store_df["night_enabled"].apply(
                lambda enabled: (
                    FIXED_COST_PER_STORE_PER_NIGHT
                    * fixed_cost_multiplier
                    if enabled
                    else 0.0
                )
            )
        )

        store_df["cm_per_order"] = (
            (
                store_df["variable_cm"]
                - store_df["fixed_store_cost"]
            )
            / store_df["orders"].replace(0, pd.NA)
        ).fillna(0)

        st.dataframe(
            store_df,
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info(
            "No store groups are available for these filters. "
            "Groups below the privacy threshold are not published."
        )


# =========================================================
# TAB 2: FREE-DELIVERY EXPERIMENT
# =========================================================

with tab2:

    st.subheader(
        "Free-Delivery vs. Control Experiment"
    )

    st.caption(
        "The experiment chart is night-only and compares both groups. "
        "It uses assigned-user denominators, including users with zero "
        "night orders. The hour-band and experiment-group filters do not "
        "remove either comparison group from this chart."
    )

    experiment_city_placeholders = ", ".join(
        ["?"] * len(selected_cities)
    )

    experiment_query = f"""
        SELECT
            week_num,
            experiment_group,

            SUM(assigned_users) AS assigned_users,

            SUM(night_orders) AS night_orders,

            SUM(night_orders) * 1.0
                / NULLIF(SUM(assigned_users), 0)
                AS orders_per_user

        FROM experiment_weekly_metrics

        WHERE city IN ({experiment_city_placeholders})
          AND week_num BETWEEN ? AND ?

        GROUP BY week_num, experiment_group

        ORDER BY week_num, experiment_group
    """

    experiment_params = (
        list(selected_cities)
        + [
            max(selected_weeks[0], 9),
            min(selected_weeks[1], 16),
        ]
    )

    if selected_weeks[1] < 9:

        weekly_df = pd.DataFrame()

    else:

        weekly_raw_df = con.execute(
            experiment_query,
            experiment_params,
        ).df()

        if weekly_raw_df.empty:

            weekly_df = pd.DataFrame()

        else:

            pivot_df = weekly_raw_df.pivot(
                index="week_num",
                columns="experiment_group",
                values="orders_per_user",
            ).reset_index()

            if "control" not in pivot_df.columns:
                pivot_df["control"] = 0.0

            if "free_delivery" not in pivot_df.columns:
                pivot_df["free_delivery"] = 0.0

            weekly_df = pivot_df.rename(
                columns={
                    "control": "control_orders_per_user",
                    "free_delivery": "free_delivery_orders_per_user",
                }
            )

            weekly_df["launch_week"] = (
                weekly_df["week_num"] - 8
            )

            weekly_df["lift_pct"] = (
                (
                    weekly_df["free_delivery_orders_per_user"]
                    - weekly_df["control_orders_per_user"]
                )
                / weekly_df[
                    "control_orders_per_user"
                ].replace(0, pd.NA)
                * 100
            ).fillna(0).round(2)

            weekly_df = weekly_df.sort_values(
                "week_num"
            )

    if not weekly_df.empty:

        st.plotly_chart(
            plot_novelty_curve(weekly_df),
            use_container_width=True,
        )

        st.dataframe(
            weekly_df[
                [
                    "week_num",
                    "launch_week",
                    "control_orders_per_user",
                    "free_delivery_orders_per_user",
                    "lift_pct",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "Select a week range that includes weeks 9–16 "
            "to view the post-launch experiment."
        )

    st.subheader("Key Statistical Takeaways")

    st.markdown("""
    **1. Order Lift (+14.85%)**

    Free delivery increased night orders per assigned user
    from 0.6501 to 0.7467.

    **2. Conversion Did Not Increase Significantly**

    Conversion was 21.18% for control and 21.53% for free delivery.
    The difference was not statistically significant (p = 0.377).

    **3. Contribution Margin Declined**

    Variable contribution margin per assigned user fell from
    ₹38.44 to ₹25.71, a decline of ₹12.73.

    **4. Novelty Effect Decayed**

    The order lift declined from +36.57% in launch week 1
    to approximately zero by launch week 8.

    **Business recommendation:** Avoid blanket free delivery.
    Test targeted offers and measure incremental profitability.
    """)


# =========================================================
# TAB 3: OFFICIAL 12 BUSINESS QUESTIONS
# =========================================================

with tab3:

    st.subheader(
        "Official 12 Business Questions — Answer Key"
    )

    answers = pd.DataFrame(
        [
            ("1", "Clean delivered orders (all weeks)", "316,981"),

            (
                "2",
                "Net GMV by city since launch",
                "Bengaluru ₹3,21,23,771.74; Mumbai ₹2,91,64,027.49; "
                "Gurugram ₹1,70,17,372.66; Hyderabad ₹1,68,15,852.52",
            ),

            (
                "3",
                "Night share of orders since launch",
                "16.89% (29,343 of 173,726 orders)",
            ),

            (
                "4",
                "Average Order Value",
                "Night ₹475.08; Day ₹575.30",
            ),

            (
                "5",
                "On-time delivery percentage",
                "Night 80.31%; Day 66.58%",
            ),

            (
                "6",
                "Contribution margin per order",
                "Night -₹24.36; Day +₹94.88",
            ),

            (
                "7",
                "Most negative night CM city",
                "Hyderabad (-₹54.67/order)",
            ),

            (
                "8",
                "Night repeat rate",
                "85.72%",
            ),

            (
                "9",
                "Refund value rate",
                "Night 2.72%; Day 1.81%",
            ),

            (
                "10",
                "Duplicate rows removed",
                "3,702",
            ),

            (
                "11",
                "Raw UTC timestamp rows",
                "102,224",
            ),

            (
                "12",
                "Experiment night orders per assigned user",
                "Free delivery 0.7467; Control 0.6501; Lift +14.85%",
            ),
        ],
        columns=[
            "Q#",
            "Business Question",
            "Official Cleaned Answer",
        ],
    )

    st.dataframe(
        answers,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "These are the validated full-analysis answers from the report. "
        "Some public interactive totals may differ slightly because "
        "small aggregate groups are suppressed."
    )


# =========================================================
# TAB 4: ASK THE DATA CHATBOT
# =========================================================

with tab4:

    st.subheader("💬 Ask the Data")

    st.caption(
        "AI business analytics assistant using privacy-safe aggregate data."
    )

    if not st.session_state.chat_history:

        st.markdown("""
        ### Welcome to Zippto Night Owl Analytics Assistant! 🦉

        Ask questions about aggregate business performance, unit economics,
        city performance, hourly trends, anonymous store summaries, and the
        free-delivery experiment.

        Individual customer, order, and rider lookups are not available in
        this public version because those records are not published.
        """)

        st.divider()

        st.markdown(
            "**Choose an area to explore:**"
        )

        topic_columns = st.columns(4)

        topic_questions = [
            (
                "💰 Unit Economics",
                "Compare night and day contribution margin after refunds.",
            ),
            (
                "🏙️ City Performance",
                "Which city has the worst night contribution margin?",
            ),
            (
                "🧪 Experiment",
                "Compare free delivery and control night orders per assigned user.",
            ),
            (
                "🕒 Hourly Trends",
                "Show hourly orders and contribution margin.",
            ),
        ]

        for index, (label, question) in enumerate(
            topic_questions
        ):

            if topic_columns[index].button(
                label,
                key=f"topic_{index}",
                use_container_width=True,
            ):

                st.session_state.pending_question = question

        with st.expander(
            "📋 Suggested business questions"
        ):

            suggested_questions = [
                "How many clean delivered orders are there?",
                "What is the net GMV by city since launch?",
                "What percentage of orders are night orders?",
                "Compare night and day average order value.",
                "Compare night and day on-time delivery percentages.",
                "Compare night and day contribution margin per order.",
                "Which city has the most negative night contribution margin?",
                "Compare free-delivery and control night orders per assigned user.",
                "Which hours have the highest night order volume?",
                "Show the anonymous store-level night performance for Bengaluru.",
            ]

            for index, question in enumerate(
                suggested_questions
            ):

                if st.button(
                    f"{index + 1}. {question}",
                    key=f"official_question_{index}",
                    use_container_width=True,
                ):

                    st.session_state.pending_question = question

        st.divider()

    control_col1, control_col2 = st.columns([3, 1])

    with control_col1:

        show_technical = st.checkbox(
            "Show technical SQL and raw results",
            value=False,
            help=(
                "Enable this to inspect validated SQL and the "
                "underlying aggregate query results."
            ),
        )

    with control_col2:

        if st.button(
            "🗑️ Clear chat",
            use_container_width=True,
        ):

            st.session_state.chat_history = []
            st.session_state.pending_question = None
            st.rerun()

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if (
                show_technical
                and message["role"] == "assistant"
                and message.get("sql")
            ):

                with st.expander(
                    "Validated DuckDB SQL"
                ):

                    st.code(
                        message["sql"],
                        language="sql",
                    )

                    result_data = message.get("data")

                    if (
                        isinstance(result_data, pd.DataFrame)
                        and not result_data.empty
                    ):

                        st.dataframe(
                            result_data,
                            use_container_width=True,
                        )

    user_query = st.chat_input(
        "Ask your business question..."
    )

    prompt = st.session_state.pending_question

    if prompt is not None:

        st.session_state.pending_question = None

    elif user_query:

        prompt = user_query

    if prompt:

        st.session_state.chat_history.append({
            "role": "user",
            "content": prompt,
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        previous_history = (
            st.session_state.chat_history[:-1]
        )

        with st.chat_message("assistant"):

            with st.spinner(
                "Analyzing your question..."
            ):

                response = ask_data(
                    prompt,
                    history=previous_history,
                )

            answer = response.get(
                "answer",
                "I could not generate an answer.",
            )

            error = response.get("error")

            st.markdown(answer)

            if error:
                st.error(error)

            if (
                show_technical
                and response.get("sql")
            ):

                with st.expander(
                    "Validated DuckDB SQL",
                    expanded=True,
                ):

                    st.code(
                        response["sql"],
                        language="sql",
                    )

                    result_data = response.get("data")

                    if (
                        isinstance(result_data, pd.DataFrame)
                        and not result_data.empty
                    ):

                        st.dataframe(
                            result_data,
                            use_container_width=True,
                        )

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sql": response.get("sql"),
            "data": response.get("data"),
        })

        st.session_state.chat_history = (
            st.session_state.chat_history[-12:]
        )

        st.rerun()
