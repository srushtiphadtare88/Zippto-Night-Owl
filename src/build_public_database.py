
from pathlib import Path
import duckdb


# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

PRIVATE_DB_PATH = PROJECT_DIR / "data" / "zippto_clean.duckdb"
PUBLIC_DB_PATH = PROJECT_DIR / "data" / "zippto_public.duckdb"

MIN_GROUP_ORDERS = 10


# =========================================================
# 2. CONNECTION
# =========================================================

def get_public_connection():

    PUBLIC_DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    return duckdb.connect(str(PUBLIC_DB_PATH))


def attach_private_database(public_con):

    if not PRIVATE_DB_PATH.exists():

        raise FileNotFoundError(
            f"Private database not found: {PRIVATE_DB_PATH}"
        )

    private_path = str(PRIVATE_DB_PATH).replace("\\", "/")

    public_con.execute(
        f"ATTACH '{private_path}' AS private_db (READ_ONLY)"
    )

    print("Private database attached in read-only mode.")


# =========================================================
# 3. BUILD WEEKLY CITY METRICS
# =========================================================

def build_weekly_city_metrics(public_con):

    print("Building weekly city metrics...")

    public_con.execute(f"""

        CREATE OR REPLACE TABLE city_weekly_metrics AS

        SELECT

            city,
            week_num,
            order_hour_ist,
            is_night,
            experiment_group,

            COUNT(*) AS orders,

            SUM(gmv) AS gross_gmv,
            SUM(net_gmv) AS net_gmv,
            AVG(gmv) AS aov,

            SUM(
                CASE
                    WHEN is_on_time THEN 1
                    ELSE 0
                END
            ) AS on_time_orders,

            SUM(net_revenue_after_refund)
                AS total_net_revenue,

            SUM(rider_cost_per_order)
                AS total_rider_cost,

            SUM(packaging_cost)
                AS total_packaging_cost,

            SUM(cm_before_store_after_refund)
                AS total_variable_cm

        FROM private_db.delivered_orders

        GROUP BY
            city,
            week_num,
            order_hour_ist,
            is_night,
            experiment_group

        HAVING COUNT(*) >= {MIN_GROUP_ORDERS}

    """)

    row_count = public_con.execute(
        "SELECT COUNT(*) FROM city_weekly_metrics"
    ).fetchone()[0]

    print(
        f"Weekly city metrics created: {row_count:,} rows"
    )


# =========================================================
# 4. BUILD ANONYMOUS STORE METRICS
# =========================================================

def build_store_metrics(public_con):

    print("Building anonymous store metrics...")

    public_con.execute(f"""

        CREATE OR REPLACE TABLE store_weekly_metrics AS

        WITH store_labels AS (

            SELECT

                city,
                store_id,
                night_enabled,

                ROW_NUMBER() OVER (
                    PARTITION BY city
                    ORDER BY store_id
                ) AS store_number

            FROM private_db.stores

        ),

        store_data AS (

            SELECT

                s.city,
                s.store_number,
                s.night_enabled,

                d.week_num,
                d.order_hour_ist,
                d.is_night,
                d.experiment_group,

                COUNT(d.order_id) AS orders,

                SUM(d.net_gmv) AS net_gmv,

                AVG(d.gmv) AS aov,

                SUM(
                    CASE
                        WHEN d.is_on_time THEN 1
                        ELSE 0
                    END
                ) AS on_time_orders,

                SUM(
                    d.cm_before_store_after_refund
                ) AS variable_cm

            FROM store_labels s

            INNER JOIN private_db.delivered_orders d

                ON s.store_id = d.store_id

            GROUP BY

                s.city,
                s.store_number,
                s.night_enabled,

                d.week_num,
                d.order_hour_ist,
                d.is_night,
                d.experiment_group

        )

        SELECT

            city,

            'Store ' || CAST(store_number AS VARCHAR)
                AS store_label,

            night_enabled,

            week_num,
            order_hour_ist,
            is_night,
            experiment_group,

            orders,

            ROUND(net_gmv, 2) AS net_gmv,

            ROUND(aov, 2) AS aov,

            on_time_orders,

            ROUND(variable_cm, 2) AS variable_cm

        FROM store_data

        WHERE orders >= {MIN_GROUP_ORDERS}

    """)

    row_count = public_con.execute(
        "SELECT COUNT(*) FROM store_weekly_metrics"
    ).fetchone()[0]

    print(
        f"Anonymous store metrics created: {row_count:,} rows"
    )


# =========================================================
# 5. BUILD WEEKLY EXPERIMENT METRICS
# =========================================================

def build_experiment_weekly_metrics(public_con):

    print("Building weekly experiment metrics...")

    public_con.execute("""

        CREATE OR REPLACE TABLE experiment_weekly_metrics AS

        WITH weeks AS (

            SELECT UNNEST(
                RANGE(9, 17)
            ) AS week_num

        ),

        assigned_users AS (

            SELECT
                c.city,
                e.customer_id,
                e.experiment_group

            FROM private_db.experiment_assignment e

            INNER JOIN private_db.customers c
                ON e.customer_id = c.customer_id

        ),

        user_week_grid AS (

            SELECT
                a.city,
                a.customer_id,
                a.experiment_group,
                w.week_num

            FROM assigned_users a
            CROSS JOIN weeks w

        ),

        weekly_orders AS (

            SELECT
                customer_id,
                week_num,
                COUNT(*) AS night_orders

            FROM private_db.delivered_orders

            WHERE
                is_post_launch = TRUE
                AND is_night = TRUE

            GROUP BY
                customer_id,
                week_num

        )

        SELECT

            g.city,
            g.week_num,
            g.experiment_group,

            COUNT(*) AS assigned_users,

            SUM(
                COALESCE(o.night_orders, 0)
            ) AS night_orders,

            ROUND(
                SUM(COALESCE(o.night_orders, 0))
                / COUNT(*),
                4
            ) AS orders_per_user

        FROM user_week_grid g

        LEFT JOIN weekly_orders o

            ON g.customer_id = o.customer_id
            AND g.week_num = o.week_num

        GROUP BY
            g.city,
            g.week_num,
            g.experiment_group

        HAVING COUNT(*) >= 10

    """)

    row_count = public_con.execute(
        "SELECT COUNT(*) FROM experiment_weekly_metrics"
    ).fetchone()[0]

    print(
        f"Weekly experiment metrics created: {row_count:,} rows"
    )

# =========================================================
# 5. VALIDATE PUBLIC DATABASE
# =========================================================

def validate_public_database(public_con):

    print("Validating public database...")

    tables = public_con.execute(
        "SHOW TABLES"
    ).fetchall()

    table_names = {
        row[0] for row in tables
    }

    expected_tables = {
        "city_weekly_metrics",
        "store_weekly_metrics",
        "experiment_weekly_metrics"
    }

    if table_names != expected_tables:

        raise RuntimeError(
            f"Unexpected public tables: {table_names}"
        )

    forbidden_columns = {
        "customer_id",
        "order_id",
        "rider_id",
        "store_id"
    }

    for table in expected_tables:

        columns = public_con.execute(
            f"DESCRIBE {table}"
        ).fetchdf()

        column_names = set(
            columns["column_name"].tolist()
        )

        exposed_columns = (
            column_names & forbidden_columns
        )

        if exposed_columns:

            raise RuntimeError(
                f"Sensitive columns found in {table}: "
                f"{exposed_columns}"
            )

    # Validate order thresholds in business tables.

    for table in [
        "city_weekly_metrics",
        "store_weekly_metrics"
    ]:

        small_groups = public_con.execute(
            f"""
            SELECT COUNT(*)
            FROM {table}
            WHERE orders < {MIN_GROUP_ORDERS}
            """
        ).fetchone()[0]

        if small_groups:

            raise RuntimeError(
                f"{table} contains groups below "
                f"{MIN_GROUP_ORDERS} orders."
            )

    # Validate minimum assigned-user threshold.

    small_experiment_groups = public_con.execute(
        f"""
        SELECT COUNT(*)
        FROM experiment_weekly_metrics
        WHERE assigned_users < {MIN_GROUP_ORDERS}
        """
    ).fetchone()[0]

    if small_experiment_groups:

        raise RuntimeError(
            "Experiment table contains groups "
            "below the assigned-user threshold."
        )

    # Check anonymous store labels.

    invalid_labels = public_con.execute("""

        SELECT COUNT(*)
        FROM store_weekly_metrics
        WHERE store_label NOT LIKE 'Store %'

    """).fetchone()[0]

    if invalid_labels:

        raise RuntimeError(
            "Invalid anonymous store labels found."
        )

    print("All three public tables passed validation.")

    print(
        "No direct customer, order, rider or store IDs found."
    )

    print(
        "Published business groups meet the 10-order threshold."
    )

    print(
        "Experiment groups meet the 10-assigned-user threshold."
    )


# =========================================================
# 6. MAIN FUNCTION
# =========================================================

def main():

    print(
        "\nStarting public database preparation..."
    )

    public_con = get_public_connection()

    try:

        attach_private_database(public_con)

        build_weekly_city_metrics(public_con)

        build_store_metrics(public_con)

        build_experiment_weekly_metrics(public_con)
        public_con.execute(
            "DETACH private_db"
        )

        validate_public_database(public_con)

        print(
            "\nPublic database preparation completed successfully."
        )

    finally:

        public_con.close()


# =========================================================
# 7. RUN SCRIPT
# =========================================================

if __name__ == "__main__":

    main()
