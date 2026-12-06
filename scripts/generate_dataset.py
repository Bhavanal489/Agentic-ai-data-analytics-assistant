"""Deterministic synthetic e-commerce dataset generator and SQLite loader."""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    DB_PATH,
    DEFAULT_SEED,
    GENERATED_DIR,
    INTERNAL_TABLE_PREFIX,
    QUALITY_TEST_CSV,
    QUALITY_TEST_TABLE,
    SYNTHETIC_TABLES,
)
from database import init_app_metadata_tables, rw_session

CITIES_STATES = [
    ("Bengaluru", "Karnataka"),
    ("Mumbai", "Maharashtra"),
    ("New Delhi", "Delhi"),
    ("Hyderabad", "Telangana"),
    ("Pune", "Maharashtra"),
    ("Chennai", "Tamil Nadu"),
    ("Kolkata", "West Bengal"),
    ("Ahmedabad", "Gujarat"),
    ("Jaipur", "Rajasthan"),
    ("Kochi", "Kerala"),
    ("Chandigarh", "Chandigarh"),
    ("Lucknow", "Uttar Pradesh"),
]

FIRST_NAMES = [
    "Aarav", "Ananya", "Vihaan", "Diya", "Aditya", "Ishita", "Rohan", "Meera",
    "Karthik", "Sneha", "Siddharth", "Pooja", "Nikhil", "Kavya", "Arjun", "Riya",
    "Vikram", "Neha", "Pranav", "Shreya", "Rahul", "Tanvi", "Varun", "Aditi",
]

LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Reddy", "Nair", "Iyer", "Gupta", "Mehta",
    "Kulkarni", "Joshi", "Singh", "Bhat", "Rao", "Das", "Malhotra", "Kapoor",
]

SELLER_PREFIXES = [
    "Apex", "Nova", "Vertex", "Prime", "Zenith", "Urban", "Metro", "Crest",
    "Aura", "Pulse", "Summit", "Horizon", "Nimbus", "Beacon", "Vanguard",
]

SELLER_SUFFIXES = ["Retail", "Commerce", "Traders", "Hub", "Direct", "Mart"]

CATEGORY_CATALOG: dict[str, list[tuple[str, float, float]]] = {
    "Electronics": [
        ("Wireless Noise-Canceling Headphones", 3499.0, 6999.0),
        ("Smart Fitness Watch Pro", 2999.0, 5499.0),
        ("USB-C Mechanical Keyboard", 2499.0, 4499.0),
        ("27-Inch Full HD Monitor", 11999.0, 16999.0),
        ("Portable SSD 1TB", 5999.0, 8999.0),
        ("Bluetooth Smart Speaker", 1999.0, 3999.0),
        ("Ergonomic Wireless Mouse", 899.0, 1799.0),
        ("65W GaN Fast Charger", 1299.0, 2199.0),
        ("1080p Webcam with Ring Light", 1799.0, 2999.0),
        ("Tablet Stand Aluminum", 699.0, 1299.0),
    ],
    "Home & Kitchen": [
        ("Air Fryer 4.5L Digital", 4299.0, 6499.0),
        ("Stainless Steel Vacuum Flask", 599.0, 999.0),
        ("Espresso Coffee Maker", 5499.0, 8999.0),
        ("Non-Stick Ceramic Cookware Set", 2499.0, 4299.0),
        ("HEPA Air Purifier Compact", 6999.0, 9999.0),
        ("Memory Foam Orthopaedic Pillow", 1199.0, 1899.0),
        ("Electric Kettle 1.5L", 999.0, 1599.0),
        ("Cotton Percale Bedsheet Queen", 1499.0, 2499.0),
        ("Smart LED Desk Lamp", 1099.0, 1999.0),
        ("Spice Rack Organiser 12-Jar", 799.0, 1399.0),
    ],
    "Fashion": [
        ("Classic Denim Jacket", 1999.0, 3299.0),
        ("Breathable Running Sneakers", 2499.0, 4499.0),
        ("Slim Fit Chino Trousers", 1299.0, 2199.0),
        ("Polarized Aviator Sunglasses", 899.0, 1699.0),
        ("Genuine Leather Laptop Backpack", 2799.0, 4999.0),
        ("Merino Blend Crewneck Sweater", 1799.0, 2999.0),
        ("Cotton Linen Casual Shirt", 999.0, 1799.0),
        ("Minimalist Analog Wristwatch", 2199.0, 3999.0),
        ("Waterproof Windcheater Jacket", 1699.0, 2899.0),
        ("Travel Duffle Bag 40L", 1499.0, 2599.0),
    ],
    "Sports & Fitness": [
        ("Adjustable Dumbbell Pair 20kg", 3499.0, 5499.0),
        ("TPE Non-Slip Yoga Mat 6mm", 799.0, 1399.0),
        ("Resistance Bands Set of 5", 599.0, 1099.0),
        ("Insulated Sports Hydration Bottle", 499.0, 899.0),
        ("Carbon Badminton Racket", 1599.0, 2999.0),
        ("Skipping Rope Ball Bearing", 399.0, 699.0),
        ("Foam Roller Muscle Recovery", 699.0, 1199.0),
        ("Cycling Helmet Matte Black", 1499.0, 2499.0),
        ("Gym Duffel with Shoe Pocket", 1199.0, 1999.0),
        ("Digital Jump Counter Mat", 899.0, 1499.0),
    ],
    "Books & Media": [
        ("Designing Data-Intensive Systems", 799.0, 1299.0),
        ("Applied Python & SQL Handbook", 599.0, 999.0),
        ("Clean Software Architecture", 699.0, 1199.0),
        ("Statistical Thinking Workbook", 549.0, 899.0),
        ("Modern AI Engineering Patterns", 749.0, 1199.0),
        ("Product Analytics Field Guide", 499.0, 849.0),
        ("Hardcover Dot-Grid Journal", 349.0, 599.0),
        ("Algorithm Design Manual", 899.0, 1399.0),
        ("Business Strategy Casebook", 449.0, 799.0),
        ("Cloud Architecture Reference", 699.0, 1099.0),
    ],
    "Beauty & Personal Care": [
        ("Vitamin C Brightening Serum", 599.0, 999.0),
        ("Electric Sonic Toothbrush", 1499.0, 2499.0),
        ("Niacinamide Daily Moisturizer", 449.0, 799.0),
        ("Ionic Hair Dryer 1800W", 1799.0, 2999.0),
        ("Beard Trimmer Precision Kit", 1299.0, 2199.0),
        ("SPF 50 Mineral Sunscreen", 499.0, 849.0),
        ("Hyaluronic Hydrating Cleanser", 399.0, 699.0),
        ("Aromatherapy Essential Oil Set", 799.0, 1299.0),
        ("Keratin Repair Hair Mask", 549.0, 949.0),
        ("Travel Grooming Organizer", 699.0, 1199.0),
    ],
    "Toys & Games": [
        ("STEM Robotics Building Kit", 1999.0, 3499.0),
        ("Magnetic Wooden Chess Set", 899.0, 1599.0),
        ("1000-Piece World Map Puzzle", 599.0, 999.0),
        ("Strategy Family Board Game", 1199.0, 1999.0),
        ("Remote Control Stunt Car", 1499.0, 2499.0),
        ("3D Printing Pen Starter Kit", 1699.0, 2799.0),
        ("Solar System Planetarium Model", 799.0, 1299.0),
        ("Magnetic Tile Building 60-Pc", 1399.0, 2299.0),
        ("Speed Cube 3x3 Pro", 399.0, 699.0),
        ("Acrylic Art Studio Box", 999.0, 1699.0),
    ],
    "Office Supplies": [
        ("Laptop Riser Cooling Stand", 899.0, 1499.0),
        ("Executive Gel Pen Pack of 10", 299.0, 499.0),
        ("A4 Printer Paper 500 Sheets", 349.0, 549.0),
        ("Magnetic Whiteboard 3x2 Ft", 1299.0, 2199.0),
        ("Desk Cable Management Tray", 499.0, 899.0),
        ("Faux Leather Desk Mat", 599.0, 999.0),
        ("Document Shredder Mini", 2499.0, 3999.0),
        ("Label Maker Handheld", 1499.0, 2399.0),
        ("Mesh Back Support Cushion", 799.0, 1299.0),
        ("Acrylic Monitor Memo Board", 349.0, 599.0),
    ],
}

PAYMENT_TYPES = ["credit_card", "upi", "debit_card", "net_banking", "wallet"]
PAYMENT_WEIGHTS = [0.34, 0.36, 0.14, 0.10, 0.06]


def generate_clean_dataframes(
    seed: int = DEFAULT_SEED,
    n_customers: int = 360,
    n_sellers: int = 30,
    n_orders: int = 1200,
) -> dict[str, pd.DataFrame]:
    """Generate 6 clean, referentially intact synthetic e-commerce DataFrames."""
    rng = np.random.default_rng(seed)

    start_date = date(2024, 1, 1)
    end_date = date(2025, 12, 31)
    total_days = (end_date - start_date).days

    # 1. Customers
    city_weights = np.array([0.18, 0.17, 0.15, 0.11, 0.09, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.02])
    customers_rows: list[dict[str, Any]] = []
    for idx in range(1, n_customers + 1):
        city, state = CITIES_STATES[int(rng.choice(len(CITIES_STATES), p=city_weights))]
        fname = FIRST_NAMES[int(rng.integers(0, len(FIRST_NAMES)))]
        lname = LAST_NAMES[int(rng.integers(0, len(LAST_NAMES)))]
        signup_offset = int(rng.integers(0, max(1, total_days - 30)))
        signup_dt = date(2023, 6, 1) + timedelta(days=signup_offset)
        customers_rows.append(
            {
                "customer_id": f"CUST_{idx:04d}",
                "customer_name": f"{fname} {lname}",
                "city": city,
                "state": state,
                "signup_date": signup_dt.isoformat(),
            }
        )
    customers_df = pd.DataFrame(customers_rows)

    # 2. Sellers
    sellers_rows: list[dict[str, Any]] = []
    for idx in range(1, n_sellers + 1):
        city, state = CITIES_STATES[int(rng.integers(0, len(CITIES_STATES)))]
        prefix = SELLER_PREFIXES[(idx - 1) % len(SELLER_PREFIXES)]
        suffix = SELLER_SUFFIXES[((idx - 1) // len(SELLER_PREFIXES)) % len(SELLER_SUFFIXES)]
        sellers_rows.append(
            {
                "seller_id": f"SELL_{idx:03d}",
                "seller_name": f"{prefix} {suffix} {idx}",
                "city": city,
                "state": state,
            }
        )
    sellers_df = pd.DataFrame(sellers_rows)

    # 3. Products (80 products, 10 per category)
    products_rows: list[dict[str, Any]] = []
    prod_counter = 1
    for category, items in CATEGORY_CATALOG.items():
        for name, low_p, high_p in items:
            price = round(float(rng.uniform(low_p, high_p)), 2)
            # Bias some top sellers slightly so seller revenue ranking has clear leaders
            seller_idx = int(rng.choice(n_sellers)) + 1
            products_rows.append(
                {
                    "product_id": f"PROD_{prod_counter:03d}",
                    "product_name": name,
                    "category": category,
                    "price": price,
                    "seller_id": f"SELL_{seller_idx:03d}",
                }
            )
            prod_counter += 1
    products_df = pd.DataFrame(products_rows)

    # 4. Orders (1,200+ orders with seasonal spikes and category trends)
    # Build weighted customer selection (power-law repeat customers)
    cust_raw_weights = rng.pareto(1.8, size=n_customers) + 0.5
    cust_probs = cust_raw_weights / cust_raw_weights.sum()

    # Build day probabilities with two genuine promotional spike dates
    day_offsets = np.arange(total_days + 1)
    day_probs = np.ones_like(day_offsets, dtype=float)
    spike_1 = (date(2024, 11, 29) - start_date).days
    spike_2 = (date(2025, 10, 20) - start_date).days
    day_probs[spike_1] = 18.0
    day_probs[spike_2] = 22.0
    # Slight Q4 uplift
    for offset in day_offsets:
        d = start_date + timedelta(days=int(offset))
        if d.month in (10, 11, 12):
            day_probs[offset] *= 1.35
    day_probs = day_probs / day_probs.sum()

    statuses = ["delivered", "shipped", "processing", "cancelled"]
    status_probs = [0.78, 0.10, 0.05, 0.07]

    orders_rows: list[dict[str, Any]] = []
    cust_signup_map = dict(zip(customers_df["customer_id"], customers_df["signup_date"]))

    for idx in range(1, n_orders + 1):
        cust_id = str(rng.choice(customers_df["customer_id"].values, p=cust_probs))
        signup_dt = date.fromisoformat(cust_signup_map[cust_id])
        offset = int(rng.choice(day_offsets, p=day_probs))
        ord_dt = start_date + timedelta(days=offset)
        if ord_dt < signup_dt:
            ord_dt = signup_dt + timedelta(days=int(rng.integers(1, 30)))
            if ord_dt > end_date:
                ord_dt = end_date

        status = str(rng.choice(statuses, p=status_probs))
        orders_rows.append(
            {
                "order_id": f"ORD_{idx:05d}",
                "customer_id": cust_id,
                "order_date": ord_dt.isoformat(),
                "order_status": status,
            }
        )
    orders_df = pd.DataFrame(orders_rows)

    # 5. Order Items (time-aware category selection so Books & Media and Office Supplies decline in 2025)
    early_cat_weights = {
        "Electronics": 0.17,
        "Home & Kitchen": 0.15,
        "Fashion": 0.15,
        "Sports & Fitness": 0.12,
        "Books & Media": 0.16,
        "Beauty & Personal Care": 0.09,
        "Toys & Games": 0.06,
        "Office Supplies": 0.10,
    }
    late_cat_weights = {
        "Electronics": 0.25,
        "Home & Kitchen": 0.21,
        "Fashion": 0.18,
        "Sports & Fitness": 0.15,
        "Books & Media": 0.03,
        "Beauty & Personal Care": 0.09,
        "Toys & Games": 0.06,
        "Office Supplies": 0.03,
    }

    prod_ids = products_df["product_id"].values
    prod_cats = products_df["category"].values
    prod_price_map = dict(zip(products_df["product_id"], products_df["price"]))

    early_probs = np.array([early_cat_weights[c] for c in prod_cats], dtype=float)
    early_probs /= early_probs.sum()
    late_probs = np.array([late_cat_weights[c] for c in prod_cats], dtype=float)
    late_probs /= late_probs.sum()

    order_items_rows: list[dict[str, Any]] = []
    order_totals: dict[str, float] = {}
    item_counter = 1

    for row in orders_rows:
        oid = row["order_id"]
        ord_dt = date.fromisoformat(row["order_date"])
        probs = early_probs if ord_dt < date(2025, 1, 1) else late_probs

        n_items = int(rng.choice([1, 2, 3, 4], p=[0.48, 0.30, 0.15, 0.07]))
        chosen_products = rng.choice(prod_ids, size=n_items, replace=False, p=probs)
        order_sum = 0.0

        for pid in chosen_products:
            pid_str = str(pid)
            qty = int(rng.choice([1, 2, 3, 4], p=[0.66, 0.22, 0.08, 0.04]))
            unit_price = float(prod_price_map[pid_str])
            line_total = round(qty * unit_price, 2)
            order_sum += line_total
            order_items_rows.append(
                {
                    "order_item_id": f"ITEM_{item_counter:05d}",
                    "order_id": oid,
                    "product_id": pid_str,
                    "quantity": qty,
                    "unit_price": unit_price,
                }
            )
            item_counter += 1

        order_totals[oid] = round(order_sum, 2)

    order_items_df = pd.DataFrame(order_items_rows)

    # 6. Payments (consistent with order_totals; ~10% split into 2 payments)
    payments_rows: list[dict[str, Any]] = []
    pay_counter = 1
    for row in orders_rows:
        oid = row["order_id"]
        total_val = order_totals[oid]
        is_split = float(rng.random()) < 0.10 and total_val >= 200.0
        if is_split:
            p1_val = round(total_val * 0.6, 2)
            p2_val = round(total_val - p1_val, 2)
            types = rng.choice(PAYMENT_TYPES, size=2, replace=False, p=PAYMENT_WEIGHTS)
            for p_val, p_type in ((p1_val, str(types[0])), (p2_val, str(types[1]))):
                payments_rows.append(
                    {
                        "payment_id": f"PAY_{pay_counter:05d}",
                        "order_id": oid,
                        "payment_type": p_type,
                        "payment_value": p_val,
                    }
                )
                pay_counter += 1
        else:
            p_type = str(rng.choice(PAYMENT_TYPES, p=PAYMENT_WEIGHTS))
            payments_rows.append(
                {
                    "payment_id": f"PAY_{pay_counter:05d}",
                    "order_id": oid,
                    "payment_type": p_type,
                    "payment_value": total_val,
                }
            )
            pay_counter += 1

    payments_df = pd.DataFrame(payments_rows)

    return {
        "customers": customers_df,
        "sellers": sellers_df,
        "products": products_df,
        "orders": orders_df,
        "order_items": order_items_df,
        "payments": payments_df,
    }


def generate_imperfect_dataframe(seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Generate a separate intentionally imperfect dataset for data-quality testing."""
    rng = np.random.default_rng(seed + 99)
    base_rows: list[dict[str, Any]] = []
    cities = ["Bengaluru", "Mumbai", "New Delhi", "Pune", None, "Chennai", ""]
    statuses = ["delivered", "shipped", "cancelled", "DELIVERED", "unknown", None]

    for idx in range(1, 121):
        amt: Any = round(float(rng.uniform(350.0, 7500.0)), 2)
        qty: Any = int(rng.integers(1, 5))
        ord_date: Any = (date(2025, 1, 1) + timedelta(days=int(rng.integers(0, 300)))).isoformat()
        cust_id: Any = f"CUST_{int(rng.integers(1, 60)):04d}"
        city: Any = cities[int(rng.integers(0, len(cities)))]
        status: Any = statuses[int(rng.integers(0, len(statuses)))]

        # Inject controlled data quality defects
        if idx in (5, 19, 42, 77, 103):
            cust_id = None
        if idx in (11, 28, 64, 95):
            amt = None
        if idx in (8, 33, 71):
            amt = -round(float(rng.uniform(100.0, 900.0)), 2)  # invalid negative
        if idx in (14, 53):
            qty = -2  # invalid negative quantity
        if idx in (22, 88):
            amt = "N/A"  # inconsistent non-numeric string
        if idx in (37, 99):
            qty = "three"  # inconsistent type
        if idx in (45, 110):
            amt = round(float(rng.uniform(85000.0, 145000.0)), 2)  # extreme outlier
        if idx in (16, 61, 84):
            ord_date = "2025/99/99" if idx == 61 else None

        base_rows.append(
            {
                "record_id": f"DQ_{idx:04d}",
                "customer_id": cust_id,
                "city": city if city != "" else None,
                "order_date": ord_date,
                "quantity": qty,
                "amount": amt,
                "order_status": status,
            }
        )

    df = pd.DataFrame(base_rows)
    # Inject 8 exact duplicate rows
    duplicates = df.iloc[[2, 7, 15, 24, 39, 50, 68, 90]].copy()
    df = pd.concat([df, duplicates], ignore_index=True)
    return df


def save_dataframes_to_csv(
    dataframes: dict[str, pd.DataFrame],
    imperfect_df: pd.DataFrame,
    output_dir: Path = GENERATED_DIR,
    imperfect_path: Path = QUALITY_TEST_CSV,
) -> None:
    """Write all generated tables and the imperfect quality test table to CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for table_name, df in dataframes.items():
        df.to_csv(output_dir / f"{table_name}.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    imperfect_df.to_csv(imperfect_path, index=False, quoting=csv.QUOTE_MINIMAL)


def load_synthetic_into_sqlite(
    dataframes: dict[str, pd.DataFrame],
    imperfect_df: pd.DataFrame,
    db_path: Path | str = DB_PATH,
) -> None:
    """Create relational tables with PK/FK constraints and populate SQLite."""
    init_app_metadata_tables(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()

    descriptions = {
        "customers": "Synthetic demonstration customer master records.",
        "sellers": "Synthetic demonstration marketplace seller directory.",
        "products": "Synthetic demonstration product catalog linked to sellers.",
        "orders": "Synthetic demonstration customer order headers with status.",
        "order_items": "Synthetic demonstration line items linking orders and products.",
        "payments": "Synthetic demonstration payment transactions per order.",
    }

    with rw_session(db_path) as conn:
        # Disable FK checks briefly during drop/recreate of synthetic tables only
        conn.execute("PRAGMA foreign_keys = OFF;")
        for tbl in ("payments", "order_items", "orders", "products", "sellers", "customers", QUALITY_TEST_TABLE):
            conn.execute(f'DROP TABLE IF EXISTS "{tbl}";')

        conn.executescript(
            """
            CREATE TABLE customers (
                customer_id TEXT PRIMARY KEY NOT NULL,
                customer_name TEXT NOT NULL,
                city TEXT NOT NULL,
                state TEXT NOT NULL,
                signup_date TEXT NOT NULL
            );

            CREATE TABLE sellers (
                seller_id TEXT PRIMARY KEY NOT NULL,
                seller_name TEXT NOT NULL,
                city TEXT NOT NULL,
                state TEXT NOT NULL
            );

            CREATE TABLE products (
                product_id TEXT PRIMARY KEY NOT NULL,
                product_name TEXT NOT NULL,
                category TEXT NOT NULL,
                price REAL NOT NULL,
                seller_id TEXT NOT NULL,
                FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
            );

            CREATE TABLE orders (
                order_id TEXT PRIMARY KEY NOT NULL,
                customer_id TEXT NOT NULL,
                order_date TEXT NOT NULL,
                order_status TEXT NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
            );

            CREATE TABLE order_items (
                order_item_id TEXT PRIMARY KEY NOT NULL,
                order_id TEXT NOT NULL,
                product_id TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                unit_price REAL NOT NULL,
                FOREIGN KEY (order_id) REFERENCES orders(order_id),
                FOREIGN KEY (product_id) REFERENCES products(product_id)
            );

            CREATE TABLE payments (
                payment_id TEXT PRIMARY KEY NOT NULL,
                order_id TEXT NOT NULL,
                payment_type TEXT NOT NULL,
                payment_value REAL NOT NULL,
                FOREIGN KEY (order_id) REFERENCES orders(order_id)
            );
            """
        )

        # Insert in parent-to-child order
        for table_name in SYNTHETIC_TABLES:
            df = dataframes[table_name]
            cols = list(df.columns)
            placeholders = ", ".join(["?"] * len(cols))
            col_sql = ", ".join([f'"{c}"' for c in cols])
            conn.executemany(
                f'INSERT INTO "{table_name}" ({col_sql}) VALUES ({placeholders});',
                df.itertuples(index=False, name=None),
            )
            conn.execute(
                f"""
                INSERT INTO {INTERNAL_TABLE_PREFIX}dataset_metadata
                    (table_name, source_type, original_filename, row_count, column_count, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(table_name) DO UPDATE SET
                    source_type=excluded.source_type,
                    original_filename=excluded.original_filename,
                    row_count=excluded.row_count,
                    column_count=excluded.column_count,
                    description=excluded.description,
                    updated_at=excluded.updated_at;
                """,
                (
                    table_name,
                    "synthetic",
                    f"{table_name}.csv",
                    int(len(df)),
                    int(len(df.columns)),
                    descriptions[table_name],
                    now_iso,
                    now_iso,
                ),
            )

        # Store separate imperfect dataset as TEXT columns to preserve injected type inconsistencies
        conn.execute(
            f"""
            CREATE TABLE "{QUALITY_TEST_TABLE}" (
                record_id TEXT,
                customer_id TEXT,
                city TEXT,
                order_date TEXT,
                quantity TEXT,
                amount TEXT,
                order_status TEXT
            );
            """
        )
        imp_records = [
            tuple(None if pd.isna(val) else str(val) for val in row)
            for row in imperfect_df.itertuples(index=False, name=None)
        ]
        conn.executemany(
            f'INSERT INTO "{QUALITY_TEST_TABLE}" (record_id, customer_id, city, order_date, quantity, amount, order_status) VALUES (?, ?, ?, ?, ?, ?, ?);',
            imp_records,
        )
        conn.execute(
            f"""
            INSERT INTO {INTERNAL_TABLE_PREFIX}dataset_metadata
                (table_name, source_type, original_filename, row_count, column_count, description, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(table_name) DO UPDATE SET
                source_type=excluded.source_type,
                original_filename=excluded.original_filename,
                row_count=excluded.row_count,
                column_count=excluded.column_count,
                description=excluded.description,
                updated_at=excluded.updated_at;
            """,
            (
                QUALITY_TEST_TABLE,
                "quality_test",
                QUALITY_TEST_CSV.name,
                int(len(imperfect_df)),
                int(len(imperfect_df.columns)),
                "Intentionally imperfect dataset for data-quality testing (missing values, duplicates, negatives, outliers, type errors).",
                now_iso,
                now_iso,
            ),
        )
        conn.execute("PRAGMA foreign_keys = ON;")


def generate_and_load_all(
    seed: int = DEFAULT_SEED,
    db_path: Path | str = DB_PATH,
    output_dir: Path = GENERATED_DIR,
    imperfect_path: Path = QUALITY_TEST_CSV,
) -> dict[str, int]:
    """Generate clean + imperfect synthetic datasets, export CSVs, and populate SQLite."""
    dataframes = generate_clean_dataframes(seed=seed)
    imperfect_df = generate_imperfect_dataframe(seed=seed)
    save_dataframes_to_csv(
        dataframes,
        imperfect_df,
        output_dir=output_dir,
        imperfect_path=imperfect_path,
    )
    load_synthetic_into_sqlite(dataframes, imperfect_df, db_path=db_path)

    counts = {name: int(len(df)) for name, df in dataframes.items()}
    counts[QUALITY_TEST_TABLE] = int(len(imperfect_df))
    return counts


if __name__ == "__main__":
    summary = generate_and_load_all()
    print("Generated synthetic dataset:", summary)
