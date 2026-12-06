"""SQLGlot-based AST parsing and read-only SQL security validator."""

from __future__ import annotations

import re
import sqlglot
from sqlglot import exp

from config import INTERNAL_TABLE_PREFIX, MAX_QUERY_ROWS
from models import SQLValidationResult

# Build tuple of forbidden sqlglot expression types safely across sqlglot versions
_FORBIDDEN_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Alter",
    "Create",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Transaction",
    "Commit",
    "Rollback",
    "Merge",
    "Grant",
    "Revoke",
    "TruncateTable",
    "Use",
    "Set",
    "LoadData",
    "Copy",
)
FORBIDDEN_EXPRESSIONS: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name) for name in _FORBIDDEN_NODE_NAMES if hasattr(exp, name)
)

ALLOWED_TOP_LEVEL: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name)
    for name in ("Select", "Union", "Intersect", "Except", "Subquery")
    if hasattr(exp, name)
)

_FORBIDDEN_KEYWORDS_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM|REINDEX|ANALYZE|TRIGGER|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)


def strip_markdown_sql_fences(sql: str) -> str:
    """Clean leading/trailing markdown code fences if an LLM includes them."""
    cleaned = sql.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:sql|sqlite)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def validate_sql(
    sql: str,
    max_rows: int = MAX_QUERY_ROWS,
    allowed_tables: set[str] | None = None,
    allow_internal_tables: bool = False,
) -> SQLValidationResult:
    """Parse and strictly validate that SQL is a single read-only SELECT/WITH query."""
    cleaned = strip_markdown_sql_fences(sql)
    if not cleaned:
        return SQLValidationResult(is_valid=False, error_message="SQL query is empty.")

    # Parse via SQLGlot SQLite dialect
    try:
        parsed_list = sqlglot.parse(cleaned, read="sqlite")
    except sqlglot.errors.ParseError as exc:
        return SQLValidationResult(
            is_valid=False,
            error_message=f"SQL syntax error: {exc}",
        )

    # Filter out None entries caused by trailing semicolons, then enforce single statement
    non_empty = [stmt for stmt in parsed_list if stmt is not None]
    if len(non_empty) == 0:
        return SQLValidationResult(is_valid=False, error_message="No executable SQL statement found.")
    if len(non_empty) > 1:
        return SQLValidationResult(
            is_valid=False,
            error_message="Multiple SQL statements are not permitted. Only a single SELECT query is allowed.",
        )

    stmt = non_empty[0]

    # Top-level statement must be SELECT / set operation (with optional WITH CTEs)
    if not isinstance(stmt, ALLOWED_TOP_LEVEL):
        return SQLValidationResult(
            is_valid=False,
            statement_type=type(stmt).__name__,
            error_message=f"Disallowed SQL statement type '{type(stmt).__name__}'. Only read-only SELECT / WITH queries are permitted.",
        )

    # Walk entire AST to block any nested write/DDL/admin/pragma/attach nodes
    for node in stmt.walk():
        if isinstance(node, FORBIDDEN_EXPRESSIONS):
            return SQLValidationResult(
                is_valid=False,
                statement_type=type(node).__name__,
                error_message=f"Forbidden SQL operation detected: {type(node).__name__}.",
            )
        # Block SQLite system metadata tables (sqlite_master, sqlite_schema, etc.) or pragma functions
        if isinstance(node, exp.Anonymous) and str(node.name).lower().startswith("pragma"):
            return SQLValidationResult(
                is_valid=False,
                error_message="PRAGMA function calls are not permitted.",
            )

    # Collect referenced physical tables (excluding CTE aliases)
    cte_names = {
        cte.alias_or_name.lower()
        for cte in stmt.find_all(exp.CTE)
        if cte.alias_or_name
    }
    referenced_tables: list[str] = []
    for table_node in stmt.find_all(exp.Table):
        tbl_name = table_node.name
        if not tbl_name:
            continue
        lower_name = tbl_name.lower()
        if lower_name in cte_names:
            continue
        if lower_name.startswith("sqlite_"):
            return SQLValidationResult(
                is_valid=False,
                error_message=f"Access to SQLite system table '{tbl_name}' is not permitted.",
            )
        if not allow_internal_tables and lower_name.startswith(INTERNAL_TABLE_PREFIX):
            return SQLValidationResult(
                is_valid=False,
                error_message=f"Access to internal application table '{tbl_name}' is not permitted.",
            )
        if tbl_name not in referenced_tables:
            referenced_tables.append(tbl_name)

    if allowed_tables is not None:
        allowed_lower = {t.lower() for t in allowed_tables}
        missing = [t for t in referenced_tables if t.lower() not in allowed_lower]
        if missing:
            return SQLValidationResult(
                is_valid=False,
                referenced_tables=referenced_tables,
                error_message=f"Unknown or inaccessible table(s): {', '.join(missing)}.",
            )

    # Secondary defense: verify no forbidden write/admin keyword appears as an unquoted SQL token
    # Strip string literals before keyword check to allow words like 'deleted' or 'update' in string constants
    no_strings = re.sub(r"'(?:''|[^'])*'", "''", cleaned)
    no_strings = re.sub(r'"(?:""|[^"])*"', '""', no_strings)
    kw_match = _FORBIDDEN_KEYWORDS_PATTERN.search(no_strings)
    if kw_match:
        return SQLValidationResult(
            is_valid=False,
            error_message=f"Disallowed SQL keyword '{kw_match.group(1).upper()}' detected.",
        )

    # Enforce maximum LIMIT cleanly via AST
    limit_applied = False
    existing_limit = stmt.args.get("limit")
    if existing_limit is None:
        stmt = stmt.limit(max_rows)
        limit_applied = True
    else:
        limit_expr = existing_limit.expression
        if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
            try:
                if int(limit_expr.this) > max_rows:
                    stmt = stmt.limit(max_rows)
                    limit_applied = True
            except ValueError:
                stmt = stmt.limit(max_rows)
                limit_applied = True

    normalized_sql = stmt.sql(dialect="sqlite")
    return SQLValidationResult(
        is_valid=True,
        normalized_sql=normalized_sql,
        statement_type=type(stmt).__name__,
        referenced_tables=referenced_tables,
        limit_applied=limit_applied,
    )
