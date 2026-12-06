"""Dataset Manager page: Synthetic dataset controls, multi-CSV upload, and reference docs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import MAX_UPLOAD_SIZE_MB, QUALITY_TEST_TABLE, SYNTHETIC_TABLES
from scripts.generate_dataset import generate_and_load_all
from services.dataset_service import (
    delete_uploaded_table,
    import_dataframe_to_sqlite,
    list_datasets_with_metadata,
    parse_csv_bytes,
    profile_uploaded_dataframe,
    sanitize_table_name,
    table_exists,
    validate_csv_upload,
)
from services.doc_retrieval_service import (
    delete_reference_document,
    list_reference_documents,
    save_reference_document,
)
from tools.profiling_tool import quality_report_to_dataframe

st.caption(
    "Built-in synthetic tables are kept separate from user-uploaded CSV datasets. Supports multi-file relational imports such as Olist."
)

# Section 1: Active Tables Overview
with st.container(border=True):
    st.subheader("Registered database tables")
    records = list_datasets_with_metadata()
    if records:
        meta_df = pd.DataFrame(records)
        st.dataframe(
            meta_df,
            width="stretch",
            hide_index=True,
            alt="Summary of synthetic, quality-test, and user-uploaded SQLite tables",
        )

    # Synthetic Dataset Regeneration with Confirmation
    with st.expander("Regenerate built-in synthetic dataset", expanded=False):
        st.warning(
            "Regenerating resets the 6 synthetic demonstration tables and the dq_imperfect_orders test table using a seed. User-uploaded tables are preserved.",
            title="Confirmation required",
        )
        col_seed, col_confirm, col_btn = st.columns([1.0, 1.4, 1.0], vertical_alignment="bottom")
        with col_seed:
            seed_val = st.number_input("Random seed", min_value=1, max_value=99999, value=42, step=1)
        with col_confirm:
            confirm_regen = st.checkbox(
                "I confirm resetting the synthetic demonstration tables",
                value=False,
                key="confirm_regen_cb",
            )
        with col_btn:
            if st.button(
                "Regenerate dataset",
                icon=":material/refresh:",
                disabled=not confirm_regen,
                width="stretch",
            ):
                with st.spinner("Regenerating synthetic CSVs and SQLite tables..."):
                    counts = generate_and_load_all(seed=int(seed_val))
                st.success(f"Regenerated synthetic dataset: {counts}")
                st.rerun()

# Section 2: Multi-CSV Upload & Profiling
with st.container(border=True):
    st.subheader("Upload custom CSV datasets")
    st.caption(f"Upload one or multiple related CSV files (max {MAX_UPLOAD_SIZE_MB} MB each). Inspect schema and quality before importing into SQLite.")

    uploaded_files = st.file_uploader(
        "Select CSV file(s)",
        type=["csv"],
        accept_multiple_files=True,
        key="csv_uploader",
    )

    if uploaded_files:
        for idx, file_obj in enumerate(uploaded_files):
            raw_bytes = file_obj.getvalue()
            valid, msg = validate_csv_upload(file_obj.name, raw_bytes)
            with st.container(border=True):
                st.markdown(f"**File:** `{file_obj.name}` ({len(raw_bytes) / 1024:.1f} KB)")
                if not valid:
                    st.error(msg)
                    continue

                try:
                    df = parse_csv_bytes(raw_bytes)
                except Exception as exc:
                    st.error(f"Could not parse CSV: {exc}")
                    continue

                report = profile_uploaded_dataframe(df, file_obj.name)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Rows", f"{report.total_rows:,}")
                m2.metric("Columns", f"{report.total_columns}")
                m3.metric("Missing cells", f"{report.total_missing_cells:,}")
                m4.metric("Duplicate rows", f"{report.duplicate_rows:,}")

                t_prev, t_prof = st.tabs(["Data preview", "Column types & quality profile"])
                with t_prev:
                    st.dataframe(
                        df.head(20),
                        width="stretch",
                        hide_index=True,
                        alt=f"Preview of uploaded CSV {file_obj.name}",
                    )
                with t_prof:
                    st.dataframe(
                        quality_report_to_dataframe(report),
                        width="stretch",
                        hide_index=True,
                        alt=f"Column profiling report for {file_obj.name}",
                    )

                suggested_name = sanitize_table_name(file_obj.name)
                c_name, c_desc = st.columns([1.0, 1.5])
                with c_name:
                    target_name = st.text_input(
                        "Target SQLite table name",
                        value=suggested_name,
                        key=f"tbl_name_{idx}_{file_obj.name}",
                    )
                with c_desc:
                    target_desc = st.text_input(
                        "Table description (optional)",
                        value="",
                        placeholder="e.g., Olist customer orders table",
                        key=f"tbl_desc_{idx}_{file_obj.name}",
                    )

                clean_target = sanitize_table_name(target_name)
                exists = table_exists(clean_target)
                is_reserved = clean_target in SYNTHETIC_TABLES or clean_target == QUALITY_TEST_TABLE

                overwrite_ok = False
                if is_reserved:
                    st.error(
                        f"Table name '{clean_target}' is reserved for the built-in synthetic dataset. Choose another name."
                    )
                elif exists:
                    overwrite_ok = st.checkbox(
                        f"Table '{clean_target}' already exists. Confirm overwrite?",
                        value=False,
                        key=f"overwrite_{idx}_{file_obj.name}",
                    )

                if st.button(
                    f"Import into SQLite as '{clean_target}'",
                    icon=":material/upload:",
                    disabled=is_reserved or (exists and not overwrite_ok),
                    key=f"import_btn_{idx}_{file_obj.name}",
                ):
                    ok, status_msg = import_dataframe_to_sqlite(
                        df=df,
                        table_name=clean_target,
                        original_filename=file_obj.name,
                        description=target_desc,
                        overwrite=overwrite_ok,
                    )
                    if ok:
                        st.success(status_msg)
                        st.rerun()
                    else:
                        st.error(status_msg)

# Section 3: Manage Uploaded Tables & Reference Docs
col_del, col_docs = st.columns(2, gap="medium")
with col_del:
    with st.container(border=True):
        st.subheader("Manage user-uploaded tables")
        user_tables = [
            r["table_name"] for r in records if r["source_type"] == "user_uploaded"
        ]
        if not user_tables:
            st.info("No user-uploaded tables imported yet.")
        else:
            del_target = st.selectbox("Select uploaded table to remove", options=user_tables)
            confirm_del = st.checkbox("Confirm permanent deletion of selected uploaded table", key="confirm_del_tbl")
            if st.button("Delete uploaded table", icon=":material/delete:", disabled=not confirm_del):
                ok, msg = delete_uploaded_table(del_target)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

with col_docs:
    with st.container(border=True):
        st.subheader("Optional table documentation retrieval")
        st.caption("Upload `.txt` or `.md` data dictionaries; relevant snippets are injected as SQL context.")
        doc_file = st.file_uploader("Upload documentation (.txt / .md)", type=["txt", "md"], key="doc_uploader")
        doc_title = st.text_input("Document title", placeholder="e.g., Olist Schema Notes")
        if doc_file is not None and st.button("Save documentation", icon=":material/description:"):
            text_content = doc_file.getvalue().decode("utf-8", errors="replace")
            save_reference_document(title=doc_title or doc_file.name, filename=doc_file.name, content=text_content)
            st.success(f"Saved reference document '{doc_file.name}'.")
            st.rerun()

        docs = list_reference_documents()
        if docs:
            for doc in docs:
                d1, d2 = st.columns([3, 1], vertical_alignment="center")
                d1.markdown(f"- **{doc['title']}** (`{doc['filename']}`, {doc['char_count']} chars)")
                if d2.button("Remove", key=f"del_doc_{doc['id']}", type="tertiary"):
                    delete_reference_document(int(doc["id"]))
                    st.rerun()
