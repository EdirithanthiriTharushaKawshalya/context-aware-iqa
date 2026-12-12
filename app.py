"""
Context-Aware Image Quality Assessment (IQA) - Phase 4 Research Demonstrator
Application Controller Entrypoint
"""

import sys
from pathlib import Path
import streamlit as st

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import Phase4Pipeline
from src.ui.styles import CUSTOM_CSS
from src.ui.data_manager import DataManager
from src.ui.online_dataset import DATASET_REPO, merge_remote_rows, read_remote_photo, remote_inventory
from src.ui.components import (
    render_hero_header,
    render_sidebar_controls,
    render_kpi_dashboard,
    render_visual_inspection,
    render_score_breakdown,
    render_diagnostics_and_table,
)

# -----------------------------------------------------------------------------
# Application Setup & Resource Caching
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Context Aware IQA",
    page_icon=str(PROJECT_ROOT / "src/images/icon.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)
# Apply UI design system CSS
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Initializing Phase 4 AI Pipeline Models...")
def get_pipeline() -> Phase4Pipeline:
    """Initializes and caches the Phase 4 pipeline neural weights."""
    return Phase4Pipeline()


@st.cache_data
def get_manifest_and_baselines(reference_revision):
    """Loads manifest rows and baseline benchmark results."""
    manifest_rows = DataManager.load_manifest(PROJECT_ROOT / "dataset_manifest.csv")
    DataManager.apply_dashboard_references(manifest_rows, PROJECT_ROOT / "outputs/dashboard_reference_labels.csv")
    baseline_map = DataManager.load_baselines(PROJECT_ROOT / "baseline_results.csv")
    return manifest_rows, baseline_map


@st.cache_data(ttl=25, show_spinner=False)
def get_online_inventory():
    try:
        return remote_inventory()
    except Exception:
        return None, []


@st.fragment(run_every=30)
def show_online_inventory(revision, total, synthetic):
    latest, _ = get_online_inventory()
    if latest is not None and latest != revision:
        st.rerun()
    if latest is None:
        st.warning("Hugging Face is unavailable. Sign in with `hf auth login` or choose Local dataset.")
    if revision is not None:
        st.metric("Online dataset images", f"{total:,}")
        st.caption(f"{total-synthetic:,} event photos · {synthetic:,} synthetic examples")
        if latest is None:
            st.caption("Showing the last successful count.")


def load_selected_online_photo(remote_path, revision):
    key = (remote_path, revision)
    cached_key, image = st.session_state.get("online_photo", (None, None))
    if cached_key != key:
        image = read_remote_photo(remote_path, revision)
        st.session_state["online_photo"] = (key, image)
    return image


# -----------------------------------------------------------------------------
# Main Application Flow
# -----------------------------------------------------------------------------
def main():
    reference_sheet = PROJECT_ROOT / "outputs/dashboard_reference_labels.csv"
    manifest_rows, baseline_map = get_manifest_and_baselines(
        reference_sheet.stat().st_mtime_ns if reference_sheet.is_file() else None)

    # 1. Header Banner
    render_hero_header()

    source = st.sidebar.radio("Dataset source", ["Online (Hugging Face)", "Local dataset"])
    remote_loader = None
    if source == "Online (Hugging Face)":
        st.sidebar.markdown(f"[Open dataset on Hugging Face](https://huggingface.co/datasets/{DATASET_REPO}/tree/main)")
        st.sidebar.button("Refresh online inventory", on_click=get_online_inventory.clear)
        revision, paths = get_online_inventory()
        manifest_rows = merge_remote_rows(paths, manifest_rows)
        show_online_inventory(revision, len(manifest_rows),
                              sum(row["event_id"] == "synthetic_examples" for row in manifest_rows))
        if revision is not None:
            remote_loader = lambda path: load_selected_online_photo(path, revision)
    else:
        st.session_state.pop("online_photo", None)

    # 2. Sidebar Controls
    raw_img, manifest_meta, config, visual_flags = render_sidebar_controls(
        manifest_rows=manifest_rows,
        project_root=PROJECT_ROOT,
        remote_loader=remote_loader,
    )

    if raw_img is None:
        if manifest_meta and manifest_meta.get("reference_decision"):
            st.info(f"Reference: {manifest_meta['reference_decision']} · {manifest_meta['reference_source']}")
            if manifest_meta.get("reference_reason"):
                st.caption(manifest_meta["reference_reason"])
        st.info("Select an image from the dataset manifest or upload a file using the sidebar controls.")
        return

    # 3. Model Inference Execution
    with st.spinner("Running Context-Aware Phase 4 assessment..."):
        result = get_pipeline().run(raw_img, config)

    # 4. Top KPI Cards
    render_kpi_dashboard(result, config, manifest_meta, baseline_map)

    # 5. Split View: Visual Inspection (Left) vs Multi-Stage Breakdown (Right)
    col_img, col_metrics = st.columns([1.5, 1], gap="large")
    with col_img:
        render_visual_inspection(raw_img, result, visual_flags)
    with col_metrics:
        render_score_breakdown(result, config)

    # 6. Deep Telemetry & Manifest Benchmark Table
    render_diagnostics_and_table(result, manifest_rows, baseline_map)


if __name__ == "__main__":
    main()
