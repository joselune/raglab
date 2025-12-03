import json
import pandas as pd
import streamlit as st
import altair as alt
from pathlib import Path

# Constants
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKING_DIR = str(PROJECT_ROOT / "ingest_folder")

# Known evaluation metrics (will detect others dynamically)
KNOWN_METRICS = {'hit_rate', 'mrr', 'precision', 'ndcg', 'recall', 'f1', 'map', 'accuracy'}
# Metrics where LOWER is better (e.g., duration, latency, error rate)
LOWER_IS_BETTER_METRICS = {'duration_seconds', 'duration', 'latency', 'latency_ms', 'error_rate', 'response_time'}
# Embedding usage columns (NOT evaluation metrics - displayed separately)
EMBED_USAGE_COLS = {'embed_tokens', 'embed_calls', 'embed_cost', 'corpus_tokens', 'corpus_calls', 'query_tokens', 'query_calls', 'token_usage_id'}
# Config columns (not metrics)
CONFIG_COLS = {'experiment_id', 'chunker', 'chunk_size', 'chunk_overlap', 'chunk_count', 'embedder', 'retriever', 'top_k', 'metric', 'index', 'job_id', 'label_full'}

st.set_page_config(
    page_title="RAG Lab Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# SESSION STATE
# ==============================================================================
if 'current_page' not in st.session_state:
    st.session_state.current_page = "Analysis"

# ==============================================================================
# STYLES
# ==============================================================================
def inject_css():
    st.markdown("""
        <style>
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        
        div[data-testid="metric-container"] {
            background-color: #f8f9fa;
            border: 1px solid #e9ecef;
            border-radius: 8px;
            padding: 1rem;
        }
        
        h1, h2, h3 { font-family: 'Inter', sans-serif; font-weight: 600; letter-spacing: -0.5px; }
        </style>
    """, unsafe_allow_html=True)

# ==============================================================================
# DATA LOADING
# ==============================================================================
@st.cache_data(ttl=10)
def load_data(working_dir: str):
    """Loads and joins registry and evaluation data."""
    path = Path(working_dir).expanduser()
    registry_path = path / "experiments_registry.json"
    evals_path = path / "evaluations.json"
    
    registry_df = pd.DataFrame()
    if registry_path.exists():
        try:
            with open(registry_path) as f:
                data = json.load(f)
                if "experiments" in data:
                    registry_df = pd.DataFrame(data["experiments"])
                    for col in ["started_at", "completed_at"]:
                        if col in registry_df.columns:
                            registry_df[col] = pd.to_datetime(registry_df[col])
                    
                    if "completed_at" in registry_df.columns and "started_at" in registry_df.columns:
                        registry_df["duration"] = (
                            registry_df["completed_at"] - registry_df["started_at"]
                        ).dt.total_seconds()
        except Exception as e:
            st.error(f"Error loading registry: {e}")

    evals_df = pd.DataFrame()
    if evals_path.exists():
        try:
            with open(evals_path) as f:
                data = json.load(f)
                rows = []
                for entry in data:
                    if "context" in entry:
                        ctx = entry["context"]
                        if all(k in ctx for k in ['chunker', 'chunk_size', 'chunk_overlap']):
                            chunker_id = f"{ctx['chunker']}_{ctx['chunk_size']}_{ctx['chunk_overlap']}"
                        else:
                            chunker_id = "unknown"
                            
                        if 'embedder' in ctx:
                            ctx['job_id'] = f"{chunker_id}__{ctx['embedder']}"
                        
                        rows.append(ctx)
                evals_df = pd.DataFrame(rows)
                # Add experiment_id if not present
                if 'experiment_id' not in evals_df.columns:
                    evals_df['experiment_id'] = range(1, len(evals_df) + 1)
        except Exception as e:
            st.error(f"Error loading evaluations: {e}")

    return registry_df, evals_df


@st.cache_data(ttl=10)
def load_token_usage(working_dir: str):
    """Loads token usage data if available. Returns None if not found."""
    path = Path(working_dir).expanduser()
    token_usage_path = path / "token_usage.json"
    
    if not token_usage_path.exists():
        return None
    
    try:
        with open(token_usage_path) as f:
            data = json.load(f)
            return data
    except Exception as e:
        st.error(f"Error loading token usage: {e}")
        return None


@st.cache_data(ttl=60)
def load_pricing(working_dir: str):
    """Loads pricing data if available. Returns None if not found."""
    path = Path(working_dir).expanduser()
    pricing_path = path / "pricing.json"
    
    if not pricing_path.exists():
        return None
    
    try:
        with open(pricing_path) as f:
            return json.load(f)
    except Exception:
        return None


def has_embed_usage(evals_df):
    """Check if evaluations dataframe has embedding usage columns."""
    if evals_df.empty:
        return False
    return any(col in evals_df.columns for col in ['embed_tokens', 'embed_calls', 'embed_cost'])


# ==============================================================================
# HELPERS
# ==============================================================================
def format_label_full(row):
    """Full config label for charts."""
    embedder = str(row.get('embedder', '?'))
    chunker = str(row.get('chunker', '?'))
    chunk_size = row.get('chunk_size', '?')
    chunk_overlap = row.get('chunk_overlap', 0)
    chunk_count = row.get('chunk_count', None)
    distance = str(row.get('metric', '?'))
    top_k = row.get('top_k', '?')
    
    chunk_info = f"size={chunk_size}, overlap={chunk_overlap}"
    if chunk_count is not None:
        chunk_info += f", chunks={chunk_count}"
    
    return f"{embedder} | {chunker} ({chunk_info}) | {distance} | k={top_k}"

def detect_metrics(df):
    """Dynamically detect metric columns from dataframe (excludes embedding usage cols)."""
    metrics = []
    for col in df.columns:
        if col in CONFIG_COLS:
            continue
        if col in EMBED_USAGE_COLS:
            continue  # Skip embedding usage columns - they're displayed separately
        if df[col].dtype in ['float64', 'float32', 'int64', 'int32']:
            if col in KNOWN_METRICS or col not in CONFIG_COLS:
                metrics.append(col)
    return metrics

def get_metric_scale(df, metric):
    """Determine if metric is 0-1 scale or different."""
    min_val = df[metric].min()
    max_val = df[metric].max()
    if min_val >= 0 and max_val <= 1.1:
        return 'normalized', 0, 1
    else:
        return 'variable', min_val, max_val

def get_unique_values(df, column):
    """Get sorted unique values from a column."""
    if column in df.columns:
        return sorted(df[column].dropna().unique().tolist())
    return []

def is_lower_better(metric_name):
    """Check if a metric is 'lower is better' (like duration/latency)."""
    return metric_name.lower() in LOWER_IS_BETTER_METRICS

# ==============================================================================
# PAGE RENDERERS
# ==============================================================================
def render_pipeline_status(reg_df):
    """Render Pipeline Status page."""
    st.subheader("Pipeline Status")
    
    if reg_df.empty:
        st.info("No pipeline data available.")
        return
    
    # Format duration helper
    def format_duration(seconds):
        if pd.isna(seconds):
            return "-"
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            return f"{seconds/60:.1f}m"
        else:
            return f"{seconds/3600:.1f}h"
    
    # Calculate counts
    total = len(reg_df)
    completed = len(reg_df[reg_df['status'] == 'COMPLETED'])
    running = len(reg_df[reg_df['status'] == 'RUNNING'])
    failed = len(reg_df[reg_df['status'] == 'FAILED'])
    pending = len(reg_df[reg_df['status'] == 'PENDING'])
    all_finished = (running == 0 and pending == 0)
    
    # Summary metrics row with pie chart
    metrics_col, chart_col = st.columns([3, 1])
    
    with metrics_col:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total", total)
        c2.metric("Completed", f"{completed} ({int(completed/total*100)}%)" if total > 0 else "0")
        c3.metric("Running", running)
        c4.metric("Failed", failed, delta_color="inverse")
    
    with chart_col:
        # Small pie chart
        status_counts = reg_df['status'].value_counts().reset_index()
        status_counts.columns = ['Status', 'Count']
        
        status_colors = {
            'COMPLETED': '#059669',
            'RUNNING': '#2563eb', 
            'FAILED': '#dc2626',
            'PENDING': '#d97706'
        }
        unique_statuses = status_counts['Status'].tolist()
        range_colors = [status_colors.get(s, '#6b7280') for s in unique_statuses]
        
        pie_chart = alt.Chart(status_counts).mark_arc(innerRadius=30).encode(
            theta=alt.Theta('Count:Q'),
            color=alt.Color('Status:N', scale=alt.Scale(domain=unique_statuses, range=range_colors), legend=None),
            tooltip=['Status', 'Count']
        ).properties(width=120, height=120)
        
        st.altair_chart(pie_chart, use_container_width=False)
    
    # Show total time ONLY when all experiments are finished
    if all_finished and 'duration' in reg_df.columns:
        completed_df = reg_df[reg_df['status'] == 'COMPLETED']
        if not completed_df.empty and completed_df['duration'].notna().any():
            total_duration = completed_df['duration'].sum()
            avg_duration = completed_df['duration'].mean()
            
            st.divider()
            st.success("All experiments finished!")
            
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("Total Runtime", format_duration(total_duration))
            t2.metric("Average per Experiment", format_duration(avg_duration))
            t3.metric("Fastest", format_duration(completed_df['duration'].min()))
            t4.metric("Slowest", format_duration(completed_df['duration'].max()))
    
    st.divider()
    
    # ==================== EXPERIMENTS LIST ====================
    st.subheader("Experiments")
    
    # Status colors and icons
    status_styles = {
        'COMPLETED': {'color': '#059669', 'bg': '#ecfdf5', 'label': 'Completed'},
        'RUNNING': {'color': '#2563eb', 'bg': '#eff6ff', 'label': 'Running'},
        'FAILED': {'color': '#dc2626', 'bg': '#fef2f2', 'label': 'Failed'},
        'PENDING': {'color': '#d97706', 'bg': '#fffbeb', 'label': 'Pending'}
    }
    
    # Group by status for organized display
    status_order = ['RUNNING', 'PENDING', 'COMPLETED', 'FAILED']
    
    for status in status_order:
        status_df = reg_df[reg_df['status'] == status].copy()
        if status_df.empty:
            continue
        
        style = status_styles.get(status, {'color': '#6b7280', 'bg': '#f9fafb', 'label': status})
        
        # Section header
        st.markdown(f"**{style['label']}** ({len(status_df)})")
        
        # Display each experiment as a card-like row
        for _, row in status_df.iterrows():
            exp_id = row.get('id', 'unknown')
            chunker_id = row.get('chunker_id', 'unknown')
            embedder_model = row.get('embedder_model', 'unknown')
            
            # Get duration if available
            duration_text = ""
            if 'duration' in row and pd.notna(row.get('duration')):
                duration_text = format_duration(row['duration'])
            elif status == 'RUNNING' and 'started_at' in row and pd.notna(row.get('started_at')):
                # Calculate elapsed time for running experiments
                try:
                    started = row['started_at']
                    if isinstance(started, str):
                        started = pd.to_datetime(started)
                    elapsed = (pd.Timestamp.now(tz='UTC') - started.tz_localize('UTC') if started.tzinfo is None else pd.Timestamp.now(tz='UTC') - started).total_seconds()
                    duration_text = f"~{format_duration(elapsed)} (running)"
                except:
                    duration_text = "running..."
            
            # Create styled card - use single line HTML for PENDING to avoid rendering issues
            if status == 'PENDING':
                card_html = f'<div style="background-color: {style["bg"]}; border-left: 4px solid {style["color"]}; padding: 12px 16px; margin-bottom: 8px; border-radius: 4px;"><div style="display: flex; justify-content: space-between; align-items: center;"><div><strong style="color: #1f2937;">{exp_id}</strong><br/><span style="color: #6b7280; font-size: 0.9em;">{chunker_id} &rarr; {embedder_model}</span></div><div style="text-align: right;"><span style="background-color: {style["color"]}; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.8em;">{style["label"]}</span></div></div></div>'
            else:
                duration_html = ""
                if duration_text:
                    duration_html = f'<br/><strong style="color: {style["color"]}; font-size: 1.1em;">{duration_text}</strong>'
                card_html = f'<div style="background-color: {style["bg"]}; border-left: 4px solid {style["color"]}; padding: 12px 16px; margin-bottom: 8px; border-radius: 4px;"><div style="display: flex; justify-content: space-between; align-items: center;"><div><strong style="color: #1f2937;">{exp_id}</strong><br/><span style="color: #6b7280; font-size: 0.9em;">{chunker_id} &rarr; {embedder_model}</span></div><div style="text-align: right;"><span style="background-color: {style["color"]}; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.8em;">{style["label"]}</span>{duration_html}</div></div></div>'
            
            st.markdown(card_html, unsafe_allow_html=True)
        
        st.markdown("")  # Spacing between sections
    
    # ==================== TIMING CHARTS (only when all finished) ====================
    if all_finished and 'duration' in reg_df.columns:
        completed_df = reg_df[reg_df['status'] == 'COMPLETED'].copy()
        
        if not completed_df.empty and completed_df['duration'].notna().any():
            st.divider()
            st.subheader("Timing Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**By Embedder Model**")
                if 'embedder_model' in completed_df.columns:
                    embedder_timing = completed_df.groupby('embedder_model')['duration'].agg(['mean', 'sum', 'count']).reset_index()
                    embedder_timing.columns = ['Embedder', 'Avg (s)', 'Total (s)', 'Count']
                    embedder_timing = embedder_timing.sort_values('Avg (s)', ascending=True)
                    
                    timing_chart = alt.Chart(embedder_timing).mark_bar(color='#f97316').encode(
                        x=alt.X('Embedder:N', title=None, sort=alt.EncodingSortField(field='Avg (s)', order='ascending')),
                        y=alt.Y('Avg (s):Q', title='Avg Duration (s)'),
                        tooltip=[
                            'Embedder',
                            alt.Tooltip('Avg (s):Q', format='.1f', title='Average'),
                            alt.Tooltip('Total (s):Q', format='.1f', title='Total'),
                            'Count'
                        ]
                    ).properties(height=220)
                    st.altair_chart(timing_chart, use_container_width=True)
            
            with col2:
                st.markdown("**By Chunker**")
                if 'chunker_id' in completed_df.columns:
                    chunker_timing = completed_df.groupby('chunker_id')['duration'].agg(['mean', 'sum', 'count']).reset_index()
                    chunker_timing.columns = ['Chunker', 'Avg (s)', 'Total (s)', 'Count']
                    chunker_timing = chunker_timing.sort_values('Avg (s)', ascending=True)
                    
                    chunker_chart = alt.Chart(chunker_timing).mark_bar(color='#06b6d4').encode(
                        x=alt.X('Chunker:N', title=None, sort=alt.EncodingSortField(field='Avg (s)', order='ascending')),
                        y=alt.Y('Avg (s):Q', title='Avg Duration (s)'),
                        tooltip=[
                            'Chunker',
                            alt.Tooltip('Avg (s):Q', format='.1f', title='Average'),
                            alt.Tooltip('Total (s):Q', format='.1f', title='Total'),
                            'Count'
                        ]
                    ).properties(height=220)
                    st.altair_chart(chunker_chart, use_container_width=True)


def render_analysis(evals_df, reg_df):
    """Render Analysis page."""
    if evals_df.empty:
        st.info("No evaluation results yet.")
        return
    
    # Add labels
    evals_df = evals_df.copy()
    evals_df['label_full'] = evals_df.apply(format_label_full, axis=1)
    
    # Dynamically detect metrics
    all_metrics = detect_metrics(evals_df)
    
    if not all_metrics:
        st.error("No metrics found in data.")
        return
    
    # Separate metrics by scale
    normalized_metrics = []
    variable_metrics = []
    metric_ranges = {}
    
    for m in all_metrics:
        scale_type, min_v, max_v = get_metric_scale(evals_df, m)
        metric_ranges[m] = (min_v, max_v)
        if scale_type == 'normalized':
            normalized_metrics.append(m)
        else:
            variable_metrics.append(m)
    
    # ==================== KPI ROW ====================
    st.subheader("Best Configurations")
    st.caption(f"Showing best performer for each metric across {len(evals_df)} configurations")
    
    kpi_cols = st.columns(len(all_metrics))
    
    for i, metric_name in enumerate(all_metrics):
        try:
            # Use idxmin for lower-is-better metrics (like duration), idxmax for others
            if is_lower_better(metric_name):
                best_idx = evals_df[metric_name].idxmin()
                label_suffix = " [fast]"
            else:
                best_idx = evals_df[metric_name].idxmax()
                label_suffix = ""
            
            best_row = evals_df.loc[best_idx]
            best_score = best_row[metric_name]
            
            with kpi_cols[i]:
                st.metric(label=f"{metric_name.upper()}{label_suffix}", value=f"{best_score:.4f}")
                if 'embedder' in best_row:
                    st.caption(f"**Embedder:** {best_row['embedder']}")
                if 'chunker' in best_row:
                    size = best_row.get('chunk_size', '?')
                    overlap = best_row.get('chunk_overlap', 0)
                    chunk_count = best_row.get('chunk_count', None)
                    chunk_info = f"size={size}, overlap={overlap}"
                    if chunk_count is not None:
                        chunk_info += f", {chunk_count} chunks"
                    st.caption(f"**Chunker:** {best_row['chunker']} ({chunk_info})")
                if 'metric' in best_row or 'top_k' in best_row:
                    distance = best_row.get('metric', '?')
                    top_k = best_row.get('top_k', '?')
                    st.caption(f"**Retrieval:** {distance} distance, k={top_k}")
        except Exception:
            with kpi_cols[i]:
                st.metric(label=metric_name.upper(), value="N/A")
    
    st.divider()
    
    # ==================== HEATMAPS ====================
    st.subheader("Strategy Heatmaps")
    
    if all_metrics:
        heatmap_metric = st.radio(
            "Select metric:", 
            all_metrics, 
            horizontal=True,
            key="heatmap_metric_radio"
        )
        
        hm_col1, hm_col2 = st.columns(2)
        
        with hm_col1:
            if 'embedder' in evals_df.columns and 'chunker' in evals_df.columns:
                st.markdown("**Embedder × Chunker**")
                try:
                    hm1_df = evals_df.groupby(['embedder', 'chunker'])[heatmap_metric].mean().reset_index()
                    
                    if len(hm1_df) >= 2:
                        hm1 = alt.Chart(hm1_df).mark_rect().encode(
                            x=alt.X('chunker:O', title=None),
                            y=alt.Y('embedder:O', title=None),
                            color=alt.Color(f'{heatmap_metric}:Q', scale=alt.Scale(scheme='blues'), title=heatmap_metric.upper()),
                            tooltip=['embedder', 'chunker', alt.Tooltip(heatmap_metric, format='.4f')]
                        ).properties(height=200)
                        
                        median_val = hm1_df[heatmap_metric].median()
                        hm1_text = hm1.mark_text(baseline='middle', fontSize=12).encode(
                            text=alt.Text(f'{heatmap_metric}:Q', format='.3f'),
                            color=alt.condition(
                                f"datum.{heatmap_metric} > {median_val}",
                                alt.value('white'), alt.value('black')
                            )
                        )
                        
                        st.altair_chart(hm1 + hm1_text, use_container_width=True)
                    else:
                        st.caption("Not enough data for heatmap")
                except Exception as e:
                    st.caption(f"Cannot render: {e}")
        
        with hm_col2:
            if 'chunker' in evals_df.columns and 'metric' in evals_df.columns:
                st.markdown("**Chunker × Distance**")
                try:
                    hm2_df = evals_df.groupby(['chunker', 'metric'])[heatmap_metric].mean().reset_index()
                    
                    if len(hm2_df) >= 2:
                        hm2 = alt.Chart(hm2_df).mark_rect().encode(
                            x=alt.X('metric:O', title=None),
                            y=alt.Y('chunker:O', title=None),
                            color=alt.Color(f'{heatmap_metric}:Q', scale=alt.Scale(scheme='greens'), title=heatmap_metric.upper()),
                            tooltip=['chunker', 'metric', alt.Tooltip(heatmap_metric, format='.4f')]
                        ).properties(height=200)
                        
                        median_val = hm2_df[heatmap_metric].median()
                        hm2_text = hm2.mark_text(baseline='middle', fontSize=12).encode(
                            text=alt.Text(f'{heatmap_metric}:Q', format='.3f'),
                            color=alt.condition(
                                f"datum.{heatmap_metric} > {median_val}",
                                alt.value('white'), alt.value('black')
                            )
                        )
                        
                        st.altair_chart(hm2 + hm2_text, use_container_width=True)
                    else:
                        st.caption("Not enough data for heatmap")
                except Exception as e:
                    st.caption(f"Cannot render: {e}")
    
    st.divider()
    
    # ==================== RANKING ====================
    st.subheader("Configuration Ranking")
    
    ranking_metric = st.radio(
        "Rank by:", 
        all_metrics, 
        horizontal=True,
        key="ranking_metric_radio"
    )
    
    try:
        ranking_df = evals_df.groupby('label_full')[ranking_metric].mean().reset_index()
        # Sort ascending for lower-is-better metrics (duration), descending for others
        sort_ascending = is_lower_better(ranking_metric)
        ranking_df = ranking_df.sort_values(ranking_metric, ascending=sort_ascending).head(15)
        ranking_df['rank'] = range(1, len(ranking_df) + 1)
        
        if len(ranking_df) >= 2:
            mean_val = ranking_df[ranking_metric].mean()
            ranking_df['deviation'] = ranking_df[ranking_metric] - mean_val
            
            # For lower-is-better metrics, sort by ascending values (lowest/fastest first)
            sort_order = 'x' if is_lower_better(ranking_metric) else '-x'
            
            base = alt.Chart(ranking_df).encode(
                y=alt.Y('label_full:N', sort=sort_order, title=None)
            )
            
            rule = base.mark_rule(color='#e5e7eb').encode(
                x=alt.value(0),
                x2=alt.X2('deviation:Q')
            )
            
            # For lower-is-better: negative deviation is good (green), positive is bad (red)
            if is_lower_better(ranking_metric):
                color_condition = alt.condition(
                    'datum.deviation < 0',
                    alt.value('#059669'),  # Green for below average (faster)
                    alt.value('#dc2626')   # Red for above average (slower)
                )
            else:
                color_condition = alt.condition(
                    'datum.deviation > 0',
                    alt.value('#059669'),  # Green for above average
                    alt.value('#dc2626')   # Red for below average
                )
            
            # Add experiment_id to ranking_df for tooltips
            if 'experiment_id' in evals_df.columns:
                exp_id_map = evals_df.groupby('label_full')['experiment_id'].first()
                ranking_df['experiment_id'] = ranking_df['label_full'].map(exp_id_map)
            
            tooltip_fields = ['rank', 'label_full', alt.Tooltip(ranking_metric, format='.4f'), alt.Tooltip('deviation', format='.4f')]
            if 'experiment_id' in ranking_df.columns:
                tooltip_fields.insert(0, 'experiment_id')
            
            points = base.mark_circle(size=100).encode(
                x=alt.X('deviation:Q', title=f'{ranking_metric.upper()} deviation from mean ({mean_val:.4f})'),
                color=color_condition,
                tooltip=tooltip_fields
            )
            
            st.altair_chart((rule + points).properties(height=max(300, len(ranking_df) * 28)), use_container_width=True)
        else:
            st.caption("Not enough unique configurations for ranking chart")
    except Exception as e:
        st.warning(f"Cannot render ranking: {e}")
    
    st.divider()
    
    # ==================== FACTOR ANALYSIS ====================
    st.subheader("Factor Impact")
    
    if normalized_metrics:
        factor_cols = []
        if 'embedder' in evals_df.columns:
            factor_cols.append(('embedder', 'Embedder'))
        if 'chunker' in evals_df.columns:
            factor_cols.append(('chunker', 'Chunker'))
        if 'metric' in evals_df.columns:
            factor_cols.append(('metric', 'Distance'))
        if 'top_k' in evals_df.columns:
            factor_cols.append(('top_k', 'Top K'))
        
        if factor_cols:
            for row_start in range(0, len(factor_cols), 2):
                row_factors = factor_cols[row_start:row_start + 2]
                cols = st.columns(len(row_factors))
                
                for idx, (col_name, col_label) in enumerate(row_factors):
                    with cols[idx]:
                        st.markdown(f"**By {col_label}**")
                        try:
                            grp_df = evals_df.groupby(col_name)[normalized_metrics].mean().reset_index()
                            if len(grp_df) >= 1:
                                grp_melted = grp_df.melt(id_vars=[col_name], value_vars=normalized_metrics, var_name='Metric', value_name='Score')
                                
                                chart = alt.Chart(grp_melted).mark_bar().encode(
                                    x=alt.X('Metric:N', title=None, axis=alt.Axis(labelAngle=-45)),
                                    y=alt.Y('Score:Q', title=None, scale=alt.Scale(domain=[0, 1])),
                                    color=alt.Color(f'{col_name}:N', legend=alt.Legend(title=None, orient='bottom')),
                                    xOffset=f'{col_name}:N',
                                    tooltip=[col_name, 'Metric', alt.Tooltip('Score:Q', format='.4f')]
                                ).properties(height=220)
                                st.altair_chart(chart, use_container_width=True)
                        except Exception as e:
                            st.caption(f"Cannot render: {e}")
    
    st.divider()
    
    # ==================== VARIABLE SCALE METRICS ====================
    if variable_metrics:
        st.subheader("Other Metrics")
        
        for var_metric in variable_metrics:
            min_v, max_v = metric_ranges[var_metric]
            st.caption(f"{var_metric.upper()} range: {min_v:.2f} - {max_v:.2f}")
        
        var_cols = st.columns(3)
        
        for idx, var_metric in enumerate(variable_metrics[:3]):
            with var_cols[idx]:
                try:
                    if 'embedder' in evals_df.columns:
                        var_df = evals_df.groupby('embedder')[var_metric].mean().reset_index()
                        if len(var_df) >= 1:
                            var_chart = alt.Chart(var_df).mark_bar(color='#8b5cf6').encode(
                                x=alt.X('embedder:N', title=None),
                                y=alt.Y(f'{var_metric}:Q', title=var_metric.upper(), scale=alt.Scale(zero=False)),
                                tooltip=['embedder', alt.Tooltip(var_metric, format='.4f')]
                            ).properties(height=180)
                            st.altair_chart(var_chart, use_container_width=True)
                except Exception:
                    pass
    
    st.divider()
    
    # ==================== SPEED ANALYSIS ====================
    speed_metrics = [m for m in all_metrics if is_lower_better(m)]
    
    if speed_metrics:
        st.subheader("Speed Analysis")
        st.caption("Lower values = faster/better performance")
        
        speed_metric = speed_metrics[0] if len(speed_metrics) == 1 else st.radio(
            "Select speed metric:", 
            speed_metrics, 
            horizontal=True,
            key="speed_metric_radio"
        )
        
        speed_col1, speed_col2 = st.columns(2)
        
        with speed_col1:
            st.markdown("**Speed by Embedder**")
            try:
                if 'embedder' in evals_df.columns:
                    speed_df = evals_df.groupby('embedder').agg({
                        speed_metric: ['mean', 'min', 'max', 'std']
                    }).reset_index()
                    speed_df.columns = ['embedder', 'mean', 'min', 'max', 'std']
                    speed_df = speed_df.sort_values('mean', ascending=True)  # Fastest first
                    
                    # Bar chart for mean speed with error bars
                    bars = alt.Chart(speed_df).mark_bar(color='#f97316').encode(
                        x=alt.X('embedder:N', title=None, sort=alt.EncodingSortField(field='mean', order='ascending')),
                        y=alt.Y('mean:Q', title=f'{speed_metric.upper()} (s)'),
                        tooltip=[
                            'embedder',
                            alt.Tooltip('mean:Q', format='.3f', title='Mean'),
                            alt.Tooltip('min:Q', format='.3f', title='Min'),
                            alt.Tooltip('max:Q', format='.3f', title='Max'),
                            alt.Tooltip('std:Q', format='.3f', title='Std Dev')
                        ]
                    ).properties(height=250)
                    
                    # Add min/max error whiskers
                    whiskers = alt.Chart(speed_df).mark_rule(color='#1f2937').encode(
                        x=alt.X('embedder:N', sort=alt.EncodingSortField(field='mean', order='ascending')),
                        y='min:Q',
                        y2='max:Q'
                    )
                    
                    st.altair_chart(bars + whiskers, use_container_width=True)
            except Exception as e:
                st.caption(f"Cannot render: {e}")
        
        with speed_col2:
            st.markdown("**Speed by Chunker**")
            try:
                if 'chunker' in evals_df.columns:
                    speed_chunker_df = evals_df.groupby('chunker').agg({
                        speed_metric: ['mean', 'min', 'max']
                    }).reset_index()
                    speed_chunker_df.columns = ['chunker', 'mean', 'min', 'max']
                    speed_chunker_df = speed_chunker_df.sort_values('mean', ascending=True)
                    
                    bars = alt.Chart(speed_chunker_df).mark_bar(color='#06b6d4').encode(
                        x=alt.X('chunker:N', title=None, sort=alt.EncodingSortField(field='mean', order='ascending')),
                        y=alt.Y('mean:Q', title=f'{speed_metric.upper()} (s)'),
                        tooltip=[
                            'chunker',
                            alt.Tooltip('mean:Q', format='.3f', title='Mean'),
                            alt.Tooltip('min:Q', format='.3f', title='Min'),
                            alt.Tooltip('max:Q', format='.3f', title='Max')
                        ]
                    ).properties(height=250)
                    
                    whiskers = alt.Chart(speed_chunker_df).mark_rule(color='#1f2937').encode(
                        x=alt.X('chunker:N', sort=alt.EncodingSortField(field='mean', order='ascending')),
                        y='min:Q',
                        y2='max:Q'
                    )
                    
                    st.altair_chart(bars + whiskers, use_container_width=True)
            except Exception as e:
                st.caption(f"Cannot render: {e}")
        
        # Speed vs Quality Trade-off
        st.markdown("**Speed vs Quality Trade-off**")
        
        quality_metrics = [m for m in normalized_metrics if not is_lower_better(m)]
        
        if quality_metrics:
            tradeoff_quality = st.selectbox(
                "Compare speed against:", 
                quality_metrics,
                key="tradeoff_quality_select"
            )
            
            try:
                tradeoff_df = evals_df.groupby('label_full').agg({
                    speed_metric: 'mean',
                    tradeoff_quality: 'mean'
                }).reset_index()
                
                if 'embedder' in evals_df.columns:
                    embedder_map = evals_df.groupby('label_full')['embedder'].first()
                    tradeoff_df['embedder'] = tradeoff_df['label_full'].map(embedder_map)
                
                if 'experiment_id' in evals_df.columns:
                    exp_id_map = evals_df.groupby('label_full')['experiment_id'].first()
                    tradeoff_df['experiment_id'] = tradeoff_df['label_full'].map(exp_id_map)
                
                if len(tradeoff_df) >= 2:
                    tradeoff_tooltip = ['label_full', alt.Tooltip(speed_metric, format='.3f'), alt.Tooltip(tradeoff_quality, format='.4f')]
                    if 'experiment_id' in tradeoff_df.columns:
                        tradeoff_tooltip.insert(0, 'experiment_id')
                    
                    scatter = alt.Chart(tradeoff_df).mark_circle(size=120).encode(
                        x=alt.X(f'{speed_metric}:Q', title=f'{speed_metric.upper()} (s) - lower is faster', scale=alt.Scale(zero=False)),
                        y=alt.Y(f'{tradeoff_quality}:Q', title=f'{tradeoff_quality.upper()} - higher is better', scale=alt.Scale(zero=False)),
                        color=alt.Color('embedder:N', legend=alt.Legend(title=None, orient='bottom')) if 'embedder' in tradeoff_df.columns else alt.value('#8b5cf6'),
                        tooltip=tradeoff_tooltip
                    ).interactive().properties(height=350)
                    
                    # Add quadrant lines at median
                    speed_median = tradeoff_df[speed_metric].median()
                    quality_median = tradeoff_df[tradeoff_quality].median()
                    
                    vline = alt.Chart(pd.DataFrame({speed_metric: [speed_median]})).mark_rule(
                        strokeDash=[5, 5], color='#9ca3af'
                    ).encode(x=f'{speed_metric}:Q')
                    
                    hline = alt.Chart(pd.DataFrame({tradeoff_quality: [quality_median]})).mark_rule(
                        strokeDash=[5, 5], color='#9ca3af'
                    ).encode(y=f'{tradeoff_quality}:Q')
                    
                    st.altair_chart(scatter + vline + hline, use_container_width=True)
                    st.caption("**Best configs** are in the **top-left quadrant**: fast (low duration) + high quality")
            except Exception as e:
                st.caption(f"Cannot render trade-off chart: {e}")
        
        # Speed Distribution Histogram
        st.markdown("**Speed Distribution**")
        try:
            hist = alt.Chart(evals_df).mark_bar(color='#f97316', opacity=0.7).encode(
                x=alt.X(f'{speed_metric}:Q', bin=alt.Bin(maxbins=30), title=f'{speed_metric.upper()} (s)'),
                y=alt.Y('count()', title='Count'),
                tooltip=['count()']
            ).properties(height=200)
            
            # Add median line
            median_val = evals_df[speed_metric].median()
            median_line = alt.Chart(pd.DataFrame({speed_metric: [median_val]})).mark_rule(
                color='#dc2626', strokeWidth=2
            ).encode(x=f'{speed_metric}:Q')
            
            median_text = alt.Chart(pd.DataFrame({
                speed_metric: [median_val],
                'label': [f'Median: {median_val:.2f}s']
            })).mark_text(align='left', dx=5, dy=-10, color='#dc2626', fontWeight='bold').encode(
                x=f'{speed_metric}:Q',
                text='label:N'
            )
            
            st.altair_chart(hist + median_line + median_text, use_container_width=True)
        except Exception as e:
            st.caption(f"Cannot render histogram: {e}")
        
        st.divider()
    
    # ==================== DISTRIBUTION ====================
    st.subheader("Distribution & Efficiency")
    
    c_left, c_right = st.columns(2)
    
    with c_left:
        st.markdown("**Distribution by Embedder**")
        try:
            strip_metric = ranking_metric if ranking_metric in normalized_metrics else (normalized_metrics[0] if normalized_metrics else all_metrics[0])
            
            if len(evals_df) >= 2 and 'embedder' in evals_df.columns:
                strip_tooltip = ['experiment_id', 'label_full', strip_metric] if 'experiment_id' in evals_df.columns else ['label_full', strip_metric]
                strip = alt.Chart(evals_df).mark_circle(size=60).encode(
                    x=alt.X('embedder:N', title=None),
                    y=alt.Y(f'{strip_metric}:Q', title=strip_metric.upper(), scale=alt.Scale(zero=False)),
                    color=alt.Color('chunker:N', legend=alt.Legend(title="Chunker", orient='bottom')) if 'chunker' in evals_df.columns else alt.value('#2563eb'),
                    xOffset='jitter:Q',
                    tooltip=strip_tooltip
                ).transform_calculate(
                    jitter='sqrt(-2*log(random()))*cos(2*PI*random())'
                ).properties(height=280)
                st.altair_chart(strip, use_container_width=True)
            else:
                st.caption("Not enough data points")
        except Exception as e:
            st.caption(f"Cannot render: {e}")
    
    with c_right:
        st.markdown("**Efficiency Frontier**")
        try:
            if not reg_df.empty and 'duration' in reg_df.columns and 'job_id' in evals_df.columns:
                merged = pd.merge(evals_df, reg_df[['id', 'duration', 'status']], left_on='job_id', right_on='id', how='inner')
                
                if len(merged) >= 2:
                    frontier_metric = strip_metric
                    group_cols = ['job_id', 'duration']
                    if 'embedder' in merged.columns:
                        group_cols.append('embedder')
                    if 'chunker' in merged.columns:
                        group_cols.append('chunker')
                    
                    frontier = merged.groupby(group_cols)[frontier_metric].max().reset_index()
                    
                    color_enc = alt.Color('embedder:N', legend=alt.Legend(title=None, orient='bottom')) if 'embedder' in frontier.columns else alt.value('#2563eb')
                    
                    frontier_tooltip = [col for col in group_cols if col != 'job_id'] + [alt.Tooltip(f'{frontier_metric}:Q', format='.4f')]
                    if 'job_id' in frontier.columns:
                        frontier_tooltip.insert(0, alt.Tooltip('job_id', title='Experiment ID'))
                    
                    scatter = alt.Chart(frontier).mark_circle(size=100).encode(
                        x=alt.X('duration:Q', title='Runtime (s)'),
                        y=alt.Y(f'{frontier_metric}:Q', title=frontier_metric.upper()),
                        color=color_enc,
                        tooltip=frontier_tooltip
                    ).interactive().properties(height=280)
                    st.altair_chart(scatter, use_container_width=True)
                else:
                    st.caption("Not enough data for efficiency analysis")
            else:
                st.caption("Duration data not available")
        except Exception as e:
            st.caption(f"Cannot render: {e}")


def render_metrics_guide(evals_df):
    """Render Metrics Guide page."""
    st.subheader("Evaluation Metrics Guide")
    
    metric_descriptions = {
        'hit_rate': {
            'name': 'Hit Rate (Recall@k)',
            'question': 'Does the retriever find the correct document at all?',
            'description': 'For each question, check if the golden document appears anywhere in the top-k results.',
        },
        'mrr': {
            'name': 'Mean Reciprocal Rank (MRR)',
            'question': 'How quickly does the retriever find the correct document?',
            'description': 'If correct at rank 1: score=1.0. Rank 2: score=0.5. Rank 3: score=0.33. Penalizes buried results.',
        },
        'ndcg': {
            'name': 'Normalized Discounted Cumulative Gain (NDCG)',
            'question': 'How good is the overall ranking quality?',
            'description': 'Measures ranking quality with position-based discounting. Documents at higher positions contribute more.',
        },
        'precision': {
            'name': 'Precision@k',
            'question': 'What fraction of retrieved documents are relevant?',
            'description': 'Count relevant documents in top-k, divide by k. High precision = less noise.',
        },
        'recall': {
            'name': 'Recall@k',
            'question': 'What fraction of all relevant documents were retrieved?',
            'description': 'Measures completeness of retrieval.',
        },
        'f1': {
            'name': 'F1 Score',
            'question': 'Balance between precision and recall?',
            'description': 'Harmonic mean of precision and recall.',
        },
        'map': {
            'name': 'Mean Average Precision (MAP)',
            'question': 'Average precision across all recall levels?',
            'description': 'Considers precision at each relevant document position.',
        },
        'accuracy': {
            'name': 'Accuracy',
            'question': 'What fraction of predictions are correct?',
            'description': 'Simple ratio of correct predictions to total predictions.',
        },
        'duration_seconds': {
            'name': 'Duration (seconds)',
            'question': 'How fast is the pipeline execution?',
            'description': 'Total execution time in seconds. Lower is better - faster configurations are preferred.',
            'lower_is_better': True,
        },
        'latency': {
            'name': 'Latency',
            'question': 'How responsive is the system?',
            'description': 'Response time for queries. Lower is better - indicates faster response times.',
            'lower_is_better': True,
        },
    }
    
    if not evals_df.empty:
        detected_metrics = detect_metrics(evals_df)
        metric_ranges = {}
        for m in detected_metrics:
            _, min_v, max_v = get_metric_scale(evals_df, m)
            metric_ranges[m] = (min_v, max_v)
        
        st.markdown("### Detected Metrics in Dataset")
        
        for m in detected_metrics:
            min_v, max_v = metric_ranges.get(m, (0, 1))
            scale_type = 'normalized (0-1)' if max_v <= 1.1 else f'variable ({min_v:.2f} - {max_v:.2f})'
            
            if m in metric_descriptions:
                desc = metric_descriptions[m]
                st.markdown(f"#### {desc['name']}")
                st.markdown(f"**Question:** {desc['question']}")
                st.markdown(f"**How it works:** {desc['description']}")
            else:
                st.markdown(f"#### {m.upper()}")
                st.markdown("*Custom metric - no description available*")
            
            st.markdown(f"**Range in data:** {scale_type}")
            
            # Indicate optimization direction
            if is_lower_better(m):
                st.markdown("**Optimization:** Lower is better (fastest wins)")
            else:
                st.markdown("**Optimization:** Higher is better")
            
            st.markdown("---")
        
        st.markdown("### Configuration Parameters")
        
        params = []
        
        if 'embedder' in evals_df.columns:
            vals = get_unique_values(evals_df, 'embedder')
            params.append({'Parameter': 'Embedder', 'Description': 'Model that converts text to vectors', 'Values': ', '.join(map(str, vals))})
        
        if 'chunker' in evals_df.columns:
            vals = get_unique_values(evals_df, 'chunker')
            params.append({'Parameter': 'Chunker', 'Description': 'Strategy to split documents', 'Values': ', '.join(map(str, vals))})
        
        if 'chunk_size' in evals_df.columns:
            vals = get_unique_values(evals_df, 'chunk_size')
            params.append({'Parameter': 'Chunk Size', 'Description': 'Maximum chunk length', 'Values': ', '.join(map(str, vals))})
        
        if 'chunk_overlap' in evals_df.columns:
            vals = get_unique_values(evals_df, 'chunk_overlap')
            params.append({'Parameter': 'Chunk Overlap', 'Description': 'Overlap between consecutive chunks', 'Values': ', '.join(map(str, vals))})
        
        if 'metric' in evals_df.columns:
            vals = get_unique_values(evals_df, 'metric')
            params.append({'Parameter': 'Distance', 'Description': 'Similarity measure for retrieval', 'Values': ', '.join(map(str, vals))})
        
        if 'top_k' in evals_df.columns:
            vals = get_unique_values(evals_df, 'top_k')
            params.append({'Parameter': 'Top K', 'Description': 'Number of documents to retrieve', 'Values': ', '.join(map(str, vals))})
        
        if params:
            params_df = pd.DataFrame(params)
            st.table(params_df)
    else:
        st.info("Load data to see metrics guide.")


# ==============================================================================
# EXPERIMENTS TABLE
# ==============================================================================
def render_experiments_table(evals_df):
    """Render a table with all experiments."""
    st.subheader("All Experiments")
    
    if evals_df.empty:
        st.info("No experiments data available.")
        return
    
    # Prepare display dataframe
    display_df = evals_df.copy()
    
    # Add label_full if not present
    if 'label_full' not in display_df.columns:
        display_df['label_full'] = display_df.apply(format_label_full, axis=1)
    
    # Detect metrics for highlighting
    all_metrics = detect_metrics(display_df)
    
    # Column selection
    st.markdown("**Column Selection**")
    
    available_cols = list(display_df.columns)
    default_cols = ['experiment_id', 'embedder', 'chunker', 'chunk_size', 'chunk_overlap', 'chunk_count', 'metric', 'top_k'] + all_metrics
    default_cols = [c for c in default_cols if c in available_cols]
    
    selected_cols = st.multiselect(
        "Select columns to display:",
        available_cols,
        default=default_cols,
        key="table_columns_select"
    )
    
    if not selected_cols:
        selected_cols = default_cols
    
    # Filtering
    st.markdown("**Filters**")
    filter_cols = st.columns(4)
    
    filtered_df = display_df.copy()
    
    filter_options = [
        ('embedder', 'Embedder'),
        ('chunker', 'Chunker'),
        ('metric', 'Distance'),
        ('top_k', 'Top K')
    ]
    
    for idx, (col, label) in enumerate(filter_options):
        if col in filtered_df.columns:
            with filter_cols[idx % 4]:
                unique_vals = ['All'] + sorted([str(v) for v in filtered_df[col].dropna().unique()])
                selected = st.selectbox(f"{label}:", unique_vals, key=f"filter_{col}")
                if selected != 'All':
                    filtered_df = filtered_df[filtered_df[col].astype(str) == selected]
    
    st.divider()
    
    # Display stats
    st.caption(f"Showing {len(filtered_df)} of {len(display_df)} experiments")
    
    # Sort options
    sort_col1, sort_col2 = st.columns([3, 1])
    with sort_col1:
        sort_by = st.selectbox("Sort by:", selected_cols, key="sort_by_select")
    with sort_col2:
        sort_order = st.radio("Order:", ["Descending", "Ascending"], horizontal=True, key="sort_order_radio")
    
    # Apply sorting
    if sort_by:
        ascending = sort_order == "Ascending"
        # For lower-is-better metrics, flip the default sort order
        if is_lower_better(sort_by):
            ascending = not ascending if sort_order == "Descending" else ascending
        filtered_df = filtered_df.sort_values(sort_by, ascending=ascending)
    
    # Display table
    st.dataframe(
        filtered_df[selected_cols],
        use_container_width=True,
        hide_index=True,
        height=500
    )
    
    # Export option
    st.divider()
    csv = filtered_df[selected_cols].to_csv(index=False)
    st.download_button(
        label="Download as CSV",
        data=csv,
        file_name="experiments_export.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==============================================================================
# EMBEDDING INSIGHTS
# ==============================================================================
def format_tokens(n):
    """Format token count with K/M suffix."""
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n/1_000:.1f}K"
    return str(n)


def extract_chunker_from_id(experiment_id):
    """Extract chunker name from experiment_id pattern: {chunker}__{embedder}__..."""
    if not experiment_id or '__' not in str(experiment_id):
        return 'unknown'
    return str(experiment_id).split('__')[0]


def extract_embedder_from_id(experiment_id):
    """Extract embedder name from experiment_id pattern: {chunker}__{embedder}__..."""
    parts = str(experiment_id).split('__')
    if len(parts) >= 2:
        return parts[1]
    return 'unknown'


def render_embedding_insights(evals_df, token_usage_data, pricing_data=None):
    """Render Embedding Insights page with Global Overview + Cost Breakdown."""
    st.subheader("Embedding Usage Insights")
    
    # Check data availability
    has_eval_embed = has_embed_usage(evals_df)
    has_token_usage = token_usage_data is not None
    
    if not has_eval_embed and not has_token_usage:
        st.info("No embedding usage data available. This data is recorded when running experiments with token tracking enabled.")
        return
    
    # ==================== SECTION 1: GLOBAL OVERVIEW ====================
    st.markdown("### Global Overview")
    
    # Prepare summary data
    total_tokens = 0
    total_cost = 0.0
    total_runs = 0
    
    # Detailed token breakdown
    embed_input_tokens = 0  # corpus + query tokens
    gen_input_tokens = 0    # prompt tokens
    gen_output_tokens = 0   # completion tokens
    
    stage_data = []
    model_data = []
    
    if has_token_usage:
        summary = token_usage_data.get('summary', {})
        total_tokens = summary.get('total_tokens', 0)
        total_cost = summary.get('total_cost', 0.0)
        
        # Get runs and calculate detailed breakdown
        runs = token_usage_data.get('runs', [])
        total_runs = len(runs)
        
        for run in runs:
            stage = run.get('stage', '')
            if stage == 'embedding':
                embed_input_tokens += run.get('corpus_tokens', 0)
                embed_input_tokens += run.get('query_tokens', 0)
            elif stage == 'generation':
                gen_input_tokens += run.get('prompt', 0)
                gen_output_tokens += run.get('completion', 0)
        
        # Stage data
        by_stage = summary.get('by_stage', {})
        for stage, stats in by_stage.items():
            stage_data.append({
                'Stage': stage.title(),
                'Tokens': stats.get('tokens', 0),
                'Cost': stats.get('cost', 0),
                'Runs': stats.get('runs', 0)
            })
        
        # Model data
        by_model = summary.get('by_model', {})
        for model, stats in by_model.items():
            model_data.append({
                'Model': model,
                'Tokens': stats.get('tokens', 0),
                'Cost': stats.get('cost', 0),
                'Runs': stats.get('runs', 0)
            })
    
    # Token breakdown by stage and type
    st.markdown("**Token Usage by Stage**")
    
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    
    with kpi1:
        st.metric(
            "Embedding Input", 
            format_tokens(embed_input_tokens),
            help="Tokens sent to embedding models (corpus indexing + query embedding)"
        )
    
    with kpi2:
        st.metric(
            "Generation Input", 
            format_tokens(gen_input_tokens),
            help="Prompt tokens sent to LLM for Q&A generation"
        )
    
    with kpi3:
        st.metric(
            "Generation Output", 
            format_tokens(gen_output_tokens),
            help="Tokens generated by LLM (Q&A pairs)"
        )
    
    with kpi4:
        st.metric(
            "Total", 
            format_tokens(total_tokens),
            help="All tokens across embedding and generation"
        )
    
    # 2 Summary Charts side-by-side
    if stage_data or model_data:
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            if stage_data:
                st.markdown("**Token Distribution by Stage**")
                stage_df = pd.DataFrame(stage_data)
                
                donut = alt.Chart(stage_df).mark_arc(innerRadius=50, outerRadius=90).encode(
                    theta=alt.Theta('Tokens:Q'),
                    color=alt.Color('Stage:N', scale=alt.Scale(
                        domain=['Embedding', 'Generation'],
                        range=['#3b82f6', '#8b5cf6']
                    ), legend=alt.Legend(orient='bottom')),
                    tooltip=['Stage', alt.Tooltip('Tokens:Q', format=',')]
                ).properties(height=220)
                
                st.altair_chart(donut, use_container_width=True)
        
        with chart_col2:
            if model_data:
                st.markdown("**Token Usage by Model**")
                model_df = pd.DataFrame(model_data)
                model_df = model_df.sort_values('Tokens', ascending=True)
                
                bar = alt.Chart(model_df).mark_bar(color='#06b6d4').encode(
                    y=alt.Y('Model:N', title=None, sort='-x'),
                    x=alt.X('Tokens:Q', title='Tokens'),
                    tooltip=['Model', alt.Tooltip('Tokens:Q', format=','), alt.Tooltip('Cost:Q', format='$.4f')]
                ).properties(height=220)
                
                st.altair_chart(bar, use_container_width=True)
    
    st.divider()
    
    # ==================== SECTION 2: COST BREAKDOWN ====================
    st.markdown("### Cost Breakdown")
    
    # Get embedding runs for detailed analysis
    embedding_runs_df = None
    if has_token_usage and 'runs' in token_usage_data:
        runs = token_usage_data['runs']
        if runs:
            runs_df = pd.DataFrame(runs)
            if 'stage' in runs_df.columns:
                embedding_runs_df = runs_df[runs_df['stage'] == 'embedding'].copy()
            else:
                embedding_runs_df = runs_df.copy()
    
    if embedding_runs_df is not None and not embedding_runs_df.empty:
        # Calculate totals for efficiency metrics
        total_corpus_tokens = embedding_runs_df['corpus_tokens'].sum() if 'corpus_tokens' in embedding_runs_df.columns else 0
        total_corpus_calls = embedding_runs_df['corpus_calls'].sum() if 'corpus_calls' in embedding_runs_df.columns else 0
        total_query_tokens = embedding_runs_df['query_tokens'].sum() if 'query_tokens' in embedding_runs_df.columns else 0
        total_query_calls = embedding_runs_df['query_calls'].sum() if 'query_calls' in embedding_runs_df.columns else 0
        total_embed_tokens = total_corpus_tokens + total_query_tokens
        
        # Token breakdown KPIs with clear labels
        st.markdown("**Token Breakdown**")
        
        brk1, brk2, brk3 = st.columns(3)
        
        with brk1:
            corpus_pct = (total_corpus_tokens / total_embed_tokens * 100) if total_embed_tokens > 0 else 0
            st.metric(
                "Indexing Tokens", 
                format_tokens(total_corpus_tokens),
                delta=f"{corpus_pct:.0f}% of total",
                delta_color="off",
                help="Tokens used to embed your document chunks into the vector database (one-time cost per corpus)"
            )
        
        with brk2:
            query_pct = (total_query_tokens / total_embed_tokens * 100) if total_embed_tokens > 0 else 0
            st.metric(
                "Query Tokens", 
                format_tokens(total_query_tokens),
                delta=f"{query_pct:.0f}% of total",
                delta_color="off",
                help="Tokens used to embed user questions for retrieval (cost scales with number of queries)"
            )
        
        with brk3:
            st.metric(
                "Total Embedding Tokens", 
                format_tokens(total_embed_tokens),
                help="Combined indexing + query tokens"
            )
        
        st.markdown("")
        
        # Batching efficiency with clearer explanation
        st.markdown("**API Efficiency**")
        st.caption("Higher values = fewer API calls needed = lower latency")
        
        eff1, eff2, eff3 = st.columns(3)
        
        with eff1:
            corpus_per_call = total_corpus_tokens / total_corpus_calls if total_corpus_calls > 0 else 0
            st.metric(
                "Indexing Batch Size", 
                f"{corpus_per_call:.0f} tokens",
                help=f"Average tokens per API call when indexing ({total_corpus_calls:,} calls made)"
            )
        
        with eff2:
            query_per_call = total_query_tokens / total_query_calls if total_query_calls > 0 else 0
            st.metric(
                "Query Batch Size", 
                f"{query_per_call:.1f} tokens",
                help=f"Average tokens per API call when querying ({total_query_calls:,} calls made)"
            )
        
        with eff3:
            total_calls = total_corpus_calls + total_query_calls
            st.metric(
                "Total API Calls", 
                f"{total_calls:,}",
                help="Total embedding API calls across all experiments"
            )
        
        st.markdown("")
        
        # Corpus vs Query Stacked Bar Chart
        st.markdown("**Corpus vs Query Token Split per Experiment**")
        st.caption("Shows whether cost is driven by indexing (corpus) or retrieval (query)")
        
        if 'corpus_tokens' in embedding_runs_df.columns and 'query_tokens' in embedding_runs_df.columns:
            # Prepare data for stacked bar
            token_breakdown = []
            for _, row in embedding_runs_df.iterrows():
                exp_id = row.get('id', 'unknown')
                # Shorten experiment ID for display
                short_id = exp_id.split('__')[0] if '__' in str(exp_id) else exp_id[:15]
                token_breakdown.append({'Experiment': short_id, 'Full ID': exp_id, 'Type': 'Corpus', 'Tokens': row.get('corpus_tokens', 0)})
                token_breakdown.append({'Experiment': short_id, 'Full ID': exp_id, 'Type': 'Query', 'Tokens': row.get('query_tokens', 0)})
            
            breakdown_df = pd.DataFrame(token_breakdown)
            
            stacked_bar = alt.Chart(breakdown_df).mark_bar().encode(
                x=alt.X('Experiment:N', title=None, axis=alt.Axis(labelAngle=-45)),
                y=alt.Y('Tokens:Q', title='Tokens', stack='zero'),
                color=alt.Color('Type:N', scale=alt.Scale(
                    domain=['Corpus', 'Query'],
                    range=['#3b82f6', '#f97316']
                ), legend=alt.Legend(orient='top')),
                tooltip=['Full ID:N', 'Type:N', alt.Tooltip('Tokens:Q', format=',')]
            ).properties(height=280)
            
            st.altair_chart(stacked_bar, use_container_width=True)
        
        st.divider()
        
        # ==================== COMPARISON CHARTS ====================
        st.markdown("### Comparisons")
        
        # Extract chunker and embedder from experiment IDs
        embedding_runs_df['chunker'] = embedding_runs_df['id'].apply(extract_chunker_from_id)
        embedding_runs_df['embedder'] = embedding_runs_df['id'].apply(extract_embedder_from_id)
        embedding_runs_df['total_tokens'] = embedding_runs_df['corpus_tokens'] + embedding_runs_df['query_tokens']
        
        comp_col1, comp_col2 = st.columns(2)
        
        with comp_col1:
            st.markdown("**Tokens by Chunker**")
            st.caption("How chunking strategy affects token usage")
            
            chunker_df = embedding_runs_df.groupby('chunker').agg({
                'total_tokens': 'mean',
                'corpus_tokens': 'mean',
                'query_tokens': 'mean'
            }).reset_index()
            chunker_df = chunker_df.sort_values('total_tokens', ascending=True)
            
            chunker_chart = alt.Chart(chunker_df).mark_bar(color='#10b981').encode(
                y=alt.Y('chunker:N', title=None, sort='-x'),
                x=alt.X('total_tokens:Q', title='Avg Total Tokens'),
                tooltip=[
                    alt.Tooltip('chunker:N', title='Chunker'),
                    alt.Tooltip('total_tokens:Q', format=',.0f', title='Avg Total'),
                    alt.Tooltip('corpus_tokens:Q', format=',.0f', title='Avg Corpus'),
                    alt.Tooltip('query_tokens:Q', format=',.0f', title='Avg Query')
                ]
            ).properties(height=200)
            
            st.altair_chart(chunker_chart, use_container_width=True)
        
        with comp_col2:
            st.markdown("**Tokens by Embedder**")
            st.caption("Compare embedding models efficiency")
            
            embedder_df = embedding_runs_df.groupby('embedder').agg({
                'total_tokens': 'sum',
                'corpus_tokens': 'sum',
                'query_tokens': 'sum',
                'id': 'count'
            }).reset_index()
            embedder_df = embedder_df.rename(columns={'id': 'runs'})
            embedder_df = embedder_df.sort_values('total_tokens', ascending=True)
            
            embedder_chart = alt.Chart(embedder_df).mark_bar(color='#8b5cf6').encode(
                y=alt.Y('embedder:N', title=None, sort='-x'),
                x=alt.X('total_tokens:Q', title='Total Tokens'),
                tooltip=[
                    alt.Tooltip('embedder:N', title='Embedder'),
                    alt.Tooltip('total_tokens:Q', format=',', title='Total Tokens'),
                    alt.Tooltip('runs:Q', title='Runs')
                ]
            ).properties(height=200)
            
            st.altair_chart(embedder_chart, use_container_width=True)
        
        # ==================== SECTION 3: CHUNKER EFFICIENCY ====================
        # Check if we have chunk_count in evals_df and token usage data
        has_chunk_count = (
            'chunk_count' in evals_df.columns and 
            evals_df['chunk_count'].notna().any()
        ) if not evals_df.empty else False
        detected_metrics = detect_metrics(evals_df) if not evals_df.empty else []
        
        # Show info message if chunk_count is not available
        if not has_chunk_count:
            st.divider()
            st.markdown("### Chunker Efficiency")
            st.info(
                "**Chunk count data not available.** "
                "Re-run experiments to capture chunk counts and enable the Cost vs Performance analysis. "
                "This metric helps compare chunking strategies by showing tokens per chunk vs retrieval quality."
            )
        elif embedding_runs_df is None or embedding_runs_df.empty:
            st.divider()
            st.markdown("### Chunker Efficiency")
            st.info(
                "**Token usage data not available.** "
                "Run experiments with token tracking enabled to see the Cost vs Performance analysis."
            )
        elif not detected_metrics:
            st.divider()
            st.markdown("### Chunker Efficiency")
            st.info("**No evaluation metrics found.** Run experiments to see the Cost vs Performance analysis.")
        
        if has_chunk_count and embedding_runs_df is not None and not embedding_runs_df.empty and detected_metrics:
            st.divider()
            st.markdown("### Chunker Efficiency")
            st.caption("Compare chunking strategies: cost (tokens) vs retrieval quality")
            
            # Build efficiency data by merging evals with token usage
            # Extract chunker info from experiment id in embedding runs
            if 'id' in embedding_runs_df.columns:
                embedding_runs_df['chunker_key'] = embedding_runs_df['id'].apply(
                    lambda x: x.split('__')[0] if '__' in str(x) else str(x)
                )
            
            # Aggregate per chunker from evals_df
            chunker_cols = ['chunker', 'chunk_size', 'chunk_overlap', 'chunk_count']
            if all(c in evals_df.columns for c in chunker_cols):
                # Filter to only experiments with chunk_count data
                evals_df_copy = evals_df[evals_df['chunk_count'].notna()].copy()
                
                if not evals_df_copy.empty:
                    evals_df_copy['chunker_key'] = (
                        evals_df_copy['chunker'].astype(str) + '_' + 
                        evals_df_copy['chunk_size'].astype(str) + '_' + 
                        evals_df_copy['chunk_overlap'].astype(str)
                    )
                    
                    # Get unique chunker configs with their chunk counts
                    chunker_configs = evals_df_copy.groupby('chunker_key').agg({
                        'chunker': 'first',
                        'chunk_size': 'first', 
                        'chunk_overlap': 'first',
                        'chunk_count': 'first',  # All experiments with same chunker have same chunk_count
                        **{m: 'mean' for m in detected_metrics if m in evals_df_copy.columns}
                    }).reset_index()
                    
                    # Merge with corpus tokens from embedding runs (grouped by chunker)
                    if 'chunker_key' in embedding_runs_df.columns:
                        corpus_by_chunker = embedding_runs_df.groupby('chunker_key').agg({
                            'corpus_tokens': 'first'  # Same corpus tokens for same chunker
                        }).reset_index()
                        
                        chunker_configs = chunker_configs.merge(
                            corpus_by_chunker, on='chunker_key', how='left'
                        )
                    
                    # Calculate tokens per chunk
                    if 'corpus_tokens' in chunker_configs.columns and 'chunk_count' in chunker_configs.columns:
                        chunker_configs['tokens_per_chunk'] = (
                            chunker_configs['corpus_tokens'] / chunker_configs['chunk_count']
                        ).fillna(0).astype(int)
                    else:
                        chunker_configs['tokens_per_chunk'] = 0
                    
                    # Build display table
                    table_cols = ['chunker_key', 'chunk_count', 'tokens_per_chunk']
                    display_metrics = [m for m in detected_metrics if m in chunker_configs.columns][:4]  # Limit to 4 metrics
                    table_cols.extend(display_metrics)
                    
                    display_table = chunker_configs[table_cols].copy()
                    display_table = display_table.rename(columns={
                        'chunker_key': 'Chunker',
                        'chunk_count': 'Chunks',
                        'tokens_per_chunk': 'Tokens/Chunk'
                    })
                    
                    # Format metric columns
                    for m in display_metrics:
                        if m in display_table.columns:
                            display_table[m] = display_table[m].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
                    
                    st.markdown("**Per-Chunker Comparison**")
                    st.dataframe(display_table, use_container_width=True, hide_index=True)
                    
                    # Scatter chart: Cost vs Performance
                    st.markdown("")
                    st.markdown("**Cost vs Performance**")
                    
                    # Metric selector for Y-axis
                    y_metric = st.selectbox(
                        "Quality Metric (Y-axis)",
                        options=display_metrics,
                        index=0 if display_metrics else None,
                        key="chunker_efficiency_metric"
                    )
                    
                    if y_metric and y_metric in chunker_configs.columns:
                        # Prepare chart data
                        chart_data = chunker_configs[['chunker_key', 'tokens_per_chunk', 'chunk_count', y_metric]].copy()
                        chart_data = chart_data.rename(columns={
                            'chunker_key': 'Chunker',
                            'tokens_per_chunk': 'Tokens per Chunk',
                            'chunk_count': 'Chunk Count',
                            y_metric: 'Quality'
                        })
                        chart_data = chart_data.dropna(subset=['Quality'])
                        
                        if not chart_data.empty:
                            # Sort by tokens per chunk for better visualization
                            chart_data = chart_data.sort_values('Tokens per Chunk', ascending=True)
                            
                            # Create base chart with Chunker as categorical X-axis
                            base = alt.Chart(chart_data).encode(
                                x=alt.X('Chunker:N', title=None, axis=alt.Axis(labelAngle=-30)),
                            )
                            
                            # Bars for tokens per chunk (cost)
                            bars = base.mark_bar(color='#94a3b8', opacity=0.7).encode(
                                y=alt.Y('Tokens per Chunk:Q', title='Tokens per Chunk', axis=alt.Axis(titleColor='#64748b')),
                                tooltip=[
                                    alt.Tooltip('Chunker:N'),
                                    alt.Tooltip('Tokens per Chunk:Q', format=','),
                                    alt.Tooltip('Chunk Count:Q', format=',')
                                ]
                            )
                            
                            # Points for quality metric (performance)
                            points = base.mark_circle(size=200, color='#3b82f6').encode(
                                y=alt.Y('Quality:Q', title=y_metric, axis=alt.Axis(titleColor='#3b82f6')),
                                tooltip=[
                                    alt.Tooltip('Chunker:N'),
                                    alt.Tooltip('Quality:Q', format='.4f', title=y_metric),
                                    alt.Tooltip('Tokens per Chunk:Q', format=',')
                                ]
                            )
                            
                            # Combine with independent Y scales
                            combined = alt.layer(bars, points).resolve_scale(
                                y='independent'
                            ).properties(height=300)
                            
                            st.altair_chart(combined, use_container_width=True)
                            st.caption("📊 Bars = tokens/chunk (cost). 🔵 Points = quality. Best chunker: low bars + high points.")
        
        # ==================== CLOUD COST COMPARISON (at the end) ====================
        if pricing_data:
            st.divider()
            st.markdown("### Cloud Cost Estimates")
            
            # Prepare embedding models data
            embed_models_data = pricing_data.get('embedding_models', {})
            if not embed_models_data and 'models' in pricing_data:
                embed_models_data = {
                    k: v for k, v in pricing_data['models'].items()
                    if v.get('output', 0) == 0
                }
            
            # Prepare LLM models data
            llm_models_data = pricing_data.get('llm_models', {})
            if not llm_models_data and 'models' in pricing_data:
                llm_models_data = {
                    k: v for k, v in pricing_data['models'].items()
                    if v.get('output', 0) > 0
                }
            
            # Build embedding cost list
            embedding_models_list = []
            for model_key, prices in embed_models_data.items():
                if '*' in model_key:
                    continue
                input_price = prices.get('input', 0)
                if input_price == 0:
                    continue
                estimated_cost = (total_embed_tokens / 1_000_000) * input_price
                parts = model_key.split('/')
                provider = parts[0].title() if parts else 'Unknown'
                model_name = parts[1] if len(parts) > 1 else model_key
                embedding_models_list.append({
                    'Provider': provider,
                    'Model': model_name,
                    'Price/1M': f"${input_price:.2f}",
                    '~Cost': estimated_cost
                })
            
            # Build LLM cost list
            llm_models_list = []
            if gen_input_tokens > 0 or gen_output_tokens > 0:
                for model_key, prices in llm_models_data.items():
                    if '*' in model_key:
                        continue
                    input_price = prices.get('input', 0)
                    output_price = prices.get('output', 0)
                    if input_price == 0 and output_price == 0:
                        continue
                    input_cost = (gen_input_tokens / 1_000_000) * input_price
                    output_cost = (gen_output_tokens / 1_000_000) * output_price
                    total_cost = input_cost + output_cost
                    parts = model_key.split('/')
                    provider = parts[0].title() if parts else 'Unknown'
                    model_name = parts[1] if len(parts) > 1 else model_key
                    llm_models_list.append({
                        'Provider': provider,
                        'Model': model_name,
                        'In/1M': f"${input_price:.2f}",
                        'Out/1M': f"${output_price:.2f}",
                        '~Cost': total_cost
                    })
            
            # Display side by side
            cost_col1, cost_col2 = st.columns(2)
            
            with cost_col1:
                st.markdown("##### Embedding Models")
                st.caption(f"{format_tokens(total_embed_tokens)} tokens")
                
                if embedding_models_list:
                    cost_df = pd.DataFrame(embedding_models_list)
                    cost_df = cost_df.sort_values('~Cost', ascending=True)
                    
                    st.dataframe(
                        cost_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            'Provider': st.column_config.TextColumn(width='small'),
                            'Model': st.column_config.TextColumn(width='medium'),
                            'Price/1M': st.column_config.TextColumn(width='small'),
                            '~Cost': st.column_config.NumberColumn(format="~$%.4f", width='small')
                        }
                    )
                else:
                    st.caption("No pricing data")
            
            with cost_col2:
                st.markdown("##### Language Models")
                st.caption(f"{format_tokens(gen_input_tokens)} in + {format_tokens(gen_output_tokens)} out")
                
                if llm_models_list:
                    llm_cost_df = pd.DataFrame(llm_models_list)
                    llm_cost_df = llm_cost_df.sort_values('~Cost', ascending=True)
                    
                    st.dataframe(
                        llm_cost_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            'Provider': st.column_config.TextColumn(width='small'),
                            'Model': st.column_config.TextColumn(width='medium'),
                            'In/1M': st.column_config.TextColumn(width='small'),
                            'Out/1M': st.column_config.TextColumn(width='small'),
                            '~Cost': st.column_config.NumberColumn(format="~$%.4f", width='small')
                        }
                    )
                else:
                    st.caption("No generation data")
    
    elif has_eval_embed:
        # Fallback to evals-based metrics if no token_usage.json
        st.caption("Detailed token usage from evaluations data")
        
        evals_copy = evals_df.copy()
        embed_cols = ['embed_tokens', 'embed_calls', 'embed_cost']
        available_embed_cols = [c for c in embed_cols if c in evals_copy.columns]
        
        if available_embed_cols:
            # Get unique experiments
            id_col = 'experiment_id' if 'experiment_id' in evals_copy.columns else 'job_id'
            if id_col in evals_copy.columns:
                embed_summary = evals_copy.groupby(id_col)[available_embed_cols].first().reset_index()
                
                # Add chunker/embedder if extractable
                embed_summary['chunker'] = embed_summary[id_col].apply(extract_chunker_from_id)
                embed_summary['embedder'] = embed_summary[id_col].apply(extract_embedder_from_id)
                
                # Efficiency KPIs
                if 'embed_tokens' in available_embed_cols and 'embed_calls' in available_embed_cols:
                    total_tokens = embed_summary['embed_tokens'].sum()
                    total_calls = embed_summary['embed_calls'].sum()
                    
                    eff1, eff2, eff3 = st.columns(3)
                    with eff1:
                        st.metric("Total Embed Tokens", format_tokens(total_tokens))
                    with eff2:
                        st.metric("Total Embed Calls", f"{total_calls:,}")
                    with eff3:
                        tokens_per_call = total_tokens / total_calls if total_calls > 0 else 0
                        st.metric("Tokens/Call", f"{tokens_per_call:.0f}")
                
                # Comparison charts
                comp_col1, comp_col2 = st.columns(2)
                
                with comp_col1:
                    if 'embed_tokens' in available_embed_cols:
                        st.markdown("**Tokens by Chunker**")
                        chunker_tokens = embed_summary.groupby('chunker')['embed_tokens'].sum().reset_index()
                        chunker_tokens = chunker_tokens.sort_values('embed_tokens', ascending=True)
                        
                        chunker_chart = alt.Chart(chunker_tokens).mark_bar(color='#10b981').encode(
                            y=alt.Y('chunker:N', title=None, sort='-x'),
                            x=alt.X('embed_tokens:Q', title='Total Tokens'),
                            tooltip=['chunker', alt.Tooltip('embed_tokens:Q', format=',')]
                        ).properties(height=200)
                        st.altair_chart(chunker_chart, use_container_width=True)
                
                with comp_col2:
                    if 'embed_tokens' in available_embed_cols:
                        st.markdown("**Tokens by Embedder**")
                        embedder_tokens = embed_summary.groupby('embedder')['embed_tokens'].sum().reset_index()
                        embedder_tokens = embedder_tokens.sort_values('embed_tokens', ascending=True)
                        
                        embedder_chart = alt.Chart(embedder_tokens).mark_bar(color='#8b5cf6').encode(
                            y=alt.Y('embedder:N', title=None, sort='-x'),
                            x=alt.X('embed_tokens:Q', title='Total Tokens'),
                            tooltip=['embedder', alt.Tooltip('embed_tokens:Q', format=',')]
                        ).properties(height=200)
                        st.altair_chart(embedder_chart, use_container_width=True)


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    import os
    inject_css()
    
    # Get project path from environment variable if provided (set by CLI)
    initial_project = os.environ.get("RAGLAB_PROJECT", "")
    
    # Sidebar with Navigation
    with st.sidebar:
        st.header("RAG Lab")
        
        st.divider()
        
        # Always ask for data directory first
        st.subheader("Data Location")
        working_dir = st.text_input(
            "Data Directory:", 
            value=initial_project,
            placeholder="Enter path to experiment folder...",
            key="working_dir_input"
        )
        
        if not working_dir:
            st.warning("Please enter a data directory path")
        
        if st.button("Load Data", use_container_width=True, disabled=not working_dir):
            st.cache_data.clear()
            st.rerun()
        
        st.divider()
        
        # Navigation using radio (preserves state)
        st.subheader("Navigation")
        page = st.radio(
            "Go to:",
            ["Analysis", "Embedding Insights", "Experiments Table", "Pipeline Status", "Metrics Guide"],
            key="nav_radio",
            label_visibility="collapsed"
        )
        
        st.divider()
        
        if st.button("Refresh", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    # Check if directory is provided
    if not working_dir:
        st.title("RAG Lab Dashboard")
        st.info("Enter a data directory path in the sidebar to load experiment data.")
        st.markdown("""
        **Expected files in directory:**
        - `experiments_registry.json` - Pipeline execution registry
        - `evaluations.json` - Evaluation results
        """)
        st.stop()
    
    # Load data
    reg_df, evals_df = load_data(working_dir)
    token_usage_data = load_token_usage(working_dir)
    pricing_data = load_pricing(working_dir)

    if reg_df.empty and evals_df.empty:
        st.warning(f"No data found in: {working_dir}")
        st.stop()

    # Render selected page
    if page == "Pipeline Status":
        render_pipeline_status(reg_df)
    elif page == "Analysis":
        render_analysis(evals_df, reg_df)
    elif page == "Embedding Insights":
        render_embedding_insights(evals_df, token_usage_data, pricing_data)
    elif page == "Experiments Table":
        render_experiments_table(evals_df)
    elif page == "Metrics Guide":
        render_metrics_guide(evals_df)

if __name__ == "__main__":
    main()
