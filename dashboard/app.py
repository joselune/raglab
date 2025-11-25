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
# Config columns (not metrics)
CONFIG_COLS = {'experiment_id', 'chunker', 'chunk_size', 'chunk_overlap', 'embedder', 'retriever', 'top_k', 'metric', 'index', 'job_id', 'label_full'}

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
        except Exception as e:
            st.error(f"Error loading evaluations: {e}")

    return registry_df, evals_df

# ==============================================================================
# HELPERS
# ==============================================================================
def format_label_full(row):
    """Full config label for charts."""
    embedder = str(row.get('embedder', '?'))
    chunker = str(row.get('chunker', '?'))
    chunk_size = row.get('chunk_size', '?')
    chunk_overlap = row.get('chunk_overlap', 0)
    distance = str(row.get('metric', '?'))
    top_k = row.get('top_k', '?')
    return f"{embedder} | {chunker} (size={chunk_size}, overlap={chunk_overlap}) | {distance} | k={top_k}"

def detect_metrics(df):
    """Dynamically detect metric columns from dataframe."""
    metrics = []
    for col in df.columns:
        if col in CONFIG_COLS:
            continue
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

# ==============================================================================
# PAGE RENDERERS
# ==============================================================================
def render_pipeline_status(reg_df):
    """Render Pipeline Status page."""
    st.subheader("Pipeline Status")
    
    if not reg_df.empty:
        c1, c2, c3, c4 = st.columns(4)
        total = len(reg_df)
        completed = len(reg_df[reg_df['status'] == 'COMPLETED'])
        running = len(reg_df[reg_df['status'] == 'RUNNING'])
        failed = len(reg_df[reg_df['status'] == 'FAILED'])
        
        c1.metric("Total", total)
        c2.metric("Completed", f"{completed} ({int(completed/total*100)}%)" if total > 0 else "0")
        c3.metric("Running", running)
        c4.metric("Failed", failed, delta_color="inverse")
        
        st.divider()
        
        if total > 0:
            status_counts = reg_df['status'].value_counts().reset_index()
            status_counts.columns = ['Status', 'Count']
            
            unique_statuses = status_counts['Status'].tolist()
            status_colors = {
                'COMPLETED': '#059669',
                'RUNNING': '#2563eb', 
                'FAILED': '#dc2626',
                'PENDING': '#d97706'
            }
            domain = unique_statuses
            range_colors = [status_colors.get(s, '#6b7280') for s in unique_statuses]
            
            status_chart = alt.Chart(status_counts).mark_arc(innerRadius=50).encode(
                theta=alt.Theta('Count:Q'),
                color=alt.Color('Status:N', scale=alt.Scale(domain=domain, range=range_colors)),
                tooltip=['Status', 'Count']
            ).properties(width=300, height=300)
            
            st.altair_chart(status_chart, use_container_width=True)
        
        active_df = reg_df[reg_df['status'].isin(['RUNNING', 'PENDING'])].copy()
        if active_df.empty:
            st.success("All jobs processed.")
        else:
            for _, row in active_df.iterrows():
                chunker_id = row.get('chunker_id', 'unknown')
                embedder_model = row.get('embedder_model', 'unknown')
                status = row.get('status', 'unknown')
                st.caption(f"{chunker_id} → {embedder_model} ({status})")
    else:
        st.info("No pipeline data available.")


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
            best_idx = evals_df[metric_name].idxmax()
            best_row = evals_df.loc[best_idx]
            best_score = best_row[metric_name]
            
            with kpi_cols[i]:
                st.metric(label=metric_name.upper(), value=f"{best_score:.4f}")
                if 'embedder' in best_row:
                    st.caption(f"**Embedder:** {best_row['embedder']}")
                if 'chunker' in best_row:
                    size = best_row.get('chunk_size', '?')
                    overlap = best_row.get('chunk_overlap', 0)
                    st.caption(f"**Chunker:** {best_row['chunker']} (size={size}, overlap={overlap})")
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
        ranking_df = ranking_df.sort_values(ranking_metric, ascending=False).head(15)
        ranking_df['rank'] = range(1, len(ranking_df) + 1)
        
        if len(ranking_df) >= 2:
            mean_val = ranking_df[ranking_metric].mean()
            ranking_df['deviation'] = ranking_df[ranking_metric] - mean_val
            
            base = alt.Chart(ranking_df).encode(
                y=alt.Y('label_full:N', sort='-x', title=None)
            )
            
            rule = base.mark_rule(color='#e5e7eb').encode(
                x=alt.value(0),
                x2=alt.X2('deviation:Q')
            )
            
            points = base.mark_circle(size=100).encode(
                x=alt.X('deviation:Q', title=f'{ranking_metric.upper()} deviation from mean ({mean_val:.4f})'),
                color=alt.condition(
                    'datum.deviation > 0',
                    alt.value('#059669'),
                    alt.value('#dc2626')
                ),
                tooltip=['rank', 'label_full', alt.Tooltip(ranking_metric, format='.4f'), alt.Tooltip('deviation', format='.4f')]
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
    
    # ==================== DISTRIBUTION ====================
    st.subheader("Distribution & Efficiency")
    
    c_left, c_right = st.columns(2)
    
    with c_left:
        st.markdown("**Distribution by Embedder**")
        try:
            strip_metric = ranking_metric if ranking_metric in normalized_metrics else (normalized_metrics[0] if normalized_metrics else all_metrics[0])
            
            if len(evals_df) >= 2 and 'embedder' in evals_df.columns:
                strip = alt.Chart(evals_df).mark_circle(size=60).encode(
                    x=alt.X('embedder:N', title=None),
                    y=alt.Y(f'{strip_metric}:Q', title=strip_metric.upper(), scale=alt.Scale(zero=False)),
                    color=alt.Color('chunker:N', legend=alt.Legend(title="Chunker", orient='bottom')) if 'chunker' in evals_df.columns else alt.value('#2563eb'),
                    xOffset='jitter:Q',
                    tooltip=['label_full', strip_metric]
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
                    
                    scatter = alt.Chart(frontier).mark_circle(size=100).encode(
                        x=alt.X('duration:Q', title='Runtime (s)'),
                        y=alt.Y(f'{frontier_metric}:Q', title=frontier_metric.upper()),
                        color=color_enc,
                        tooltip=[col for col in group_cols if col != 'job_id'] + [alt.Tooltip(f'{frontier_metric}:Q', format='.4f')]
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
# MAIN
# ==============================================================================
def main():
    inject_css()
    
    # Load Data
    working_dir = DEFAULT_WORKING_DIR
    reg_df, evals_df = load_data(working_dir)
    
    # Sidebar with Navigation
    with st.sidebar:
        st.header("RAG Lab")
        
        # Navigation using radio (preserves state)
        st.subheader("Navigation")
        page = st.radio(
            "Go to:",
            ["Analysis", "Pipeline Status", "Metrics Guide"],
            key="nav_radio",
            label_visibility="collapsed"
        )
        
        st.divider()
        
        working_dir = st.text_input("Data Directory", value=DEFAULT_WORKING_DIR, key="working_dir_input")
        
        if working_dir != DEFAULT_WORKING_DIR:
            reg_df, evals_df = load_data(working_dir)
        
        if st.button("Refresh", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    if reg_df.empty and evals_df.empty:
        st.warning("No data found.")
        st.stop()

    # Render selected page
    if page == "Pipeline Status":
        render_pipeline_status(reg_df)
    elif page == "Analysis":
        render_analysis(evals_df, reg_df)
    elif page == "Metrics Guide":
        render_metrics_guide(evals_df)

if __name__ == "__main__":
    main()
