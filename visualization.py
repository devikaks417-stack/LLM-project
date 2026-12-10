"""Plotly visualization helpers for LLM X-Ray."""

from typing import Any, Dict, List
import numpy as np
import plotly.graph_objects as go

try:
    from sklearn.decomposition import PCA
except ImportError:
    PCA = None


def _compute_pca(vectors: np.ndarray, n_components: int):
    """Compute PCA using scikit-learn, with a pure-NumPy SVD fallback."""
    if PCA is not None:
        pca = PCA(n_components=n_components)
        reduced = pca.fit_transform(vectors)
        return reduced, pca.explained_variance_ratio_

    centered = vectors - np.mean(vectors, axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    reduced = u[:, :n_components] * s[:n_components]
    total_var = np.sum(s ** 2)
    explained = (s[:n_components] ** 2) / total_var if total_var > 0 else np.zeros(n_components)
    return reduced, explained


def _indexed_labels(tokens: List[str]) -> List[str]:
    """Create unique axis labels while preserving token order."""
    return [f"[{idx}] {tok}" for idx, tok in enumerate(tokens)]


def plot_pca_2d(
    vectors: np.ndarray,
    tokens: List[str],
    title: str = "2D PCA Projection",
) -> go.Figure:
    """
    Project high-dimensional token vectors to 2D using PCA.

    Handles single-token prompts gracefully without raising a sklearn error.
    """
    n_tokens = len(tokens)
    labels = _indexed_labels(tokens)

    if n_tokens == 0:
        fig = go.Figure()
        fig.update_layout(title=title)
        return fig

    if n_tokens == 1:
        coords = np.array([[0.0, 0.0]])
        explained = [0.0, 0.0]
        subtitle = " (single token: PCA requires 2+ tokens)"
    else:
        n_components = min(2, n_tokens, vectors.shape[1])
        reduced, explained_ratio = _compute_pca(vectors, n_components)
        if n_components == 1:
            coords = np.column_stack([reduced[:, 0], np.zeros(n_tokens)])
            explained = [float(explained_ratio[0] * 100), 0.0]
        else:
            coords = reduced
            explained = [
                float(explained_ratio[0] * 100),
                float(explained_ratio[1] * 100),
            ]
        subtitle = ""

    fig = go.Figure(
        data=go.Scatter(
            x=coords[:, 0],
            y=coords[:, 1],
            mode="markers+text",
            text=tokens,
            textposition="top center",
            customdata=list(zip(labels, np.linalg.norm(vectors, axis=1))),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "PC1: %{x:.3f}<br>"
                "PC2: %{y:.3f}<br>"
                "L2 Norm: %{customdata[1]:.3f}<extra></extra>"
            ),
            marker=dict(
                size=12,
                color=list(range(n_tokens)),
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Token Pos"),
            ),
        )
    )
    fig.update_layout(
        title=f"{title}{subtitle}",
        xaxis_title=f"PC1 ({explained[0]:.1f}% var)",
        yaxis_title=f"PC2 ({explained[1]:.1f}% var)",
        height=440,
        template="plotly_white",
    )
    return fig


def plot_embedding_slice_heatmap(
    vectors: np.ndarray,
    tokens: List[str],
    max_dims: int = 64,
    title: str = "Embedding Vector Values (First 64 Dimensions)",
) -> go.Figure:
    """Visualize the first N dimensions of each token's embedding vector."""
    labels = _indexed_labels(tokens)
    dims = min(max_dims, vectors.shape[1])
    sliced = vectors[:, :dims]

    fig = go.Figure(
        data=go.Heatmap(
            z=sliced,
            x=[f"d{i}" for i in range(dims)],
            y=labels,
            colorscale="RdBu",
            zmid=0.0,
            hovertemplate=(
                "Token: %{y}<br>Dim: %{x}<br>Value: %{z:.4f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Embedding Dimension",
        yaxis_title="Token",
        yaxis=dict(autorange="reversed"),
        height=max(260, 45 * len(tokens) + 120),
        template="plotly_white",
    )
    return fig


def plot_attention_heatmap(
    attention_matrix: np.ndarray,
    tokens: List[str],
    layer_num: int,
    head_num: int,
) -> go.Figure:
    """Plot a causal attention heatmap for a given layer and head."""
    labels = _indexed_labels(tokens)
    fig = go.Figure(
        data=go.Heatmap(
            z=attention_matrix,
            x=labels,
            y=labels,
            colorscale="Blues",
            zmin=0.0,
            zmax=1.0,
            hovertemplate=(
                "Query (from): %{y}<br>"
                "Key (attends to): %{x}<br>"
                "Attention Weight: %{z:.4f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"Attention Heatmap — Layer {layer_num}, Head {head_num}",
        xaxis_title="Key Token (Attended To)",
        yaxis_title="Query Token (Attending)",
        yaxis=dict(autorange="reversed"),
        height=max(360, 40 * len(tokens) + 160),
        template="plotly_white",
    )
    return fig


def plot_layer_norms(
    hidden_states: List[np.ndarray],
    tokens: List[str],
) -> go.Figure:
    """Plot mean L2 norm across all Transformer layers (0 = Embeddings, 1..28 = Layers)."""
    layer_indices = list(range(len(hidden_states)))
    layer_names = ["Emb"] + [f"L{i}" for i in range(1, len(hidden_states))]
    mean_norms = [float(np.mean(np.linalg.norm(hs, axis=1))) for hs in hidden_states]

    fig = go.Figure(
        data=go.Scatter(
            x=layer_names,
            y=mean_norms,
            mode="lines+markers",
            line=dict(width=3, color="#2563eb"),
            marker=dict(size=8),
            hovertemplate="Stage: %{x}<br>Mean L2 Norm: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Hidden State Magnitude Across Transformer Layers",
        xaxis_title="Layer (Emb → Layer 1 .. Layer 28)",
        yaxis_title="Mean Token L2 Norm",
        height=360,
        template="plotly_white",
    )
    return fig


def plot_logits_bar_chart(
    predictions: List[Dict[str, Any]],
    title: str = "Top Next-Token Probabilities",
) -> go.Figure:
    """Plot a bar chart of top predicted next tokens and their probabilities."""
    tokens = [p["token"] for p in predictions]
    probs_pct = [p["probability_pct"] for p in predictions]
    logits = [p["logit"] for p in predictions]

    fig = go.Figure(
        data=go.Bar(
            x=tokens,
            y=probs_pct,
            text=[f"{p:.1f}%" for p in probs_pct],
            textposition="outside",
            customdata=logits,
            marker_color="#1d4ed8",
            hovertemplate=(
                "Token: <b>%{x}</b><br>"
                "Probability: %{y:.2f}%<br>"
                "Logit: %{customdata:.3f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Candidate Next Token",
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, max(probs_pct + [10]) * 1.18]),
        height=400,
        template="plotly_white",
    )
    return fig
