"""LLM X-Ray — Interactive Visualization of Local LLM Inference."""

import numpy as np
import streamlit as st

from model import MODEL_ID, MODEL_URL, load_model_and_tokenizer, run_xray_inference
from visualization import (
    plot_attention_heatmap,
    plot_embedding_slice_heatmap,
    plot_layer_norms,
    plot_logits_bar_chart,
    plot_pca_2d,
)

st.set_page_config(
    page_title="LLM X-Ray | Qwen2.5-1.5B-Instruct",
    page_icon="🔬",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading Qwen/Qwen2.5-1.5B-Instruct locally...")
def get_cached_model():
    """Load and cache the local Hugging Face model and tokenizer."""
    return load_model_and_tokenizer(MODEL_ID)


def render_markdown_table(rows):
    """Render a list of dicts as a Markdown table without requiring pandas."""
    if not rows:
        return
    headers = list(rows[0].keys())
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| "
        + " | ".join(str(r[h]).replace("|", "\\|").replace("\n", " ") for h in headers)
        + " |"
        for r in rows
    ]
    st.markdown("\n".join([header_line, sep_line] + body_lines))


def render_backend_workflow(xray_data=None, model_info=None):
    """Render the complete PRD backend inference workflow."""
    st.markdown("### Backend Inference Workflow")
    if xray_data is None:
        st.info(
            "**Core Flow:** `Prompt` → `Tokenization` → `Token IDs` → "
            "`Embeddings` → `Transformer Layers (28)` → `Attention` → "
            "`Hidden States` → `Logits` → `Softmax Probabilities` → "
            "`Next-Token Prediction` → `Final Response`"
        )
        return

    n_tok = len(xray_data["tokenization"]["token_ids"])
    emb_dim = xray_data["input_embeddings"].shape[1]
    n_layers = model_info["num_layers"]
    n_heads = model_info["num_heads"]
    vocab_size = model_info["vocab_size"]
    n_gen = len(xray_data["generation_steps"])

    cols = st.columns(5)
    cols[0].metric("1. Tokenization", f"{n_tok} tokens", "Prompt → IDs")
    cols[1].metric("2. Embeddings", f"({n_tok}, {emb_dim})", "Vector Lookup")
    cols[2].metric(
        "3. Transformer", f"{n_layers} layers", f"{n_heads} heads / layer"
    )
    cols[3].metric("4. LM Head & Logits", f"{vocab_size:,}", "Softmax → Probs")
    cols[4].metric("5. Generation", f"{n_gen} tokens", "Autoregressive")

    st.caption(
        "Pipeline: Prompt → Tokenization → Token IDs → Embeddings → "
        "28 Transformer Layers (Self-Attention + MLP) → Hidden States → "
        "LM Head → Logits → Softmax Probabilities → Token-by-Token Response"
    )


def main():
    st.title("🔬 LLM X-RAY")
    st.markdown(
        f"**Interactive Visualization of Local LLM Inference** — Model: "
        f"[`{MODEL_ID}`]({MODEL_URL})"
    )

    model_info = st.session_state.get(
        "model_info",
        {
            "model_id": MODEL_ID,
            "model_url": MODEL_URL,
            "device": "cpu",
            "dtype": "torch.float32",
            "num_layers": 28,
            "num_heads": 12,
            "hidden_size": 1536,
            "vocab_size": 151936,
        },
    )

    # Sidebar: Optional Generation & Inspection Controls (PRD Section 6)
    with st.sidebar:
        st.header("Controls")
        if "model_info" in st.session_state:
            st.success(
                f"Model loaded on **{model_info['device'].upper()}** ({model_info['dtype']})"
            )
        else:
            st.info("Model will load locally on first **Generate** click.")
        st.divider()

        st.subheader("Generation Parameters")
        temperature = st.slider(
            "Temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.05
        )
        top_k = st.slider("Top-K", min_value=1, max_value=100, value=50, step=1)
        top_p = st.slider("Top-P", min_value=0.1, max_value=1.0, value=0.9, step=0.05)
        max_new_tokens = st.slider(
            "Maximum new tokens", min_value=16, max_value=512, value=64, step=16
        )

        st.divider()
        st.subheader("X-Ray Layer & Head")
        selected_layer = st.slider(
            "Transformer layer",
            min_value=1,
            max_value=model_info["num_layers"],
            value=min(12, model_info["num_layers"]),
        )
        selected_head = st.slider(
            "Attention head",
            min_value=1,
            max_value=model_info["num_heads"],
            value=min(4, model_info["num_heads"]),
        )

    # Prompt Input Area (PRD Step 3 & Section 5)
    prompt = st.text_area(
        "Enter your prompt",
        value="What is AI?",
        height=90,
        placeholder="Ask any question or enter a prompt...",
    )
    generate_clicked = st.button("Generate", type="primary")

    if generate_clicked:
        try:
            with st.spinner("Loading Qwen/Qwen2.5-1.5B-Instruct locally..."):
                tokenizer, model, device, loaded_info = get_cached_model()
                st.session_state["model_info"] = loaded_info
                model_info = loaded_info
        except ImportError as exc:
            st.error(
                f"Missing required dependency: {exc}. "
                "Install dependencies with `.venv\\Scripts\\python.exe -m pip install -r requirements.txt`."
            )
        except Exception as exc:
            st.error(
                f"Failed to load local model `{MODEL_ID}`: {exc}\n\n"
                "Ensure the model weights are cached locally or internet access is available for the first download."
            )
        else:
            with st.spinner("Running local inference & extracting X-Ray internals..."):
                try:
                    st.session_state["xray_data"] = run_xray_inference(
                        tokenizer=tokenizer,
                        model=model,
                        device=device,
                        prompt=prompt,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        max_new_tokens=max_new_tokens,
                    )
                except Exception as exc:
                    st.error(f"Inference failed: {exc}")

    xray = st.session_state.get("xray_data")

    # Navigation Tabs (PRD Section 5)
    tab_chat, tab_tokens, tab_embed, tab_attn, tab_layers, tab_logits, tab_gen = (
        st.tabs(
            [
                "💬 Chat",
                "🔤 Tokens",
                "🧭 Embeddings",
                "🎯 Attention",
                "🧱 Layers",
                "📊 Logits",
                "⚡ Generation",
            ]
        )
    )

    # 1. Chat Tab
    with tab_chat:
        render_backend_workflow(xray, model_info)
        st.divider()
        st.subheader("Response")
        if xray is None:
            st.info("Enter a prompt above and click **Generate** to run local inference.")
        else:
            st.markdown(xray["response"])

    # 2. Tokens Tab (PRD Step 4)
    with tab_tokens:
        st.subheader("Step 4 — Tokenization")
        st.code("Input → Tokenizer → Tokens → Token IDs", language="text")
        if xray is None:
            st.info("Click **Generate** to inspect tokenization and token IDs.")
        else:
            tok_info = xray["tokenization"]
            st.markdown(f"**Input:** `{tok_info['prompt']}`")
            st.markdown("**Tokens:** `" + " | ".join(tok_info["display_tokens"]) + "`")
            st.markdown(
                "**Token IDs:** `"
                + " | ".join(str(tid) for tid in tok_info["token_ids"])
                + "`"
            )

            rows = [
                {
                    "Position": idx,
                    "Token": disp,
                    "Raw Vocab Token": raw,
                    "Token ID": tid,
                }
                for idx, (disp, raw, tid) in enumerate(
                    zip(
                        tok_info["display_tokens"],
                        tok_info["raw_tokens"],
                        tok_info["token_ids"],
                    )
                )
            ]
            render_markdown_table(rows)

    # 3. Embeddings Tab (PRD Step 5)
    with tab_embed:
        st.subheader("Step 5 — Input Embeddings")
        st.code("Token → Token ID → Embedding Vector", language="text")
        if xray is None:
            st.info("Click **Generate** to inspect input embeddings and 2D PCA.")
        else:
            embeds = xray["input_embeddings"]
            tokens = xray["tokenization"]["display_tokens"]
            token_ids = xray["tokenization"]["token_ids"]

            c1, c2, c3 = st.columns(3)
            c1.metric("Embedding Dimension", embeds.shape[1])
            c2.metric("Sequence Length", embeds.shape[0])
            c3.metric("Mean L2 Norm", f"{float(np.mean(np.linalg.norm(embeds, axis=1))):.3f}")

            if len(tokens) > 0:
                tok_choice = st.selectbox(
                    "Inspect embedding vector for token",
                    options=list(range(len(tokens))),
                    format_func=lambda i: f"[{i}] {tokens[i]} (ID: {token_ids[i]})",
                )
                vec = embeds[tok_choice]
                st.markdown(
                    f"**Vector Statistics** — Min: `{vec.min():.4f}` | "
                    f"Max: `{vec.max():.4f}` | Mean: `{vec.mean():.4f}` | "
                    f"Std: `{vec.std():.4f}` | L2 Norm: `{np.linalg.norm(vec):.4f}`"
                )
                st.markdown("**First 24 values:**")
                st.code(str(np.round(vec[:24], 4).tolist()), language="text")

            st.plotly_chart(
                plot_pca_2d(embeds, tokens, title="2D PCA of Input Token Embeddings"),
                width="stretch",
            )
            st.plotly_chart(
                plot_embedding_slice_heatmap(embeds, tokens),
                width="stretch",
            )

    # 4. Attention Tab (PRD Step 7)
    with tab_attn:
        st.subheader("Step 7 — Attention Visualization")
        if xray is None:
            st.info("Click **Generate** to inspect attention heatmaps.")
        elif not xray["attentions"]:
            st.warning("Attention weights were not returned by this model configuration.")
        else:
            st.caption(
                f"Showing causal self-attention weights for **Layer {selected_layer}**, "
                f"**Head {selected_head}** (adjust in the sidebar)."
            )
            attn_matrix = xray["attentions"][selected_layer - 1][selected_head - 1]
            st.plotly_chart(
                plot_attention_heatmap(
                    attn_matrix,
                    xray["tokenization"]["display_tokens"],
                    layer_num=selected_layer,
                    head_num=selected_head,
                ),
                width="stretch",
            )

    # 5. Layers Tab (PRD Step 6 & Step 8)
    with tab_layers:
        st.subheader("Steps 6 & 8 — Transformer Architecture & Hidden States")
        st.code(
            "Embeddings → Layer 1 → Layer 2 → ... → Layer 28 → Output",
            language="text",
        )
        if xray is None:
            st.info("Click **Generate** to inspect Transformer layer hidden states.")
        elif not xray["hidden_states"]:
            st.warning("Hidden states were not returned by this model configuration.")
        else:
            preset_layers = [1, 10, 20, model_info["num_layers"]]
            layer_view = st.radio(
                "Quick-select Hidden State Layer (or use sidebar slider)",
                options=sorted(set(preset_layers + [selected_layer])),
                index=sorted(set(preset_layers + [selected_layer])).index(selected_layer),
                horizontal=True,
                format_func=lambda l: f"Layer {l}",
            )

            hs = xray["hidden_states"][layer_view]
            st.markdown(
                f"**Layer {layer_view} Hidden State Shape:** `{hs.shape}` | "
                f"Min: `{hs.min():.3f}` | Max: `{hs.max():.3f}` | "
                f"Mean: `{hs.mean():.4f}` | Std: `{hs.std():.3f}`"
            )

            st.plotly_chart(
                plot_layer_norms(
                    xray["hidden_states"], xray["tokenization"]["display_tokens"]
                ),
                width="stretch",
            )
            st.plotly_chart(
                plot_pca_2d(
                    hs,
                    xray["tokenization"]["display_tokens"],
                    title=f"2D PCA of Layer {layer_view} Hidden States",
                ),
                width="stretch",
            )

    # 6. Logits Tab (PRD Step 9)
    with tab_logits:
        st.subheader("Step 9 — Logits & Softmax Probabilities")
        st.code(
            "Hidden State → LM Head → Logits → Softmax → Probabilities",
            language="text",
        )
        if xray is None:
            st.info("Click **Generate** to inspect next-token logits and probabilities.")
        else:
            steps = xray["generation_steps"]
            source_options = ["Raw Prompt Next Token"] + [
                f"Generated Step {s['step']}: {s['token']}" for s in steps
            ]
            chosen_source = st.selectbox(
                "Select prediction step to inspect", options=source_options
            )

            if chosen_source == "Raw Prompt Next Token":
                preds = xray["prompt_next_predictions"]
                chart_title = "Top Next-Token Probabilities (After Prompt)"
            else:
                step_idx = source_options.index(chosen_source) - 1
                preds = steps[step_idx]["top_predictions"]
                chart_title = (
                    f"Top Candidate Probabilities at Generation Step {step_idx + 1}"
                )

            st.plotly_chart(
                plot_logits_bar_chart(preds, title=chart_title),
                width="stretch",
            )
            render_markdown_table(
                [
                    {
                        "Token": p["token"],
                        "Token ID": p["token_id"],
                        "Probability (%)": round(p["probability_pct"], 2),
                        "Logit": round(p["logit"], 3),
                    }
                    for p in preds
                ]
            )

    # 7. Generation Tab (PRD Step 10)
    with tab_gen:
        st.subheader("Step 10 — Token-by-Token Generation")
        st.code(
            "Prompt → Token 1 → Token 2 → Token 3 → ... → Final Response",
            language="text",
        )
        if xray is None:
            st.info("Click **Generate** to observe token-by-token generation.")
        else:
            steps = xray["generation_steps"]
            if not steps:
                st.warning("No tokens were generated.")
            else:
                step_num = (
                    st.slider(
                        "Scrub generation step",
                        min_value=1,
                        max_value=len(steps),
                        value=len(steps),
                    )
                    if len(steps) > 1
                    else 1
                )
                current = steps[step_num - 1]
                st.markdown(
                    f"**Step {current['step']} / {len(steps)}** — Chosen Token: "
                    f"`{current['token']}` (ID: `{current['token_id']}`)"
                )
                st.info(current["cumulative_text"])

                with st.expander("View full step-by-step progression", expanded=True):
                    lines = [
                        f"→ {s['cumulative_text']}"
                        for s in steps[: min(len(steps), 30)]
                    ]
                    st.code("\n".join(lines), language="text")


if __name__ == "__main__":
    main()
