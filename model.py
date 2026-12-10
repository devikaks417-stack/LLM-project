
"""Model loading and X-Ray inference logic for Qwen/Qwen2.5-1.5B-Instruct."""

from typing import Any, Dict, List, Tuple
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tokenizer import format_token_display, inspect_tokenization

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_URL = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct"


def get_device() -> str:
    """Return the best available compute device."""
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model_and_tokenizer(
    model_id: str = MODEL_ID,
) -> Tuple[Any, Any, str, Dict[str, Any]]:
    """
    Load the Hugging Face tokenizer and causal LM locally.

    Uses eager attention so attention weights can be extracted cleanly
    during inference.
    """
    device = get_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, local_files_only=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            attn_implementation="eager",
            use_kernels=False,
            local_files_only=True,
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            attn_implementation="eager",
            use_kernels=False,
        )
    try:
        model.to(device)
    except Exception:
        device = "cpu"
        dtype = torch.float32
        model = model.to(device=device, dtype=dtype)
    model.eval()

    model_info = {
        "model_id": model_id,
        "model_url": MODEL_URL,
        "device": device,
        "dtype": str(dtype),
        "num_layers": int(getattr(model.config, "num_hidden_layers", 28)),
        "num_heads": int(getattr(model.config, "num_attention_heads", 12)),
        "hidden_size": int(getattr(model.config, "hidden_size", 1536)),
        "vocab_size": int(getattr(model.config, "vocab_size", 151936)),
    }
    return tokenizer, model, device, model_info


def extract_top_predictions(
    logits: torch.Tensor, tokenizer: Any, top_n: int = 10
) -> List[Dict[str, Any]]:
    """Convert raw logits into top-N tokens and softmax probabilities."""
    probs = torch.softmax(logits.float(), dim=-1)
    top_probs, top_indices = torch.topk(probs, k=min(top_n, probs.shape[-1]))
    top_logits = logits.float()[top_indices]

    predictions: List[Dict[str, Any]] = []
    for idx, prob, logit in zip(
        top_indices.tolist(), top_probs.tolist(), top_logits.tolist()
    ):
        raw_tok = tokenizer.convert_ids_to_tokens([idx])[0]
        dec_tok = tokenizer.decode([idx])
        predictions.append(
            {
                "token_id": idx,
                "token": format_token_display(raw_tok, dec_tok),
                "raw_token": raw_tok,
                "logit": float(logit),
                "probability": float(prob),
                "probability_pct": float(prob * 100.0),
            }
        )
    return predictions


def run_xray_inference(
    tokenizer: Any,
    model: Any,
    device: str,
    prompt: str,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    """
    Run both X-Ray inspection on the prompt and instruction-tuned generation.

    Returns tokenization, input embeddings, per-layer attentions, per-layer
    hidden states, next-token logits/probabilities, and token-by-token generation.
    """
    clean_prompt = prompt.strip() or "What is AI?"

    # 1. Inspect raw prompt tokenization & internal states
    tok_info = inspect_tokenization(tokenizer, clean_prompt)
    prompt_ids = tok_info["input_ids"].to(device)

    with torch.no_grad():
        embed_layer = model.get_input_embeddings()
        input_embeds = (
            embed_layer(prompt_ids)[0].detach().float().cpu().numpy()
        )

        forward_out = model(
            prompt_ids,
            output_attentions=True,
            output_hidden_states=True,
            use_cache=False,
        )

        attentions = (
            [
                layer_attn[0].detach().float().cpu().numpy()
                for layer_attn in forward_out.attentions
            ]
            if forward_out.attentions is not None
            else []
        )
        hidden_states = (
            [
                layer_hs[0].detach().float().cpu().numpy()
                for layer_hs in forward_out.hidden_states
            ]
            if forward_out.hidden_states is not None
            else []
        )
        prompt_next_predictions = extract_top_predictions(
            forward_out.logits[0, -1, :], tokenizer, top_n=10
        )

    # 2. Generate response using Qwen2.5 Instruct chat template
    messages = [{"role": "user", "content": clean_prompt}]
    chat_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    chat_inputs = tokenizer(chat_text, return_tensors="pt").to(device)
    chat_input_len = chat_inputs["input_ids"].shape[1]

    do_sample = temperature > 0.0
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": do_sample,
        "return_dict_in_generate": True,
        "output_scores": True,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_k"] = int(top_k)
        gen_kwargs["top_p"] = float(top_p)

    with torch.no_grad():
        gen_out = model.generate(**chat_inputs, **gen_kwargs)

    generated_ids = gen_out.sequences[0][chat_input_len:].tolist()
    response_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    generation_steps: List[Dict[str, Any]] = []
    for step_idx, (tok_id, step_scores) in enumerate(
        zip(generated_ids, gen_out.scores)
    ):
        raw_tok = tokenizer.convert_ids_to_tokens([tok_id])[0]
        dec_tok = tokenizer.decode([tok_id])
        cumulative = tokenizer.decode(
            generated_ids[: step_idx + 1], skip_special_tokens=True
        )
        generation_steps.append(
            {
                "step": step_idx + 1,
                "token_id": int(tok_id),
                "token": format_token_display(raw_tok, dec_tok),
                "cumulative_text": cumulative,
                "top_predictions": extract_top_predictions(
                    step_scores[0], tokenizer, top_n=10
                ),
            }
        )

    return {
        "prompt": clean_prompt,
        "tokenization": tok_info,
        "input_embeddings": input_embeds,
        "attentions": attentions,
        "hidden_states": hidden_states,
        "prompt_next_predictions": prompt_next_predictions,
        "response": response_text,
        "generation_steps": generation_steps,
    }
