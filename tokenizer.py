"""Tokenization utilities for LLM X-Ray."""

from typing import Any, Dict, List


def format_token_display(token: str, decoded: str) -> str:
    """Format a token string for clean display in tables and charts."""
    clean = decoded.replace("\n", "\\n").replace("\t", "\\t")
    if clean == "":
        return repr(token)
    if clean == " ":
        return "␣"
    return clean


def inspect_tokenization(tokenizer: Any, prompt: str) -> Dict[str, Any]:
    """
    Tokenize a prompt and return tokens, token IDs, and display labels.

    Args:
        tokenizer: Hugging Face AutoTokenizer instance.
        prompt: Raw user prompt text.

    Returns:
        Dictionary containing input_ids tensor, token_ids list,
        raw_tokens list, and display_tokens list.
    """
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"]
    token_ids: List[int] = input_ids[0].tolist()
    raw_tokens: List[str] = tokenizer.convert_ids_to_tokens(token_ids)
    decoded_tokens: List[str] = [tokenizer.decode([tid]) for tid in token_ids]
    display_tokens: List[str] = [
        format_token_display(raw, dec) for raw, dec in zip(raw_tokens, decoded_tokens)
    ]

    return {
        "prompt": prompt,
        "input_ids": input_ids,
        "token_ids": token_ids,
        "raw_tokens": raw_tokens,
        "decoded_tokens": decoded_tokens,
        "display_tokens": display_tokens,
    }
