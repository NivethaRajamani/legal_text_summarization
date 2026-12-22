"""Pipeline inspector: exposes each internal stage for the explanation video (brief section 7)."""
from __future__ import annotations

from .preprocessing import clean_text


def _disp(token: str) -> str:
    return token.replace("\u0120", " ").replace("\u010a", "\u21b5")   # byte-level BPE markers -> readable


def dry_run(summ, text: str, steps: int = 8, heat_tokens: int = 20) -> dict:
    torch, tok, model = summ._torch, summ.tok, summ.model
    cleaned = clean_text(text)
    if len(cleaned) < 20:
        raise ValueError("The document is too short to inspect.")

    # 1-2. cleaning and tokenisation
    n_full = summ.count_tokens(cleaned)
    enc = tok(cleaned, max_length=summ.s.max_input_tokens, truncation=True, return_tensors="pt").to(model.device)
    ids = enc["input_ids"][0].tolist()
    tokens = [_disp(t) for t in tok.convert_ids_to_tokens(ids)]
    shown = min(len(ids), 40)

    # 3. architecture
    c = model.config
    try:
        pos_shape = list(model.model.encoder.embed_positions.weight.shape)
    except Exception:
        pos_shape = None
    architecture = {
        "d_model": c.d_model, "encoder_layers": c.encoder_layers, "decoder_layers": c.decoder_layers,
        "attention_heads": c.encoder_attention_heads, "max_positions": c.max_position_embeddings,
        "positional_embedding_table": pos_shape, "parameters_millions": summ.info()["parameters_millions"],
        "device": summ.device,
    }

    with torch.inference_mode():
        # 4. encoder: full multi-head self-attention
        encoder_out = model.get_encoder()(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                          output_attentions=True)
        attn, heat, heat_tokens_out, attn_shape = getattr(encoder_out, "attentions", None), None, None, None
        if attn and attn[0] is not None:
            attn_shape = list(attn[0].shape)
            k = min(heat_tokens, attn[0].shape[-1])
            heat = [[round(v, 4) for v in row] for row in attn[0][0].float().mean(0)[:k, :k].cpu().tolist()]
            heat_tokens_out = tokens[:k]

        # 5. decoder: first greedy steps with top-3 candidates
        dec = torch.tensor([[model.config.decoder_start_token_id]], device=model.device)
        decoder_steps = []
        for i in range(max(1, min(steps, 16))):
            out = model(encoder_outputs=encoder_out, attention_mask=enc["attention_mask"], decoder_input_ids=dec)
            probs = out.logits[0, -1].float().softmax(-1)
            top = probs.topk(3)
            cands = [{"token": _disp(tok.convert_ids_to_tokens([int(j)])[0]), "prob": round(float(v), 4)}
                     for v, j in zip(top.values, top.indices)]
            decoder_steps.append({"step": i + 1, "chosen": cands[0]["token"], "candidates": cands})
            dec = torch.cat([dec, top.indices[:1].view(1, 1)], dim=1)

    return {
        "cleaned_preview": cleaned[:400],
        "tokenisation": {"total_tokens": n_full, "window": summ.s.max_input_tokens, "truncated": n_full > summ.window,
                         "tokens": tokens[:shown], "ids": ids[:shown]},
        "architecture": architecture,
        "encoder": {"output_shape": list(encoder_out.last_hidden_state.shape), "attention_shape": attn_shape,
                    "heatmap": heat, "heatmap_tokens": heat_tokens_out},
        "decoder": {"steps": decoder_steps},
    }
