"""Per-pass readout of a looped Inkling model from ONE forward pass.

Every pass restarts from the prelude's output and only receives messages from the pass before
it, so the state after pass t does not depend on how many passes follow. We run T passes once,
keep the state after each, and send each through the coda (the layers after the loop), the final
norm and the LM head. The result equals running the model with loop_num_passes=t (see tests).
"""
import torch


def text_parts(model):
    """(text model, lm_head, softcap) for the text-only or the multimodal class."""
    inner = model.model
    return getattr(inner, "language_model", inner), model.lm_head, model.logit_softcap


@torch.no_grad()
def per_pass_readout(model, input_ids, max_passes, attention_mask=None):
    """Returns (logits [batch, T, vocab] at the last position, rel_change [batch, T]).

    Pad batches on the LEFT, so that the last position is the last token of every prompt.
    """
    text, head, cap = text_parts(model)
    cfg = text.config
    end = cfg.loop_layer_index_end
    states, layer_kwargs = [], {}

    def after_core(module, args, output):
        states.append((output, args[1]))          # hidden states, block states

    def grab(module, args, kwargs):               # masks and positions, per attention type
        layer_kwargs.setdefault(module.attention_type, dict(kwargs))

    hooks = [text.layers[end - 1].register_forward_hook(after_core)]
    hooks += [l.register_forward_pre_hook(grab, with_kwargs=True) for l in text.layers[:cfg.loop_layer_index_start]]
    old = cfg.loop_num_passes
    cfg.loop_num_passes = max_passes
    try:
        text(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        cfg.loop_num_passes = old
        for h in hooks:
            h.remove()
    assert len(states) == max_passes
    logits, rel = [], []
    for t, (h, blocks) in enumerate(states):
        if t == 0:
            rel.append(torch.full((h.shape[0],), float("nan")))
        else:
            a, b = h[:, -1].float(), states[t - 1][0][:, -1].float()
            rel.append(((a - b).norm(dim=-1) / a.norm(dim=-1)).cpu())
        for layer in text.layers[end:]:
            new = layer(h, blocks, **layer_kwargs[layer.attention_type])
            if layer.is_block_boundary:
                blocks = torch.cat([blocks.to(h.device), h.unsqueeze(-2)], dim=-2)
            h = new
        out = text.norm(text.final_input(blocks, h)[0]).to(text.embed_tokens.weight.dtype)
        logits.append(cap(head(out[:, -1:]).float())[:, -1].cpu())
    return torch.stack(logits, 1), torch.stack(rel, 1)
