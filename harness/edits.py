"""Which weight edits are allowed. Checked when an edit is saved and again before it is used."""
import re

import torch

# Tensors that can't be edited: the embedding (tied to the output layer) and the final norm.
DEFAULT_PROTECTED = [r"embed_tokens", r"lm_head", r"^model\.norm\."]
SCALE_TOL = 1e-3  # relative residual below which an edit counts as a whole-tensor rescale


def edit_file_name(name):
    return f"{name}.safetensors"


def name_from_file(path):
    return path.name[: -len(".safetensors")]


def check_edit(name, new, orig, protected=DEFAULT_PROTECTED):
    """Return None if the edit is allowed, else why it is refused."""
    if any(re.search(p, name) for p in protected):
        return f"{name} is protected (the embedding, output layer and final norm can't be edited)"
    if tuple(new.shape) != tuple(orig.shape):
        return f"shape {tuple(new.shape)} doesn't match the original {tuple(orig.shape)}"
    new, orig = new.detach().float().cpu(), orig.detach().float().cpu()
    if not torch.isfinite(new).all():
        return "contains NaN or inf"
    if torch.equal(new, orig):
        return "identical to the original (use drop_edit to undo an edit)"
    oo = (orig * orig).sum()
    if oo > 0:
        c = (new * orig).sum() / oo
        if (new - c * orig).norm() <= SCALE_TOL * new.norm():
            return f"only scales the whole tensor (by {c.item():.4g}), which isn't allowed"
    return None
