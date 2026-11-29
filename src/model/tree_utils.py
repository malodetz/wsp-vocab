"""List-aware copy-on-write helpers for MLX parameter trees (dicts and lists of modules). P19/P24."""
from __future__ import annotations


def tree_get(tree, path):
    node = tree
    for pp in path:
        node = node[int(pp)] if isinstance(node, list) else node[pp]
    return node


def tree_set(tree, path, value):
    """Return a new tree with `value` at `path`; untouched branches are shared (no mutation of the input)."""
    if not path:
        return value
    pp = path[0]
    if isinstance(tree, list):
        i = int(pp)
        new = list(tree)
        new[i] = tree_set(tree[i], path[1:], value)
        return new
    new = dict(tree)
    new[pp] = tree_set(tree[pp], path[1:], value)
    return new


def resolve_tensor_path(tree, path: str):
    """Accept the MLX path ('language_model.model.layers.0.x.weight') and the short forms the editor may write
    ('model.layers.0.x.weight' or 'layers.0.x.weight'); return the full path that exists in the tree, else raise
    a ValueError naming the valid prefixes."""
    cands = [path, f"language_model.{path}", f"language_model.model.{path}"]
    for c in cands:
        try:
            tree_get(tree, c.split("."))
            return c
        except (KeyError, IndexError, ValueError):
            continue
    raise ValueError(f"tensor path '{path}' not found; valid forms: 'language_model.model.layers.<i>.<name>.weight', 'model.layers.<i>...', 'layers.<i>...'")
