import os


def create_backend(runner):
    from .backend import MSA2Backend

    return MSA2Backend(runner)


def register():
    selected = {s.strip() for s in os.getenv("SGLANG_PLUGINS", "").split(",")}
    if "hcu_minimax_m4" not in selected:
        return
    from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS

    if ATTENTION_BACKENDS.setdefault("hcu_msa2", create_backend) is not create_backend:
        raise RuntimeError("another plugin owns hcu_msa2")
