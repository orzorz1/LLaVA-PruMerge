import torch

if not hasattr(torch, "compiler"):
    class _TorchCompilerCompat:
        @staticmethod
        def disable(fn=None, *args, **kwargs):
            if fn is None:
                return lambda inner_fn: inner_fn
            return fn

    torch.compiler = _TorchCompilerCompat()


def __getattr__(name):
    if name == "LlavaLlamaForCausalLM":
        from .model import LlavaLlamaForCausalLM

        return LlavaLlamaForCausalLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["LlavaLlamaForCausalLM"]
