def __getattr__(name):
    if name in {"LlavaLlamaForCausalLM", "LlavaConfig"}:
        from .language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM

        return {"LlavaLlamaForCausalLM": LlavaLlamaForCausalLM, "LlavaConfig": LlavaConfig}[name]
    if name in {"LlavaMPTForCausalLM", "LlavaMPTConfig"}:
        from .language_model.llava_mpt import LlavaMPTConfig, LlavaMPTForCausalLM

        return {"LlavaMPTForCausalLM": LlavaMPTForCausalLM, "LlavaMPTConfig": LlavaMPTConfig}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["LlavaLlamaForCausalLM", "LlavaConfig", "LlavaMPTForCausalLM", "LlavaMPTConfig"]
