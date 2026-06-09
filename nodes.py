import os

import folder_paths
import torch


# --------------- Paths ---------------

_NODE_DIR = os.path.dirname(os.path.abspath(__file__))
_CONFIGS_DIR = os.path.join(_NODE_DIR, "configs")
_TRANSFORMER_CFG_DIR = os.path.join(_CONFIGS_DIR, "transformer")
_TEXT_ENCODER_CFG_DIR = os.path.join(_CONFIGS_DIR, "text_encoder")
_TOKENIZER_CFG_DIR = os.path.join(_CONFIGS_DIR, "tokenizer")
_PROCESSOR_CFG_DIR = os.path.join(_CONFIGS_DIR, "processor")


_TRANSFORMER_MODULES_TO_NOT_CONVERT = [
    "condition_embedder", "img_in", "proj_out", "norm_out",
]
_TE_MODULES_TO_NOT_CONVERT = [
    "visual", "embed_tokens", "lm_head",
]


# --------------- folder_paths registration ---------------

def _register_gguf_folder(key, base_key):
    base_paths, _ = folder_paths.folder_names_and_paths[base_key]
    folder_paths.folder_names_and_paths[key] = (base_paths, {".gguf"})


_register_gguf_folder("joy_unet_gguf", "diffusion_models")
_register_gguf_folder("joy_clip_gguf", "text_encoders")


# --------------- GGUF helpers ---------------

def _cast_non_gguf_floats(model, compute_dtype, GGUFLinear_cls):
    for module in model.modules():
        if isinstance(module, GGUFLinear_cls):
            continue
        for pname, p in module._parameters.items():
            if p is not None and p.is_floating_point() and p.dtype != compute_dtype:
                module._parameters[pname] = torch.nn.Parameter(
                    p.to(compute_dtype), requires_grad=p.requires_grad
                )
        for bname, b in module._buffers.items():
            if b is not None and b.is_floating_point() and b.dtype != compute_dtype:
                module._buffers[bname] = b.to(compute_dtype)


def _rebuild_meta_buffers(model, config=None):
    """Reinitialize RoPE / other buffers that remain on the meta device after GGUF load."""
    meta = torch.device("meta")
    for name, buf in list(model.named_buffers()):
        if buf.device != meta:
            continue
        module_path, buf_name = name.rsplit(".", 1)
        parent = model
        for attr in module_path.split("."):
            parent = getattr(parent, attr)
        if buf_name == "inv_freq":
            dim = buf.shape[0] * 2
            base = getattr(parent, "base", None)
            if base is None and config is not None:
                base = getattr(config, "rope_theta", 10000.0)
            if base is None:
                base = 10000.0
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
            parent._buffers[buf_name] = inv_freq
        elif (
            buf_name == "original_inv_freq"
            and "inv_freq" in parent._buffers
            and parent._buffers["inv_freq"].device != meta
        ):
            parent._buffers[buf_name] = parent._buffers["inv_freq"].clone()
        else:
            parent._buffers[buf_name] = torch.zeros_like(buf, device="cpu")


# --------------- GGUF loaders ---------------

def _load_gguf_transformer(gguf_path, compute_dtype=torch.bfloat16):
    from diffusers import GGUFQuantizationConfig
    from diffusers.models.model_loading_utils import load_gguf_checkpoint
    from diffusers.models.transformers.transformer_joyimage import JoyImageEditTransformer3DModel
    from diffusers.quantizers.auto import DiffusersAutoQuantizer
    from diffusers.quantizers.gguf.utils import (
        GGUFLinear, GGUFParameter, dequantize_gguf_tensor,
    )

    print(f"[JoyAI] Loading GGUF transformer: {gguf_path}")

    state_dict = load_gguf_checkpoint(gguf_path)

    quant_config = GGUFQuantizationConfig(compute_dtype=compute_dtype)
    quant_config.modules_to_not_convert = _TRANSFORMER_MODULES_TO_NOT_CONVERT
    hf_quantizer = DiffusersAutoQuantizer.from_config(quant_config)
    hf_quantizer.validate_environment()

    with torch.device("meta"):
        transformer = JoyImageEditTransformer3DModel.from_config(_TRANSFORMER_CFG_DIR)

    hf_quantizer._process_model_before_weight_loading(
        transformer, device_map=None, state_dict=state_dict,
    )

    for name, param in state_dict.items():
        parts = name.rsplit(".", 1)
        if len(parts) != 2:
            continue
        module_name, param_name = parts
        module = transformer
        for attr in module_name.split("."):
            module = getattr(module, attr)

        is_excluded = any(name.startswith(prefix) for prefix in _TRANSFORMER_MODULES_TO_NOT_CONVERT)
        if is_excluded and isinstance(param, GGUFParameter):
            param = torch.nn.Parameter(
                dequantize_gguf_tensor(param).to(compute_dtype), requires_grad=False,
            )

        if param_name in module._parameters:
            module._parameters[param_name] = param
        elif param_name in module._buffers:
            module._buffers[param_name] = param

    hf_quantizer._process_model_after_weight_loading(transformer)
    transformer.hf_quantizer = hf_quantizer

    _cast_non_gguf_floats(transformer, compute_dtype, GGUFLinear)
    _rebuild_meta_buffers(transformer)
    return transformer


def _load_gguf_text_encoder(gguf_path, compute_dtype=torch.bfloat16):
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration
    from diffusers.models.model_loading_utils import load_gguf_checkpoint
    from diffusers.quantizers.gguf.utils import (
        GGUFLinear, GGUFParameter, _replace_with_gguf_linear, dequantize_gguf_tensor,
    )

    print(f"[JoyAI] Loading GGUF text encoder: {gguf_path}")

    config = AutoConfig.from_pretrained(_TEXT_ENCODER_CFG_DIR)
    with torch.device("meta"):
        model = Qwen3VLForConditionalGeneration(config)

    state_dict = load_gguf_checkpoint(gguf_path)
    _replace_with_gguf_linear(
        model, compute_dtype, state_dict, modules_to_not_convert=_TE_MODULES_TO_NOT_CONVERT,
    )

    for name, param in state_dict.items():
        parts = name.rsplit(".", 1)
        if len(parts) != 2:
            continue
        module_name, param_name = parts
        module = model
        try:
            for attr in module_name.split("."):
                module = getattr(module, attr)
        except AttributeError:
            continue

        is_excluded = any(exc in name for exc in _TE_MODULES_TO_NOT_CONVERT)
        if is_excluded and isinstance(param, GGUFParameter):
            param = torch.nn.Parameter(
                dequantize_gguf_tensor(param).to(compute_dtype), requires_grad=False,
            )
        elif not isinstance(param, GGUFParameter) and param.is_floating_point():
            param = torch.nn.Parameter(param.to(compute_dtype), requires_grad=False)

        if param_name in module._parameters:
            module._parameters[param_name] = param
        elif param_name in module._buffers:
            module._buffers[param_name] = param

    _cast_non_gguf_floats(model, compute_dtype, GGUFLinear)
    _rebuild_meta_buffers(model, config=config)
    return model


# --------------- Container for CLIP bundle ---------------

class JoyClipBundle:
    """Wraps a Qwen3VL text encoder together with its tokenizer and processor."""

    def __init__(self, text_encoder, tokenizer, processor):
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.processor = processor


# --------------- Nodes ---------------

class JoyAIImageEditUNETLoaderGGUF:
    """Load a JoyAI Image Edit transformer (GGUF) from ComfyUI/models/diffusion_models/."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("joy_unet_gguf"),),
            }
        }

    RETURN_TYPES = ("JOY_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_unet"
    CATEGORY = "loaders/joyai"

    def load_unet(self, unet_name):
        path = folder_paths.get_full_path_or_raise("joy_unet_gguf", unet_name)
        transformer = _load_gguf_transformer(path)
        return (transformer,)


class JoyAIImageEditCLIPLoaderGGUF:
    """Load a JoyAI Image Edit text encoder (GGUF) with its tokenizer + processor."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip_name": (folder_paths.get_filename_list("joy_clip_gguf"),),
            }
        }

    RETURN_TYPES = ("JOY_CLIP",)
    RETURN_NAMES = ("clip",)
    FUNCTION = "load_clip"
    CATEGORY = "loaders/joyai"

    def load_clip(self, clip_name):
        from transformers import AutoTokenizer, Qwen3VLProcessor

        path = folder_paths.get_full_path_or_raise("joy_clip_gguf", clip_name)
        text_encoder = _load_gguf_text_encoder(path)

        tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER_CFG_DIR)
        processor = Qwen3VLProcessor.from_pretrained(_PROCESSOR_CFG_DIR)
        return (JoyClipBundle(text_encoder, tokenizer, processor),)


NODE_CLASS_MAPPINGS = {
    "JoyAIImageEditUNETLoaderGGUF": JoyAIImageEditUNETLoaderGGUF,
    "JoyAIImageEditCLIPLoaderGGUF": JoyAIImageEditCLIPLoaderGGUF,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "JoyAIImageEditUNETLoaderGGUF": "Load JoyAI Diffusion Model (GGUF)",
    "JoyAIImageEditCLIPLoaderGGUF": "Load JoyAI CLIP (GGUF)",
}
