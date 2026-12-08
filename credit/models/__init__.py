import copy
import importlib
import logging
import os
import sys

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config-driven dispatch: maps config-file keys → class (used by load_model).
# Registry entries are either:
#   (module_path: str, class_name: str, log_message: str)  — internal lazy entries
#   (cls: type,        log_message: str)                   — externally registered classes
_MODEL_REGISTRY = {
    "crossformer": (
        "credit.models.crossformer",
        "CrossFormer",
        "Loading the CrossFormer model with a conv decoder head and skip connections ...",
    ),
    "camulator": (
        "credit.models.camulator",
        "Camulator",
        "Loading the CAMulator model with a conv decoder head and skip connections ...",
    ),
    "crossformer-diffusion": (
        "credit.models.wxformer.crossformer_diffusion",
        "CrossFormerDiffusion",
        "Loading A DDPM model with CrossFormer Backbone ...",
    ),
    "unet-diffusion": (
        "credit.models.unet_diffusion",
        "UnetDiffusion",
        "Loading A DDPM model with UNET Backbone ...",
    ),
    # "wxformer" is kept only for config backward compatibility -- prefer
    # "wxformer_base" in new configs. "wxformer" alone is ambiguous now that
    # "wxformer_column" also exists; "wxformer_base" names this as the
    # original CrossFormer-backed architecture specifically, not the whole
    # WXFormer family.
    "wxformer": (
        "credit.models.wxformer.crossformer",
        "CrossFormer",
        "Loading the WXFormer deterministic model ...",
    ),
    "wxformer_base": (
        "credit.models.wxformer.crossformer",
        "CrossFormer",
        "Loading WXFormer base (CrossFormer U-Net backbone) ...",
    ),
    "wxformer_simple": (
        "credit.models.wxformer.wxformer_simple",
        "WXFormerSimple",
        "Loading WXFormer-Simple (sizes itself from the first batch) ...",
    ),
    "crossformer-ensemble": (
        "credit.models.wxformer.crossformer_ensemble",
        "CrossFormerWithNoise",
        "Loading the ensemble CrossFormer model with a noise injection scheme ...",
    ),
    "crossformer-style": (
        "credit.models.wxformer.crossformer_ensemble",
        "CrossFormerWithNoise",
        "Loading the ensemble CrossFormer model with a Style-GAN-like noise injection scheme ...",
    ),
    "fuxi": ("credit.models.fuxi", "Fuxi", "Loading Fuxi model"),
    "swin": ("credit.models.swin", "SwinTransformerV2Cr", "Loading the minimal Swin model"),
    "graph": (
        "credit.models.graph",
        "GraphResTransfGRU",
        "Loading Graph Residual Transformer GRU model",
    ),
    "debugger": ("credit.models.debugger_model", "DebuggerModel", "Loading the debugger model"),
    "wrf": ("credit.models.swin_wrf", "WRFTransformer", "Loading WRF Transformer"),
    "dscale": ("credit.models.dscale_wrf", "DscaleTransformer", "Loading downscaling Transformer"),
    "crossformer_downscaling": (
        "credit.models.wxformer.crossformer_downscaling",
        "DownscalingCrossFormer",
        "Loading downscaling crossformer model",
    ),
    # ── WXFormer next generation ─────────────────────────────────────────────
    "wxformer_column": (
        "credit.models.wxformer.wxformer_column",
        "WXFormerColumn",
        "Loading WXFormerColumn (CrossFormer U-Net + spectral GNN bottleneck + column attention) ...",
    ),
    # "nextgen_wxformer" is kept only for config backward compatibility --
    # NextGenWXFormer was renamed WXFormerColumn (same parameters and state
    # dict); prefer "wxformer_column" in new configs.
    "nextgen_wxformer": (
        "credit.models.wxformer.wxformer_column",
        "WXFormerColumn",
        "Loading WXFormerColumn (nextgen_wxformer is a deprecated alias for wxformer_column) ...",
    ),
    "cubed_wxformer": (
        "credit.models.wxformer.cubed_wxformer",
        "CubedWXFormer",
        "Loading CubedWXFormer (CrossFormer encoder-decoder on a cubed-sphere SE grid) ...",
    ),
}

# Direct-import table: maps Python class names → class for lazy module attribute access.
# Enables ``from credit.models import CrossFormer`` without eager imports; kept for backward compatibility.
_CLASS_SOURCES = {
    "CrossFormer": ("credit.models.crossformer", "CrossFormer"),
    "Camulator": ("credit.models.camulator", "Camulator"),
    "Fuxi": ("credit.models.fuxi", "Fuxi"),
    "SwinTransformerV2Cr": ("credit.models.swin", "SwinTransformerV2Cr"),
    "GraphResTransfGRU": ("credit.models.graph", "GraphResTransfGRU"),
    "DebuggerModel": ("credit.models.debugger_model", "DebuggerModel"),
    "WXFormer": ("credit.models.wxformer.crossformer", "CrossFormer"),
    "WXFormerSimple": ("credit.models.wxformer.wxformer_simple", "WXFormerSimple"),
    "CrossFormerWithNoise": ("credit.models.wxformer.crossformer_ensemble", "CrossFormerWithNoise"),
    "DownscalingCrossFormer": ("credit.models.wxformer.crossformer_downscaling", "DownscalingCrossFormer"),
    "CrossFormerDiffusion": ("credit.models.wxformer.crossformer_diffusion", "CrossFormerDiffusion"),
    "UnetDiffusion": ("credit.models.unet_diffusion", "UnetDiffusion"),
    "ModifiedGaussianDiffusion": ("credit.diffusion", "ModifiedGaussianDiffusion"),
    "WRFTransformer": ("credit.models.swin_wrf", "WRFTransformer"),
    "DscaleTransformer": ("credit.models.dscale_wrf", "DscaleTransformer"),
}

# Models that moved to credit-zoo (https://github.com/NCAR/credit-zoo) so that core CREDIT does not
# depend on segmentation-models-pytorch. Maps the old config key → (zoo module path, class name).
_MOVED_TO_CREDIT_ZOO = {
    "unet": ("credit_zoo.models.unet.unet", "SegmentationModel"),
    "unet_downscaling": ("credit_zoo.models.unet_downscaling.unet_downscaling", "DownscalingSegmentationModel"),
}


def _moved_to_credit_zoo_message(model_type):
    module_path, class_name = _MOVED_TO_CREDIT_ZOO[model_type]
    return (
        f"Model type '{model_type}' ({class_name}) has moved to credit-zoo "
        "(https://github.com/NCAR/credit-zoo). Install it with "
        "`pip install git+https://github.com/NCAR/credit-zoo.git` and add this block to your config:\n\n"
        "custom_objects:\n"
        f"  {model_type}:\n"
        "    object_type: model\n"
        f"    module_path: {module_path}\n"
        f"    module_name: {class_name}\n"
    )


def _check_moved_model(model_type):
    """Raise a migration error for a model type that moved to credit-zoo and was not registered."""
    if model_type in _MOVED_TO_CREDIT_ZOO and model_type not in _MODEL_REGISTRY:
        raise ValueError(_moved_to_credit_zoo_message(model_type))


# ---------------------------------------------------------------------------
# Module __getattr__: called when a name is not found via normal attribute lookup.
# Resolves names listed in _CLASS_SOURCES lazily so submodules are only imported on first access.
# Example: ``from credit.models import CrossFormer`` triggers __getattr__("CrossFormer"),
#          which imports credit.models.crossformer on the spot and returns the class.
def __getattr__(name):
    if name in _CLASS_SOURCES:
        module_path, class_name = _CLASS_SOURCES[name]
        try:
            module = importlib.import_module(module_path)
            return getattr(module, class_name)
        except ImportError as exc:
            raise AttributeError(f"Cannot import {name!r}: optional dependencies missing.") from exc
    for model_type, (_, class_name) in _MOVED_TO_CREDIT_ZOO.items():
        if name == class_name:
            # ImportError, not AttributeError: `from credit.models import X` replaces an AttributeError from
            # __getattr__ with a generic "cannot import name" error and drops the migration message.
            raise ImportError(_moved_to_credit_zoo_message(model_type), name=name)
    raise AttributeError(f"module 'credit.models' has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Registration
def register_model(model_type, message=None):
    """Decorator that adds an external PyTorch model class to the model registry.

    The class must inherit from :class:`credit.models.base_model.BaseModel` so
    that checkpoint loading (``load_weights=True``) and tensor-reshaping helpers
    are available.

    Args:
        model_type: Key used in the config ``model.type`` field.
        message: Optional log message shown when the model is loaded.

    Example::

        from credit.models import register_model
        from credit.models.base_model import BaseModel

        @register_model("my_model", "Loading my custom model ...")
        class MyModel(BaseModel):
            ...
    """

    def decorator(cls):
        from credit.models.base_model import BaseModel  # imported here to avoid loading it at module import time

        # isinstance(cls, type) guards against passing an instance or function;
        # issubclass then confirms it inherits the required base class.
        if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
            raise TypeError(f"register_model: '{cls.__name__}' must inherit from credit.models.base_model.BaseModel.")
        if model_type in _MODEL_REGISTRY:  # warn instead of silently overwriting
            logger.warning(f"register_model: overwriting existing registry entry for '{model_type}'")
        _MODEL_REGISTRY[model_type] = (cls, message or f"Loading {model_type} model ...")  # store class + log message
        return cls  # must return the class, otherwise it becomes None after decoration

    return decorator


def _load_model_entry(model_type):
    """Lazily import and return (model_class, log_message) for a registered model type.

    Raises:
        ValueError: If model_type is not in _MODEL_REGISTRY.
        ImportError: If the model's module cannot be imported (missing optional dependencies).
    """
    _check_moved_model(model_type)
    if model_type not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model type '{model_type}'. "
            f"Available types: {sorted(_MODEL_REGISTRY)}. "
            "Register a custom model with @register_model or via custom_objects in your config."
        )
    entry = _MODEL_REGISTRY[model_type]
    # Unlike the other four registries (datasets/losses/preblock/postblock), models stores a log
    # message alongside externally registered classes: register_model stores (cls, message) rather
    # than cls directly. This makes both internal entries (module_path, class_name, message) and
    # external entries (cls, message) tuples, so isinstance(entry, tuple) cannot distinguish them.
    # Instead we check whether the first element is a string (module path = lazy entry) or not (class = external entry).
    # Future cleanup: align with the other registries by storing cls directly and inferring a
    # default message at load time, so all five _load_*_entry helpers share the same structure.
    if not isinstance(entry[0], str):
        return entry
    module_path, class_name, message = entry
    try:
        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)
        return cls, message
    except ImportError as exc:
        raise ImportError(
            f"Model type '{model_type}' requires optional dependencies that are not installed. Original error: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Model loading


# Define FSDP sharding and/or checkpointing policy
def load_fsdp_or_checkpoint_policy(conf):
    # crossformer
    if "crossformer" in conf["model"]["type"]:
        from credit.models.crossformer import (
            Attention,
            DynamicPositionBias,
            FeedForward,
            CrossEmbedLayer,
        )

        transformer_layers_cls = {
            Attention,
            DynamicPositionBias,
            FeedForward,
            CrossEmbedLayer,
        }
    elif "wxformer" in conf["model"]["type"]:
        from credit.models.wxformer.crossformer import (
            Attention,
            DynamicPositionBias,
            FeedForward,
            CrossEmbedLayer,
        )

        transformer_layers_cls = {
            Attention,
            DynamicPositionBias,
            FeedForward,
            CrossEmbedLayer,
        }
    elif "unet" in conf["model"]["type"]:
        from credit.models.crossformer import (
            Attention,
            DynamicPositionBias,
            FeedForward,
            CrossEmbedLayer,
        )

        transformer_layers_cls = {
            Attention,
            DynamicPositionBias,
            FeedForward,
            CrossEmbedLayer,
        }
    # FuXi
    # FuXi supports "spectral_norm = True" only
    elif "fuxi" in conf["model"]["type"] or ("wrf" in conf["model"]["type"]) or ("dscale" in conf["model"]["type"]):
        from timm.models.swin_transformer_v2 import SwinTransformerV2Stage

        transformer_layers_cls = {SwinTransformerV2Stage}

    # Swin by itself
    elif "swin" in conf["model"]["type"]:
        from credit.models.swin import (
            SwinTransformerV2CrBlock,
            WindowMultiHeadAttentionNoPos,
            WindowMultiHeadAttention,
        )

        transformer_layers_cls = {
            SwinTransformerV2CrBlock,
            WindowMultiHeadAttentionNoPos,
            WindowMultiHeadAttention,
        }

    # other models not supported
    else:
        raise OSError(
            "You asked for FSDP but only crossformer, wxformer, swin, and fuxi are currently supported.",
            "See credit/models/__init__.py for examples on adding new models",
        )

    return transformer_layers_cls


def load_custom_model_modules(conf):
    """Import every file listed under ``custom_models`` in the config.

    Each file is executed as a standalone module.  The expected use-case is
    that each file contains one or more classes decorated with
    ``@register_model``, so the import triggers registration as a side-effect.

    Args:
        conf (dict): Top-level config dict.  If ``custom_models`` is absent or
            empty this function is a no-op.

    Raises:
        FileNotFoundError: If a listed path does not exist on disk.
    """
    for raw_path in conf.get("custom_models", []):
        path = os.path.expandvars(raw_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"custom_models: file not found: {path!r}")
        spec = importlib.util.spec_from_file_location("_credit_custom_model", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)


def load_model(conf, load_weights=False, model_name=False):
    conf = copy.deepcopy(conf)
    load_custom_model_modules(conf)
    from credit.registry import (
        load_custom_objects,
    )  # imported here so that importing credit.models does not automatically load credit.registry

    load_custom_objects(conf)  # register any custom classes listed under custom_objects in the config
    from credit.boundary_padding import resolve_pole_flip

    resolve_pole_flip(conf)  # padding_conf.pole_flip_vars (variable keys) -> pole_flip_channels / offsets
    model_conf = conf["model"]

    if "type" not in model_conf:
        msg = "You need to specify a model type in the config file. Exiting."
        logger.warning(msg)
        raise ValueError(msg)

    model_type = model_conf.pop("type")
    _check_moved_model(model_type)

    if model_type in ("unet", "unet404"):
        import torch

        model, message = _load_model_entry(model_type)
        logger.info(message)
        if load_weights:
            model = model(**model_conf)
            save_loc = os.path.expandvars(conf["save_loc"])

            if model_name:
                ckpt = os.path.join(save_loc, model_name)
            else:
                if os.path.isfile(os.path.join(save_loc, "model_checkpoint.pt")):
                    ckpt = os.path.join(save_loc, "model_checkpoint.pt")
                else:
                    ckpt = os.path.join(save_loc, "checkpoint.pt")

            if not os.path.isfile(ckpt):
                raise ValueError("No saved checkpoint exists. You must train a model first. Exiting.")

            logger.info(f"Loading a model with pre-trained weights from path {ckpt}")

            checkpoint = torch.load(ckpt)
            if "model_state_dict" in checkpoint.keys():
                model.load_state_dict(checkpoint["model_state_dict"], strict=False)
            else:
                model.load_state_dict(checkpoint, strict=False)
            return model

        return model(**model_conf)

    elif model_type in ("crossformer-diffusion", "unet-diffusion"):
        from credit.diffusion import ModifiedGaussianDiffusion

        model, message = _load_model_entry(model_type)
        logger.info(message)
        diffusion_config = conf.get("model", {}).get("diffusion")
        if diffusion_config is not None:
            diffusion_config = diffusion_config.copy()
            self_condition = diffusion_config.pop("self_condition", False)
            condition = diffusion_config.pop("condition", True)
        else:
            logger.warning("The diffusion details were not specified as model:diffusion, exiting")
            sys.exit(0)

        if load_weights:
            if model_name:
                return model.load_model_name(conf, model_name=model_name)
            else:
                return model.load_model(conf)

        return ModifiedGaussianDiffusion(
            model(**model_conf, self_condition=self_condition, condition=condition),
            **diffusion_config,
        )

    elif model_type in _MODEL_REGISTRY:
        model, message = _load_model_entry(model_type)
        logger.info(message)
        if load_weights:
            if model_name:
                return model.load_model_name(conf, model_name=model_name)
            else:
                return model.load_model(conf)
        return model(**model_conf)

    else:
        msg = f"Model type {model_type} not supported. Exiting."
        logger.warning(msg)
        raise ValueError(msg)


def build_trained_shapes(model, conf):
    """Give a data-sized model the shapes of the run saved in ``save_loc``.

    Models such as ``wxformer_simple`` build their layers from the data, so an
    instance from ``load_model(conf)`` has no weights for ``load_state_dict`` to
    fill. Call this before loading a checkpoint into such an instance: it rebuilds
    the model from ``save_loc/model_hparams.yml``. Other models are returned as is.
    """
    if getattr(model, "needs_materialize", False):
        return type(model)._build_for_loading(conf)
    return model


def load_model_name(conf, model_name, load_weights=False):
    conf = copy.deepcopy(conf)
    model_conf = conf["model"]

    if "type" not in model_conf:
        msg = "You need to specify a model type in the config file. Exiting."
        logger.warning(msg)
        raise ValueError(msg)

    model_type = model_conf.pop("type")
    _check_moved_model(model_type)

    if model_type in ("unet", "unet404"):
        import torch

        model, message = _load_model_entry(model_type)
        logger.info(message)
        if load_weights:
            model = model(**model_conf)
            save_loc = conf["save_loc"]
            ckpt = os.path.join(save_loc, model_name)

            if not os.path.isfile(ckpt):
                raise ValueError("No saved checkpoint exists. You must train a model first. Exiting.")

            logger.info(f"Loading a model with pre-trained weights from path {ckpt}")

            checkpoint = torch.load(ckpt)
            model.load_state_dict(checkpoint["model_state_dict"])
            return model

        return model(**model_conf)

    if model_type in _MODEL_REGISTRY:
        model, message = _load_model_entry(model_type)
        logger.info(message)
        if load_weights:
            return model.load_model_name(conf, model_name)
        return model(**model_conf)

    else:
        msg = f"Model type {model_type} not supported. Exiting."
        logger.warning(msg)
        raise ValueError(msg)
