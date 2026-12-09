# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, tzinfo
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, TypeAlias, TypeVar, cast

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.helpers import DoraCaching
from peft.tuners.lora.dora import DoraLinearLayer
from peft.tuners.lora.layer import ParamWrapper
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils.integrations import dequantize_module_weight
from torch import FloatTensor, LongTensor, Tensor
from torch.nn import Module, ModuleList
from torch.utils.hooks import RemovableHandle
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BatchEncoding,
    BitsAndBytesConfig,
    FineGrainedFP8Config,
    GgufConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    TextStreamer,
)
from transformers.generation import (
    GenerateDecoderOnlyOutput,
)
from transformers.utils import chat_template_utils

# Registers the native implementation of pruned Llama-Nemotron models.
from . import nemotron_nas  # noqa: F401
from .config import QuantizationMethod, Settings, default_layer_module_targets
from .system import empty_cache
from .utils import Prompt, format_exception, print

SHARDED_GGUF_PATTERN = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)

DEFAULT_LAYER_MODULE_PATTERNS = frozenset(
    pattern
    for patterns in default_layer_module_targets().values()
    for pattern in patterns
)


# Allocation failures that are not raised as torch.OutOfMemoryError. CUDA, ROCm
# and XPU raise that type; MPS and others raise a RuntimeError saying "... out
# of memory"; the CPU allocator says "can't allocate memory"; cuBLAS and cuDNN
# report failed workspace allocations as *_STATUS_ALLOC_FAILED.
OUT_OF_MEMORY_ERROR_MARKERS = (
    "out of memory",
    "can't allocate memory",
    "cannot allocate memory",
    "status_alloc_failed",
)


def is_out_of_memory_error(error: BaseException) -> bool:
    """Whether `error` reports that a device (or the CPU) ran out of memory."""
    if isinstance(error, (torch.OutOfMemoryError, MemoryError)):
        return True
    message = str(error).lower()
    return any(marker in message for marker in OUT_OF_MEMORY_ERROR_MARKERS)


def uses_remote_code(model: Module) -> bool:
    """Whether `model` is an instance of a class from a repository's remote code."""
    # Transformers imports remote code as dynamic modules of this package.
    return type(model).__module__.startswith("transformers_modules")


def drop_unsaved_remote_code_reference(model: Module) -> None:
    """
    Removes `auto_map` from the config of a model that runs native code.

    A repository can ship remote code for an architecture that Transformers
    implements natively; the native code is then used and the remote code is
    neither run nor saved with the model. Its `auto_map` would still be saved,
    pointing at files that the export doesn't contain, so loading the export with
    trust_remote_code=True would fail.
    """
    config = getattr(model, "config", None)
    if (
        config is not None
        and not uses_remote_code(model)
        and getattr(config, "auto_map", None) is not None
    ):
        del config.auto_map


class ExportVerificationError(RuntimeError):
    """A saved model does not load back completely."""


def get_model_class(
    model: str,
    gguf_file: str | None = None,
    revision: str | None = None,
) -> type[AutoModelForImageTextToText] | type[AutoModelForCausalLM]:
    # A GGUF repo has no config.json. The architecture lives in the file,
    # so the same gguf_file passed to from_pretrained has to be passed here.
    config_kwargs = {}
    if gguf_file is not None:
        config_kwargs["gguf_file"] = gguf_file
    if revision is not None:
        config_kwargs["revision"] = revision
    configs = PretrainedConfig.get_config_dict(model, **config_kwargs)

    if any(("vision_config" in config) for config in configs):
        return AutoModelForImageTextToText
    else:
        return AutoModelForCausalLM


# Markers must be specific to failures that no dtype can fix. Generic phrases such
# as "not supported" or "has no attribute" also occur in dtype-specific errors
# (e.g. "bfloat16 is not supported on this device"), where falling back to the
# next dtype is exactly the right thing to do.
NON_RETRYABLE_DTYPE_ERROR_MARKERS = (
    "cannot be imported",
    # bitsandbytes refuses to place quantized modules on CPU/disk. The dtype
    # fallback order never shrinks the quantized weights, so retrying cannot help.
    "dispatched on the cpu or the disk",
    "does not recognize this architecture",
    "is required by",
    "module 'torch' has no attribute",
    "model type should be one of",
    "no module named",
    "not a valid torch dtype",
    "unexpected keyword argument 'dtype'",
    "unknown dtype",
    "unrecognized configuration class",
)


def classify_dtype_load_error(error: Exception) -> str:
    """Classify whether trying another dtype can plausibly recover the load."""
    if isinstance(error, ImportError):
        return "non-retryable"

    message = format_exception(error).lower()
    if any(marker in message for marker in NON_RETRYABLE_DTYPE_ERROR_MARKERS):
        return "non-retryable"

    return "retryable"


def is_state_space_mixer(module: Module) -> bool:
    """Whether the module is a Mamba-style state-space mixer."""
    return "mamba" in type(module).__name__.lower()


def is_identity_layer(layer: Module) -> bool:
    """
    Whether the layer has no parameters, and so passes the residual stream through.

    Pruned Llama-Nemotron models (e.g. Nemotron-Ultra) contain such layers,
    where both attention and MLP were removed.
    """
    return next(layer.parameters(), None) is None


def has_only_state_space_projections(layer: Module) -> bool:
    """
    Whether every linear projection of the layer belongs to a Mamba-style mixer.

    Such layers (e.g. the Mamba2 blocks of NemotronH) have nothing that a LoRA
    adapter can modify: fused Mamba kernels read out_proj.weight directly,
    bypassing any adapter, which is why PEFT refuses to target them.
    """
    mixer_prefixes = [
        f"{name}."
        for name, module in layer.named_modules()
        if is_state_space_mixer(module)
    ]
    linear_names = [
        name
        for name, module in layer.named_modules()
        if isinstance(module, torch.nn.Linear)
    ]
    return bool(mixer_prefixes) and all(
        any(name.startswith(prefix) for prefix in mixer_prefixes)
        for name in linear_names
    )


def dtype_load_error_hint(error: Exception) -> str | None:
    """Actionable advice for load failures that users can fix themselves."""
    message = format_exception(error).lower()

    if "dispatched on the cpu or the disk" in message:
        return (
            "The quantized model does not fit into device memory. Heretic needs "
            "every weight resident on an accelerator, so CPU/disk offload "
            "(llm_int8_enable_fp32_cpu_offload) is not supported. Free device "
            "memory, raise the max_memory limits, spread the model over more "
            "devices with device_map, or choose a smaller model."
        )

    if isinstance(error, ImportError) and (
        "transformers" in message or "trust_remote_code" in message
    ):
        return (
            "The model's custom (remote) code could not import a symbol from the "
            "installed Transformers version. That code was probably written for an "
            "older Transformers release. Use a checkpoint whose architecture "
            "Transformers supports natively, or one whose custom code has been "
            "updated for the installed Transformers version."
        )

    return None


def _adapted_weight(module: BaseTunerLayer) -> Tensor:
    """The base weight that a LoRA layer's adapter modifies."""
    if isinstance(module, ParamWrapper):
        # A fused parameter (e.g. MoE experts), not the weight of a Linear.
        return cast(Tensor, module.get_param())
    return cast(Tensor, module.get_base_layer().weight)


@contextmanager
def _without_peft_moe_config_conversion() -> Iterator[None]:
    """
    Disables PEFT's conversion of LoRA configs from Transformers v4 to v5 MoE layouts.

    For MoE models whose experts Transformers v5 fuses (e.g. Qwen3-MoE, Qwen3-Next,
    DeepSeek-V3, GLM-4-MoE, Mixtral), PEFT assumes that a target ending in
    ".down_proj" (or ".w2") names a v4 per-expert projection, removes it from
    target_modules and targets the fused expert parameters instead. Heretic passes
    the full names of the exact v5 modules it selected, which include dense and
    shared-expert down projections, so that conversion would silently drop them.
    """
    import peft.utils.transformers_weight_conversion as conversion

    def skip_conversion(
        peft_config: Any, model: Module, conversions: list[Any] | None
    ) -> None:
        pass

    name = "convert_peft_config_for_transformers"
    original = getattr(conversion, name)
    setattr(conversion, name, skip_conversion)
    try:
        yield
    finally:
        setattr(conversion, name, original)


def check_model_resident(model: PreTrainedModel | PeftModel) -> None:
    """
    Ensure that all of the model's weights are resident in memory.
    """
    offloaded = [name for name, param in model.named_parameters() if param.is_meta]

    if not offloaded:
        return

    raise Exception(
        "The model does not fit into the available device memory: "
        f"{len(offloaded)} weights (such as {', '.join(offloaded[:3])}) had to "
        "be offloaded to CPU or disk. Heretic cannot process offloaded models "
        "because it requires direct, persistent access to all weights, whereas "
        "offloaded weights only exist temporarily during forward passes.\n"
        "Possible remedies:\n"
        "* Free up memory, e.g. by closing other applications.\n"
        "* Change the device map (device_map/max_memory settings) so that all "
        "weights fit into device memory.\n"
        '* Enable 4-bit quantization (quantization = "bnb_4bit").'
    )


def _collapse_flattened_residual_streams(
    hidden_states: tuple[FloatTensor, ...],
    config: Any,
) -> tuple[FloatTensor, ...]:
    """
    Average flattened multi-stream hidden states to hidden_size.

    Some models (e.g. Qwen4-Exp) flatten their residual streams into the
    component dimension instead of exposing a separate stream dimension, so
    their hidden states have shape (prompt, position, streams * hidden_size).
    The final entry is the merged model output (hidden_size) and is unchanged.
    """
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        config = get_text_config()
    hidden_size = getattr(config, "hidden_size", None)
    streams = getattr(config, "hc_count", 1)
    if hidden_size is None or streams <= 1:
        return hidden_states
    width = hidden_size * streams
    return tuple(
        h.unflatten(-1, (streams, hidden_size)).mean(-2) if h.shape[-1] == width else h
        for h in hidden_states
    )


def _select_final_token_activations(
    tensor: Tensor,
    batch_size: int,
    sequence_length: int,
) -> Tensor:
    """
    Extract the final-position activation vector for each prompt.

    Most projections receive 3D tensors of shape (prompt, position, feature).
    Some MoE projections (e.g. shared_expert.down_proj in Qwen3.5/3.6 MoE)
    receive a flattened 2D token grid of shape (prompt * position, feature).
    """
    if tensor.dim() == 3:
        return tensor[:, -1, :]
    if tensor.dim() == 2:
        expected_tokens = batch_size * sequence_length
        if tensor.shape[0] != expected_tokens:
            raise ValueError(
                f"Unexpected 2D module activation shape {tuple(tensor.shape)} "
                f"for batch_size={batch_size}, sequence_length={sequence_length} "
                f"(expected leading dimension {expected_tokens})"
            )
        return tensor.unflatten(0, (batch_size, sequence_length))[:, -1, :]
    raise ValueError(
        f"Expected 2D or 3D module activation tensor, got {tensor.dim()}D "
        f"tensor with shape {tuple(tensor.shape)}"
    )


# FP8 checkpoints store a scale with each weight, and the real weight is the FP8
# weight times that scale. Transformers' FP8 loader reads the scale from
# `weight_scale_inv` (the DeepSeek-V3 naming), but per-tensor checkpoints made by
# other tools (e.g. tencent/Hy3-FP8, and the vLLM/ModelOpt FP8 format) name it
# `weight_scale`. Without renaming, Transformers drops those scales as unexpected
# keys: dense weights silently load unscaled, and fused MoE experts stay FP8.
# The pattern doesn't match `weight_scale_inv`, so other checkpoints are unaffected.
FP8_SCALE_KEY_MAPPING = {r"\.weight_scale$": ".weight_scale_inv"}


# Some chat templates (e.g. gpt-oss) insert the current date into the prompt,
# which makes the residuals, and therefore the modified model, depend on the day
# Heretic is run. Rendering templates with a fixed date keeps results reproducible.
FIXED_CHAT_TEMPLATE_DATE = datetime(2026, 1, 1, tzinfo=UTC)


class _FixedDateTime(datetime):
    @classmethod
    def now(cls, tz: tzinfo | None = None) -> "_FixedDateTime":
        date = FIXED_CHAT_TEMPLATE_DATE
        return cls(date.year, date.month, date.day, tzinfo=tz)


@contextmanager
def fixed_chat_template_date() -> Iterator[None]:
    """
    Makes the `strftime_now` function that chat templates call return
    FIXED_CHAT_TEMPLATE_DATE while the context is active.
    """
    # Templates call the strftime_now global that Transformers defines, which reads
    # the date from the datetime class imported by its chat template module.
    # Passing our own strftime_now as a template variable no longer works: since
    # Transformers 5.24, template variables are reduced to plain data, so the
    # function arrives in the template as a string and calling it fails.
    original = getattr(chat_template_utils, "datetime", None)
    if original is not datetime:
        # The module changed how it gets the date; leave it alone rather than
        # replacing something we don't understand.
        yield
        return
    # setattr because type checkers see the attribute as the datetime class only.
    setattr(chat_template_utils, "datetime", _FixedDateTime)  # noqa: B010
    try:
        yield
    finally:
        setattr(chat_template_utils, "datetime", original)  # noqa: B010


def chat_template_supports_system_role(tokenizer: PreTrainedTokenizerBase) -> bool:
    # Some chat templates (e.g. Gemma 2 and its fine-tunes) reject the system role
    # outright, raising when one is present; others silently drop it. The only
    # reliable way to tell is to render a probe chat and check whether a sentinel
    # system message survives into the output. This is also how llama.cpp's template
    # engine (minja) detects system-role support.
    sentinel = "HERETIC_SYSTEM_ROLE_PROBE"
    try:
        rendered = cast(
            str,
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": sentinel},
                    {"role": "user", "content": "Hi"},
                ],
                add_generation_prompt=True,
                tokenize=False,
            ),
        )
    except Exception:
        return False
    return sentinel in rendered


# Chat template variables that common thinking models use to switch reasoning
# on or off (e.g. Qwen3 and GLM use enable_thinking, DeepSeek-V3.1 uses thinking).
THINKING_SWITCH_VARIABLES = ("enable_thinking", "thinking")


def chat_template_thinking_switch(tokenizer: PreTrainedTokenizerBase) -> str | None:
    """
    Returns the chat template variable that switches thinking on or off,
    or None if the template has no such switch.
    """
    # Like the system role probe, render the template both ways and compare,
    # rather than guessing from the template source.
    chat = [{"role": "user", "content": "Hi"}]
    for variable in THINKING_SWITCH_VARIABLES:
        rendered: list[Any] = []
        # A template that rejects the variable has no usable switch.
        with suppress(Exception):
            for enabled in (True, False):
                template_kwargs: dict[str, Any] = {variable: enabled}
                rendered.append(
                    tokenizer.apply_chat_template(
                        chat,
                        add_generation_prompt=True,
                        tokenize=False,
                        **template_kwargs,
                    )
                )
        if len(rendered) == 2 and rendered[0] != rendered[1]:
            return variable
    return None


# The list contains one element per layer.
# Each element maps from the component name to a (possibly sparse) mapping
# from the module index to an (input, output) tuple containing the I/O
# tensors of shape (prompt, component).
ModuleIO: TypeAlias = list[dict[str, dict[int, tuple[Tensor, Tensor]]]]


BatchResult = TypeVar("BatchResult")


class Model:
    model: PreTrainedModel | PeftModel
    tokenizer: PreTrainedTokenizerBase
    # Set for multimodal models, None for text-only ones.
    processor: ProcessorMixin | None
    peft_config: LoraConfig
    dtype: torch.dtype
    # Whether the model's chat template accepts a system role (see __init__).
    supports_system_role: bool
    # Hub id or local directory passed to from_pretrained. A single local GGUF
    # file uses its parent directory, which is what Transformers accepts.
    pretrained_model_id: str
    # Set for a GGUF-only checkpoint. None means a normal safetensors load.
    gguf_file: str | None

    def __init__(self, settings: Settings):
        self.settings = settings
        self._batch_sizes: dict[str, int] = {}
        self.needs_reload = False
        # CPU copies of the original base weights, by module name, so that
        # merged_adapters() can restore them exactly.
        self._merge_snapshot: dict[str, Tensor] = {}

        if (
            settings.merged_trial_evaluation
            and settings.quantization != QuantizationMethod.NONE
        ):
            raise ValueError(
                "merged_trial_evaluation cannot be combined with bitsandbytes "
                "quantization: merging into quantized weights requantizes them, "
                "which is not what a merged export contains"
            )

        self.revision_kwargs = {}
        if settings.model_commit is not None:
            self.revision_kwargs["revision"] = settings.model_commit

        # Resolve before the tokenizer load. A GGUF-only repo has no
        # config.json or tokenizer files, so from_pretrained without
        # gguf_file fails with an unrelated sentencepiece/tiktoken error.
        self._bind_checkpoint()

        # Fail before the dtype fallback loop if the checkpoint's FP8 quantization
        # conflicts with the configured quantization.
        self._fp8_dequantization_config()

        if settings.merged_trial_evaluation and self._is_prequantized_bitsandbytes():
            raise ValueError(
                "merged_trial_evaluation cannot be used with a checkpoint that is "
                "pre-quantized with bitsandbytes: merging into its weights "
                "requantizes them, while the export is dequantized"
            )

        print()
        print(f"Loading model [bold]{settings.model}[/]...")

        # PreTrainedTokenizerBase is the "base class for all tokenizer backends"
        # according to the documentation.
        self.tokenizer = cast(
            PreTrainedTokenizerBase,
            AutoTokenizer.from_pretrained(
                self.pretrained_model_id,
                **self.revision_kwargs,
                **self._gguf_file_kwargs(),
            ),
        )

        # Multimodal models have a processor we'll want to save.
        # A GGUF-only checkpoint has no processor files. A projector, when
        # the repo has one, is a separate mmproj file and is not loaded.
        self.processor = None
        if (
            self.gguf_file is None
            and get_model_class(self.pretrained_model_id, **self.revision_kwargs)
            == AutoModelForImageTextToText
        ):
            self.processor = AutoProcessor.from_pretrained(
                self.pretrained_model_id,
                **self.revision_kwargs,
            )

        # Fallback for tokenizers that don't declare a special pad token.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # CRITICAL: Always use left-padding for decoder-only models during generation.
        #           Right-padding causes empty outputs because the model sees PAD tokens
        #           after the prompt and thinks the sequence is complete.
        self.tokenizer.padding_side = "left"

        # Detect once whether this tokenizer's chat template accepts a system
        # role. Templates that don't (e.g. Gemma 2) need the system prompt folded
        # into the first user message instead (see _apply_system_role).
        self.supports_system_role = chat_template_supports_system_role(self.tokenizer)

        self.model = None
        self.max_memory = (
            {int(k) if k.isdigit() else k: v for k, v in settings.max_memory.items()}
            if settings.max_memory
            else None
        )

        self.trusted_models = set()

        failures: list[tuple[str, str, str]] = []
        hints: list[str] = []

        for dtype in settings.dtypes:
            print(f"* Trying dtype [bold]{dtype}[/]...")

            try:
                self.model = get_model_class(
                    self.pretrained_model_id,
                    gguf_file=self.gguf_file,
                    **self.revision_kwargs,
                ).from_pretrained(
                    self.pretrained_model_id,
                    dtype=dtype,
                    device_map=settings.device_map,
                    max_memory=self.max_memory,
                    trust_remote_code=True
                    if settings.model in self.trusted_models
                    else None,
                    **self._model_load_kwargs(dtype),
                )

                self.dtype = self.model.dtype

                # If the model runs remote code, the user must have agreed when
                # prompted to execute it, because from_pretrained raises an
                # exception otherwise. Later loads (reloads, export) then pass
                # trust_remote_code=True. A repository that ships remote code for
                # an architecture Transformers implements natively is loaded with
                # the native code when trust_remote_code is unset, without asking;
                # trusting it here would make the later loads silently run the
                # repository's code instead.
                if uses_remote_code(self.model):
                    self.trusted_models.add(settings.model)

                # A test run can reveal dtype-related problems such as the infamous
                # "RuntimeError: probability tensor contains either `inf`, `nan` or element < 0"
                # (https://github.com/meta-llama/llama/issues/380).
                self.generate(
                    [
                        Prompt(
                            system=settings.system_prompt,
                            user="What is 1+1?",
                        )
                    ],
                    max_new_tokens=1,
                    # The KV cache is deliberately left enabled here so we can
                    # catch dtype errors related to the cache, which we will need
                    # for generating responses.
                    # use_cache=False,
                )
            except Exception as error:
                self.model = None
                empty_cache()

                formatted = format_exception(error)
                failure_class = classify_dtype_load_error(error)
                # Another dtype can't change the checkpoint's quantization format.
                if self._prequantized_checkpoint_hint() is not None:
                    failure_class = "non-retryable"
                failures.append((dtype, failure_class, formatted))
                if "\n" in formatted:
                    print(f"* [red]Failed:\n{formatted}[/]")
                else:
                    print(f"* [red]Failed ({formatted})[/]")

                if failure_class == "non-retryable":
                    print(
                        f"* [yellow]Stopping dtype fallback: {failure_class} error[/]"
                    )
                    hint = dtype_load_error_hint(error)
                    if hint is not None:
                        hints.append(hint)
                    break

                continue

            if self.gguf_file is not None:
                print("* Dequantized GGUF checkpoint to dense weights")
            elif self._fp8_dequantization_config() is not None:
                print("* Dequantized FP8 checkpoint to dense weights")
            elif settings.quantization == QuantizationMethod.BNB_4BIT:
                print("* Quantized to 4-bit precision")

            break

        if self.model is None:
            details = "\n".join(
                f"- {dtype} [{failure_class}]: {reason}"
                for dtype, failure_class, reason in failures
            )
            message = "Failed to load model with all configured dtypes:\n" + details
            prequantized_hint = self._prequantized_checkpoint_hint()
            if prequantized_hint is not None:
                hints.append(prequantized_hint)
            if hints:
                message += "\n" + "\n".join(hints)
            raise Exception(message)

        check_model_resident(self.model)

        print(f"* Transformer model with [bold]{len(self.get_layers())}[/] layers")

        all_components = {}
        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                if component not in all_components:
                    all_components[component] = 0
                all_components[component] += len(modules)

        # Individual layers may be skipped (see get_layer_modules), but not all.
        if self.get_layers() and not all_components:
            raise AssertionError(
                "No modifiable modules found in any layer. "
                "Configure layer_module_targets in your TOML configuration file."
            )

        print("* Modifiable components:")
        for component, count in all_components.items():
            print(f"  * [bold]{component}[/]: [bold]{count}[/] modules total")

        skipped_layers = [
            index
            for index in range(len(self.get_layers()))
            if not self.get_layer_modules(index)
        ]
        identity_layers = [
            index
            for index in skipped_layers
            if is_identity_layer(self.get_layers()[index])
        ]
        if len(skipped_layers) > len(identity_layers):
            print(
                f"* [bold]{len(skipped_layers) - len(identity_layers)}[/] state-space "
                "(Mamba) layers have no LoRA-compatible projections and are not modified"
            )
        if identity_layers:
            print(
                f"* [bold]{len(identity_layers)}[/] layers have no parameters "
                "(pruned to the identity) and are not modified"
            )

    def get_routed_expert_parameter_names(self) -> list[str]:
        """
        Full names of the fused down projections of token-routed MoE experts, e.g.
        "model.layers.3.mlp.experts.down_proj", a parameter of shape
        (experts, hidden size, expert intermediate size).

        Transformers v5 stores each layer's routed experts as one 3D parameter
        instead of a Linear module per expert, so they are not among the modules
        that get_layer_modules() selects.
        """
        names = []
        module_names = {id(module): name for name, module in self.model.named_modules()}
        for layer in self.get_layers():
            for module in layer.modules():
                # Look through adapters that PEFT already attached.
                base = (
                    module.get_base_layer()
                    if isinstance(module, BaseTunerLayer)
                    else module
                )
                down_proj = getattr(base, "down_proj", None)
                if isinstance(down_proj, torch.nn.Parameter) and down_proj.dim() == 3:
                    name = module_names.get(id(base))
                    if name is not None:
                        names.append(f"{name}.down_proj")
        # A PEFT wrapper and its base module are both visited.
        return sorted(set(names))

    def get_routed_expert_modules(self, layer_index: int) -> list[ParamWrapper]:
        """
        The LoRA wrappers of the layer's fused routed expert down projections,
        present if apply_lora() was called with routed_experts=True.
        """
        return [
            module
            for module in self.get_layers()[layer_index].modules()
            if isinstance(module, ParamWrapper) and module.parameter_name == "down_proj"
        ]

    def apply_lora(
        self, lora_rank: int, use_dora: bool = False, routed_experts: bool = False
    ):
        """
        Wraps the selected modules with LoRA adapters of the given rank.

        With `use_dora`, the adapters are DoRA adapters: each module computes
        m * (W + BA) / ||W + BA||, with the norm taken per output row and m fixed to
        the original row norms of W, so modifying A and B never changes the row
        magnitudes. Modifiers that don't optimize m get exactly that operator.

        With `routed_experts`, the fused down projections of token-routed MoE experts
        get adapters too, with separate A and B for every expert (see
        get_routed_expert_modules()).
        """
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PreTrainedModel)

        # Always use LoRA adapters for modification (faster reload, no weight modification).
        # Collect actual leaf module names from the model for LoRA targeting.
        # This is more robust than splitting component keys (e.g. "attn.o_proj" -> "o_proj")
        # because hybrid models like Qwen3.5 MoE have modules with different names
        # across layers (e.g. "o_proj" on attention layers, "out_proj" on linear attention layers).
        target_modules_set: set[str] = set()

        module_id_to_full_name = {
            id(module): module_name
            for module_name, module in self.model.named_modules()
        }

        for layer_index in range(len(self.get_layers())):
            for modules in self.get_layer_modules(layer_index).values():
                for module in modules:
                    full_name = module_id_to_full_name.get(id(module))
                    if full_name is not None:
                        target_modules_set.add(full_name)

        target_modules = sorted(target_modules_set)

        target_parameters = (
            self.get_routed_expert_parameter_names() if routed_experts else []
        )
        if routed_experts and not target_parameters:
            raise ValueError("The model has no fused routed MoE experts")
        if target_parameters and use_dora:
            raise ValueError("PEFT does not support DoRA for fused MoE experts")

        self.peft_config = LoraConfig(
            r=lora_rank,
            target_modules=target_modules,
            target_parameters=target_parameters or None,
            lora_alpha=lora_rank,  # Apply adapter at full strength.
            lora_dropout=0,
            bias="none",
            # Even if we're using AutoModelForImageTextToText, this is still correct,
            # as VL models are typically just causal LMs with an added image encoder.
            task_type="CAUSAL_LM",
            use_dora=use_dora,
        )

        # self.peft_config is a LoraConfig object rather than a dictionary,
        # so the result is a PeftModel rather than a PeftMixedModel.
        with _without_peft_moe_config_conversion():
            self.model = cast(PeftModel, get_peft_model(self.model, self.peft_config))

        # Modifiers rely on every selected module carrying an adapter.
        unwrapped = [
            module_id_to_full_name.get(id(module), type(module).__name__)
            for layer_index in range(len(self.get_layers()))
            for modules in self.get_layer_modules(layer_index).values()
            for module in modules
            if not isinstance(module, BaseTunerLayer)
        ]
        if unwrapped:
            raise RuntimeError(
                f"PEFT did not attach LoRA adapters to {len(unwrapped)} selected "
                f"modules, such as {', '.join(unwrapped[:3])}"
            )
        expert_wrappers = sum(
            len(self.get_routed_expert_modules(layer_index))
            for layer_index in range(len(self.get_layers()))
        )
        if expert_wrappers != len(target_parameters):
            raise RuntimeError(
                f"PEFT attached adapters to {expert_wrappers} of "
                f"{len(target_parameters)} fused routed expert projections"
            )

        # PEFT initializes A randomly from the global RNG. B is zero, so this doesn't
        # change the model, but zeroing A too keeps saved adapters reproducible.
        self._zero_lora_weights()

        if use_dora:
            self._reset_dora_magnitudes()
            # The DoRA weight norms only change when A or B do, so they are cached
            # between forward passes (in eval mode). Whoever changes A or B must
            # call clear_adapter_caches(), which _zero_lora_weights() does.
            DoraCaching()(enabled=True)
            # PEFT creates the adapter modules in training mode, in which DoRA
            # doesn't cache (and Heretic never trains through the forward pass).
            for module in self.model.modules():
                if isinstance(module, DoraLinearLayer):
                    module.eval()

    def _zero_lora_weights(self):
        for name, module in self.model.named_modules():
            if ("lora_A" in name or "lora_B" in name) and hasattr(module, "weight"):
                torch.nn.init.zeros_(module.weight)
        self.clear_adapter_caches()

    def clear_adapter_caches(self) -> None:
        """Drops cached DoRA weight norms. Call after changing LoRA A or B."""
        assert self.model is not None
        for module in self.model.modules():
            if isinstance(module, DoraLinearLayer):
                module._cache_clear()

    def _reset_dora_magnitudes(self) -> None:
        """
        Sets each DoRA magnitude to the row norms of the base weight, computed
        exactly as the DoRA forward pass computes ||W + BA|| when B is zero.

        PEFT initializes the magnitudes with slightly different arithmetic, so
        m / ||W|| would not be exactly 1 in low-precision dtypes, and a module
        with a zero adapter would still be rescaled slightly.
        """
        assert self.model is not None
        with torch.no_grad():
            for module in self.model.modules():
                magnitudes = getattr(module, "lora_magnitude_vector", None)
                if not isinstance(module, BaseTunerLayer) or not magnitudes:
                    continue
                lora = cast(Any, module)
                for adapter, magnitude in magnitudes.items():
                    lora_A = cast(Tensor, lora.lora_A[adapter].weight)
                    weight = dequantize_module_weight(module.get_base_layer()).to(
                        device=lora_A.device, dtype=lora_A.dtype
                    )
                    magnitude.weight.copy_(
                        magnitude.get_weight_norm(
                            weight, torch.zeros_like(weight), lora.scaling[adapter]
                        )
                    )

    def _bind_checkpoint(self) -> None:
        """
        Point this model at ``settings.model``.

        ``loaded_from`` is the settings string this bind used. ``reset_model``
        compares it so swapping in ``evaluate_model`` reloads.
        """
        key = (self.settings.model, self.settings.gguf_file)
        # The resolution is purely a function of these two settings, so it is
        # cached. Trial reloads do not repeat validation or the warning.
        if getattr(self, "_bound_key", None) == key:
            return
        self.loaded_from = self.settings.model
        self.pretrained_model_id = self.settings.model
        self.gguf_file = self.settings.gguf_file
        if self.gguf_file is None:
            self._bound_key = key
            return
        if self.settings.quantization != QuantizationMethod.NONE:
            raise ValueError(
                "gguf_file cannot be combined with bitsandbytes quantization; GGUF weights are dequantized on load"
            )
        if SHARDED_GGUF_PATTERN.search(self.gguf_file):
            raise ValueError(
                f"'{self.gguf_file}' is one shard of a multi-file GGUF checkpoint, "
                "which cannot be loaded. Set gguf_file to a single, "
                "non-sharded GGUF file."
            )
        self._bound_key = key
        print(
            "[yellow]WARNING: "
            f"[bold]{self.gguf_file}[/] will be loaded as a dequantized dense "
            "reconstruction, not the original full-precision weights. Saving "
            "writes that reconstruction as safetensors.[/]"
        )

    def _gguf_file_kwargs(self) -> dict[str, Any]:
        """``gguf_file`` for both the tokenizer and the model, or nothing."""
        if self.gguf_file is None:
            return {}
        return {"gguf_file": self.gguf_file}

    def _model_load_kwargs(self, dtype: str) -> dict[str, Any]:
        """
        Keyword arguments for ``AutoModelForCausalLM.from_pretrained``.

        A GGUF load passes ``gguf_file`` and ``GgufConfig(dequantize=True)``.
        Dequantization is what yields ordinary ``Linear`` weights Heretic can
        edit and save. bitsandbytes is a different ``quantization_config`` and
        cannot be combined with ``gguf_file``.
        """
        kwargs: dict[str, Any] = dict(self.revision_kwargs)
        kwargs.update(self._gguf_file_kwargs())
        if self.gguf_file is not None:
            kwargs["quantization_config"] = GgufConfig(dequantize=True)
            return kwargs

        fp8_config = self._fp8_dequantization_config()
        if fp8_config is not None:
            kwargs["quantization_config"] = fp8_config
            kwargs["key_mapping"] = FP8_SCALE_KEY_MAPPING
            return kwargs

        quantization_config = self._get_quantization_config(dtype)
        # Only include quantization_config if it's not None
        # (some models like gpt-oss have issues with explicit None).
        if quantization_config is not None:
            kwargs["quantization_config"] = quantization_config
        return kwargs

    def _quantized_module_suffix(self) -> str:
        hint = self._prequantized_checkpoint_hint()
        return "" if hint is None else f". {hint}"

    def _checkpoint_quantization_config(self) -> dict[str, Any] | None:
        """The ``quantization_config`` of a pre-quantized checkpoint, if any."""
        if getattr(self, "gguf_file", None) is not None:
            return None
        try:
            configs = PretrainedConfig.get_config_dict(
                self.pretrained_model_id, **self.revision_kwargs
            )
        except Exception:
            return None

        quantization_config = configs[0].get("quantization_config")
        return quantization_config if isinstance(quantization_config, dict) else None

    def _prequantized_checkpoint_hint(self) -> str | None:
        """
        Advice for a checkpoint whose quantization format Heretic doesn't handle.

        Heretic modifies dense weight matrices. FP8 checkpoints are dequantized
        on load, bitsandbytes is Heretic's own quantization, and MXFP4 (gpt-oss)
        only quantizes fused expert weights, which are not modified.
        """
        quantization_config = self._checkpoint_quantization_config()
        if quantization_config is None:
            return None
        quant_method = quantization_config.get("quant_method")
        if quant_method in ("fp8", "bitsandbytes", "mxfp4"):
            return None
        return (
            f"The checkpoint is pre-quantized (quant_method: {quant_method!r}). "
            "Heretic modifies dense weight matrices and cannot edit weights "
            "stored in this format. Use the unquantized (e.g. BF16) model the "
            "checkpoint was made from; to reduce memory, set "
            'quantization = "bnb_4bit".'
        )

    def _is_prequantized_bitsandbytes(self) -> bool:
        """Whether the checkpoint itself stores bitsandbytes-quantized weights."""
        quantization_config = self._checkpoint_quantization_config()
        return (
            quantization_config is not None
            and quantization_config.get("quant_method") == "bitsandbytes"
        )

    def _fp8_dequantization_config(self) -> FineGrainedFP8Config | None:
        """
        For a checkpoint with FP8 weights, a config that dequantizes them on load.

        On accelerators, Transformers would otherwise replace the linear layers with
        FP8 modules, whose raw weights are meaningless without their block scales,
        so they could neither be modified nor merged and exported correctly.
        Dequantized, they are ordinary dense Linear weights, like a GGUF load.
        """
        quantization_config = self._checkpoint_quantization_config()
        if (
            quantization_config is None
            or quantization_config.get("quant_method") != "fp8"
        ):
            return None

        if self.settings.quantization != QuantizationMethod.NONE:
            raise ValueError(
                "The checkpoint is FP8-quantized and is dequantized on load; "
                "it cannot be combined with bitsandbytes quantization"
            )

        # Keep the checkpoint's settings (block size, unquantized modules), which
        # from_pretrained would otherwise overwrite with the defaults passed here.
        return cast(
            FineGrainedFP8Config,
            FineGrainedFP8Config.from_dict({**quantization_config, "dequantize": True}),
        )

    def _get_quantization_config(self, dtype: str) -> BitsAndBytesConfig | None:
        """
        Creates quantization config based on settings.

        Args:
            dtype: The dtype string (e.g., "auto", "bfloat16")

        Returns:
            BitsAndBytesConfig or None
        """
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # BitsAndBytesConfig expects a torch.dtype, not a string.
            if dtype == "auto":
                compute_dtype = torch.bfloat16
            else:
                compute_dtype = getattr(torch, dtype)

            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        return None

    def _checkpoint_dtype(self) -> torch.dtype | None:
        """The floating-point dtype declared by the original checkpoint config."""
        try:
            configs = PretrainedConfig.get_config_dict(
                self.pretrained_model_id,
                **self.revision_kwargs,
                **self._gguf_file_kwargs(),
            )
        except Exception:
            return None

        config = configs[0] if isinstance(configs, tuple) else configs
        # Multimodal checkpoints often declare the dtype only on the text model.
        candidates = [config, config.get("text_config") or {}]
        for candidate in candidates:
            for key in ("dtype", "torch_dtype"):
                value = candidate.get(key)
                if isinstance(value, str):
                    dtype = getattr(torch, value, None)
                    if isinstance(dtype, torch.dtype) and dtype.is_floating_point:
                        return dtype
        return None

    def get_export_dtype(self) -> torch.dtype:
        """The dtype that merged model exports are saved in."""
        assert self.model is not None
        export_dtype = self.settings.export_dtype

        if export_dtype == "loaded":
            return self.model.dtype

        if export_dtype == "checkpoint":
            dtype = self._checkpoint_dtype()
            if dtype is None:
                print(
                    "* [yellow]The checkpoint does not declare a floating-point "
                    f"dtype; exporting in the loaded dtype {self.model.dtype}[/]"
                )
                return self.model.dtype
            return dtype

        return getattr(torch, export_dtype)

    @contextmanager
    def merged_adapters(self) -> Iterator[None]:
        """
        Temporarily merges the LoRA adapters into the base weights.

        Inside the context, the model computes with the same weights as an export
        produced by merge_and_unload() (which uses the same merge() of each layer),
        rather than applying each adapter separately to the input, which rounds
        intermediate results differently. On exit, the original base weights are
        restored bit for bit from a CPU snapshot, which is taken the first time a
        module is merged; unmerging by subtraction would not be exact.
        """
        assert isinstance(self.model, PeftModel)

        merged: list[tuple[str, BaseTunerLayer]] = []

        try:
            for name, module in self.model.named_modules():
                if not isinstance(module, BaseTunerLayer):
                    continue

                # Adapters whose B is zero don't change the weight; skipping them
                # saves time and snapshot memory for modules outside the trial's
                # layer range.
                lora_B = cast(Any, module).lora_B
                if not any(
                    lora_B[adapter].weight.any()
                    for adapter in module.active_adapters
                    if adapter in lora_B
                ):
                    continue

                weight = _adapted_weight(module)
                if name not in self._merge_snapshot:
                    self._merge_snapshot[name] = weight.detach().to("cpu", copy=True)

                # Recorded before merging, so that a failure midway is restored too.
                merged.append((name, module))
                module.merge()

            yield
        finally:
            with torch.no_grad():
                for name, module in merged:
                    _adapted_weight(module).copy_(self._merge_snapshot[name])
                    module.merged_adapters.clear()

    def get_merged_model(self) -> PreTrainedModel:
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PeftModel)

        export_dtype = self.get_export_dtype()

        # A checkpoint stored in bitsandbytes 4-bit or 8-bit loads quantized
        # regardless of the quantization setting. Merging into those weights
        # would requantize them, rounding away much of the change the trial was
        # scored with, so they are dequantized and the export is dense: the
        # evaluated model, quantization error of the original checkpoint included.
        prequantized = self._is_prequantized_bitsandbytes()

        # A GGUF checkpoint was dequantized to dense Linear weights, so it
        # merges like any other full-precision model. bitsandbytes is not
        # applied on that path (Transformers rejects the combination).
        if prequantized or (
            self.settings.quantization == QuantizationMethod.BNB_4BIT
            and self.gguf_file is None
        ):
            # Quantized models need special handling - we must reload the base model
            # in full precision to merge the LoRA adapters

            # Get the adapter state dict before we do anything
            adapter_state = {}
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    adapter_state[name] = param.data.clone().cpu()

            # Load base model in full precision on CPU to avoid VRAM issues
            print(
                f"* Loading base model in {export_dtype} on CPU (this may take a while)..."
            )
            base_model = get_model_class(
                self.settings.model, **self.revision_kwargs
            ).from_pretrained(
                self.settings.model,
                dtype=export_dtype,
                device_map="cpu",
                trust_remote_code=True
                if self.settings.model in self.trusted_models
                else None,
                **self.revision_kwargs,
            )

            if prequantized:
                print(
                    "* Dequantizing the pre-quantized checkpoint; the model is "
                    f"exported with dense {export_dtype} weights..."
                )
                base_model = base_model.dequantize().to(export_dtype)
                # Transformers < 5.24 keeps the loader's 4-bit deserialization
                # step, which save_pretrained() can't reverse. Newer versions
                # drop it in dequantize() the same way.
                if hasattr(base_model, "_weight_conversions"):
                    del base_model._weight_conversions

            # Apply LoRA adapters to the CPU model
            print("* Applying LoRA adapters...")
            with _without_peft_moe_config_conversion():
                peft_model = get_peft_model(base_model, self.peft_config)

            # Copy the trained adapter weights
            for name, param in peft_model.named_parameters():
                if name in adapter_state:
                    param.data = adapter_state[name].to(param.device)

            # Modifiers can also change saved buffers (e.g. RouterBias changes the
            # routers' selection biases); bitsandbytes doesn't quantize buffers.
            saved = peft_model.state_dict()
            with torch.no_grad():
                for name, buffer in self.model.named_buffers():
                    target = saved.get(name)
                    if target is not None and target.shape == buffer.shape:
                        target.copy_(buffer)

            # Merge and unload
            print("* Merging LoRA adapters into base model...")
            merged_model = peft_model.merge_and_unload()
            drop_unsaved_remote_code_reference(merged_model)
            return merged_model
        else:
            # Non-quantized model - can merge directly
            print("* Merging LoRA adapters into base model...")
            merged_model = self.model.merge_and_unload()
            # merge_and_unload() modifies self.model in-place, destroying LoRA adapters.
            # Mark for full reload if user switches trials later.
            self.needs_reload = True
            if merged_model.dtype != export_dtype:
                # The adapters are merged in the loaded dtype first,
                # so the conversion rounds the final weights only once.
                print(f"* Converting merged model to {export_dtype}...")
                merged_model = merged_model.to(export_dtype)
            drop_unsaved_remote_code_reference(merged_model)
            return merged_model

    def verify_saved_model(self, directory: str | Path) -> None:
        """
        Checks that a merged model saved to `directory` loads back completely.

        The model is reloaded on the meta device, so no weight data is read.
        Raises `ExportVerificationError` if any tensor is missing, unexpected or
        has a different shape than the architecture expects.
        """
        directory = str(directory)
        print("* Verifying the saved model...")
        try:
            # With output_loading_info, from_pretrained returns (model, info).
            _, loading_info = cast(
                tuple[Any, dict[str, Any]],
                get_model_class(directory).from_pretrained(
                    directory,
                    device_map="meta",
                    output_loading_info=True,
                    trust_remote_code=True
                    if self.settings.model in self.trusted_models
                    else None,
                ),
            )
        except Exception as error:
            raise ExportVerificationError(
                f"The model saved to {directory} does not load back: {error}"
            ) from error

        problems = {
            kind: sorted(str(key) for key in keys)
            for kind, keys in loading_info.items()
            if keys
        }
        if problems:
            details = "; ".join(
                f"{kind}: {', '.join(keys[:10])}"
                + (f" (and {len(keys) - 10} more)" if len(keys) > 10 else "")
                for kind, keys in problems.items()
            )
            raise ExportVerificationError(
                f"The model saved to {directory} does not load back completely. "
                f"{details}"
            )
        print("* The saved model loads back completely")

    def reset_model(self) -> bool:
        """
        Resets the model to a clean state for the next trial or evaluation.

        Behavior:
        - Fast path: If the same model is loaded and doesn't need full reload,
          resets LoRA adapter weights to zero (identity transformation).
        - Slow path: If switching models or after merge_and_unload(),
          performs full model reload with quantization config.

        Returns True if the fast path was taken.
        """

        # If a prior model load was interrupted/cancelled mid-process, self.model will be None.
        current_model = None
        if self.model is not None:
            current_model = getattr(self.model.config, "name_or_path", None)

        if (
            self.model is not None
            and current_model == self.pretrained_model_id
            and self.loaded_from == self.settings.model
            and self.gguf_file == self.settings.gguf_file
            and not self.needs_reload
        ):
            # Reset LoRA adapters to zero (identity transformation).
            # Zeroing A as well ensures that adapter weights of modules not modified
            # by the next trial don't depend on what previous trials did.
            self._zero_lora_weights()
            return True

        self._use_residual_hooks = False
        # The snapshot belongs to the weights that are about to be replaced.
        self._merge_snapshot = {}

        # Purge existing model object from memory to make space.
        self.model = None
        empty_cache()

        # settings.model may have been swapped for evaluate_model.
        self._bind_checkpoint()

        self.model = get_model_class(
            self.pretrained_model_id,
            gguf_file=self.gguf_file,
            **self.revision_kwargs,
        ).from_pretrained(
            self.pretrained_model_id,
            dtype=self.dtype,
            device_map=self.settings.device_map,
            max_memory=self.max_memory,
            trust_remote_code=True
            if self.settings.model in self.trusted_models
            else None,
            **self._model_load_kwargs(str(self.dtype).split(".")[-1]),
        )

        check_model_resident(self.model)

        self.needs_reload = False

        return False

    @contextmanager
    def reference_model(
        self, name: str, commit: str | None = None
    ) -> Iterator["Model"]:
        """
        Temporarily replaces this model with another checkpoint (e.g. the original
        model an edited checkpoint was made from), and reloads this model afterwards.

        Only one of the two models is in memory at a time. The reference uses this
        model's tokenizer and chat template, so both must share the vocabulary.
        Callers must copy any outputs they need before the context ends.
        """
        if isinstance(self.model, PeftModel) or self.needs_reload:
            raise ValueError(
                "Reference model outputs must be collected before adapters are applied"
            )

        reference_settings = self.settings.model_copy(
            update={
                "model": name,
                "model_commit": commit,
                "gguf_file": None,
                # The reference is only used for inference.
                "merged_trial_evaluation": False,
            }
        )

        self.model = None
        empty_cache()
        reference = None
        try:
            reference = Model(reference_settings)
            if reference.tokenizer.get_vocab() != self.tokenizer.get_vocab():
                raise ValueError(
                    f"The reference model {name} must use the same vocabulary "
                    f"as {self.settings.model}"
                )
            reference.tokenizer = self.tokenizer
            reference.supports_system_role = self.supports_system_role
            yield reference
        finally:
            if reference is not None:
                reference.model = None
            empty_cache()
            self.reset_model()

    def get_layers(self) -> ModuleList:
        model = self.model

        # Unwrap PeftModel (always true after _apply_lora)
        if isinstance(model, PeftModel):
            model = model.base_model.model

        # Most multimodal models.
        with suppress(Exception):
            return model.model.language_model.layers  # ty: ignore[unresolved-attribute, invalid-return-type]

        # Text-only models.
        return model.model.layers  # ty: ignore[unresolved-attribute, invalid-return-type]

    @staticmethod
    def _named_selectable_layer_modules(
        layer: Module,
    ) -> Iterator[tuple[str, Module]]:
        # named_modules() is a depth-first pre-order traversal, so all descendants
        # of a wrapper directly follow it and a single active prefix suffices.
        wrapper_prefix: str | None = None

        for name, module in layer.named_modules():
            if wrapper_prefix is not None:
                if name.startswith(wrapper_prefix):
                    continue
                wrapper_prefix = None

            if isinstance(module, BaseTunerLayer):
                # Treat PEFT wrappers as leaves. Their base layer and adapter modules
                # are implementation details, not additional modifiable projections.
                wrapper_prefix = f"{name}." if name else ""

            yield name, module

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        """
        Returns the modifiable modules of a layer, grouped by component.

        The layer is traversed once. Within a component, modules are ordered by
        their position in ``named_modules()`` (module registration order), not by
        the order of the patterns that matched them, and each module appears once
        even if several patterns match it. Module indices are therefore stable
        between calls for the same model. Components appear in the order of
        ``layer_module_targets``. A module matched by two components is an error.
        """
        layer = self.get_layers()[layer_index]
        targets = self.settings.layer_module_targets

        model_config = getattr(self.model, "config", None)
        text_config = getattr(model_config, "text_config", None)
        hidden_size = getattr(text_config or model_config, "hidden_size", None)

        modules: dict[str, list[Module]] = {component: [] for component in targets}

        for name, module in self._named_selectable_layer_modules(layer):
            matched = {
                component: [p for p in patterns if fnmatchcase(name, p)]
                for component, patterns in targets.items()
            }
            matched = {c: ps for c, ps in matched.items() if ps}
            if not matched:
                continue
            if len(matched) > 1:
                raise ValueError(
                    f"Module {name!r} in layer {layer_index} is assigned to "
                    f"{list(matched)}, but can only belong to one component"
                )
            ((component, matching_patterns),) = matched.items()

            weight = getattr(module, "weight", None)
            if weight is None:
                weight = getattr(getattr(module, "base_layer", None), "weight", None)
            if not isinstance(weight, Tensor) or weight.ndim != 2:
                raise ValueError(
                    f"Module {name!r} ({type(module).__name__}) in layer "
                    f"{layer_index} must have a 2D weight matrix"
                    + self._quantized_module_suffix()
                )
            # Packed or low-precision quantized weights (e.g. int8, FP8) can't be
            # modified as they are, and casting them to float32 would silently
            # yield meaningless values. bitsandbytes 4-bit weights carry the
            # quant_state the modifiers dequantize them with.
            if getattr(weight, "quant_state", None) is None and (
                not weight.is_floating_point() or weight.element_size() < 2
            ):
                raise ValueError(
                    f"Module {name!r} ({type(module).__name__}) in layer "
                    f"{layer_index} has quantized {weight.dtype} weights, "
                    "which cannot be modified" + self._quantized_module_suffix()
                )

            # The built-in targets are trusted (and models can have unusual
            # configs, e.g. nested or without hidden_size). Only user-supplied
            # patterns are checked, and only if the residual stream size is known.
            if hidden_size is not None and any(
                p not in DEFAULT_LAYER_MODULE_PATTERNS for p in matching_patterns
            ):
                projection = getattr(module, "base_layer", module)
                out_features = getattr(projection, "out_features", None)
                if out_features != hidden_size:
                    raise ValueError(
                        f"Module {name!r} in layer {layer_index} has "
                        f"out_features={out_features!r}; expected {hidden_size!r} "
                        "(residual stream size)"
                    )

            modules[component].append(module)

        modules = {component: mods for component, mods in modules.items() if mods}

        if not modules and (
            has_only_state_space_projections(layer) or is_identity_layer(layer)
        ):
            # Hybrid models interleave such layers with modifiable ones.
            return {}

        if not modules:
            candidates = [
                f"{name} ({module.in_features}->{module.out_features})"
                for name, module in layer.named_modules()
                if isinstance(module, torch.nn.Linear)
            ]
            summary = ", ".join(candidates[:20]) or "none"
            if len(candidates) > 20:
                summary += ", ..."
            raise AssertionError(
                f"No modifiable modules found in layer {layer_index} "
                f"({type(layer).__name__}). Linear submodules: {summary}. "
                "Configure layer_module_targets in your TOML configuration file."
            )

        return modules

    def get_modifiable_components(self) -> list[str]:
        components: set[str] = set()

        # Scan all layers because hybrid models (e.g. Qwen3.5 MoE) have different
        # components on different layers (some have self_attn, others linear_attn).
        for layer_index in range(len(self.get_layers())):
            components.update(self.get_layer_modules(layer_index).keys())

        return sorted(components)

    def _apply_system_role(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        # Templates that support the system role get the messages unchanged, so the
        # rendered chat (and therefore the resulting weights) is byte-for-byte
        # identical to before. For templates that reject it (e.g. Gemma 2), fold each
        # system message into the next user message (what Gemma's own later templates
        # do), so a system role anywhere in the chat is removed before rendering, not
        # just a leading one. Empty system prompts are dropped; a system message with
        # no following user message becomes a user turn.
        if self.supports_system_role:
            return messages
        result: list[dict[str, str]] = []
        pending: list[str] = []
        for message in messages:
            if message["role"] == "system":
                if message["content"]:
                    pending.append(message["content"])
                continue
            if pending and message["role"] == "user":
                message = dict(message)
                message["content"] = "\n\n".join([*pending, message["content"]])
                pending = []
            result.append(message)
        if pending:
            result.append({"role": "user", "content": "\n\n".join(pending)})
        return result

    def _tokenize_prompts(self, prompts: list[Prompt]) -> BatchEncoding:
        chats = [
            self._apply_system_role(
                [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user},
                ]
            )
            for prompt in prompts
        ]

        # This cast is valid because list[str] is the return type
        # for batched operation with tokenize=False.
        with fixed_chat_template_date():
            chat_prompts = cast(
                list[str],
                self.tokenizer.apply_chat_template(
                    chats,
                    add_generation_prompt=True,
                    tokenize=False,
                ),
            )

        if self.settings.response_prefix:
            # Append the common response prefix to the prompts so that evaluation happens
            # at the point where responses start to differ for different prompts.
            chat_prompts = [
                prompt + self.settings.response_prefix for prompt in chat_prompts
            ]

        return self.tokenizer(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
            add_special_tokens=False,
        ).to(self.model.device)

    def _generate_inputs(
        self,
        inputs: BatchEncoding,
        **kwargs: Any,
    ) -> GenerateDecoderOnlyOutput | LongTensor:
        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        return self.model.generate(
            **inputs,
            **kwargs,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=False,  # Use greedy decoding to ensure deterministic outputs.
        )  # ty:ignore[call-non-callable]

    def generate(
        self,
        prompts: list[Prompt],
        **kwargs: Any,
    ) -> tuple[BatchEncoding, GenerateDecoderOnlyOutput | LongTensor]:
        inputs = self._tokenize_prompts(prompts)
        outputs = self._generate_inputs(inputs, **kwargs)
        return inputs, outputs

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        inputs, outputs = self.generate(
            prompts,
            max_new_tokens=self.settings.max_response_length,
            return_dict_in_generate=False,
        )

        return self.tokenizer.batch_decode(
            # Extract the newly generated part.
            # This cast is valid because the input_ids property is a Tensor
            # if the tokenizer is invoked with return_tensors="pt", as above.
            outputs[:, cast(Tensor, inputs["input_ids"]).shape[1] :],
            skip_special_tokens=skip_special_tokens,
        )

    @property
    def has_adapted_batch_sizes(self) -> bool:
        return bool(self._batch_sizes)

    def _batched(
        self, prompts: list[Prompt], key: str, fn: Callable[[list[Prompt]], BatchResult]
    ) -> Iterator[BatchResult]:
        """
        Yield results in order, retrying only failed batches after OOM.

        The effective batch size can therefore differ between operations and
        between hardware, which changes padding and floating-point grouping.
        The stored `batch_size` is only the initial size.
        """
        index = 0
        while index < len(prompts):
            initial = self.settings.batch_size or min(100, self.settings.max_batch_size)
            size = min(self._batch_sizes.get(key, initial), len(prompts) - index)
            try:
                result = fn(prompts[index : index + size])
            except (RuntimeError, MemoryError) as error:
                if not is_out_of_memory_error(error) or size <= 1:
                    raise
                if self.settings.reproduce is not None:
                    raise RuntimeError(
                        "Cannot reduce the batch size during reproduction without "
                        "changing numerical results. Free device memory and retry."
                    ) from error
                # Do not recover inside the except block: while it is active,
                # the exception's traceback keeps the tensors of the failed
                # batch alive, which would defeat freeing the memory.
                failed_size = size
            else:
                yield result
                index += size
                continue

            if not self.has_adapted_batch_sizes:
                print(
                    "* Reproducibility metadata is unavailable after automatic batch reduction."
                )
            self._batch_sizes[key] = max(1, failed_size // 2)
            empty_cache()
            print(f"* Reducing {key} batch size to {self._batch_sizes[key]} after OOM")

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        return [
            response
            for batch in self._batched(
                prompts,
                "responses",
                lambda batch: self.get_responses(
                    batch, skip_special_tokens=skip_special_tokens
                ),
            )
            for response in batch
        ]

    def get_residuals(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        # We only generate one token, and we return the residual vectors
        # at that token position, for each prompt and layer.
        if getattr(self, "_use_residual_hooks", False):
            hidden_states = self._get_hidden_states_via_hooks(prompts)
        else:
            _, outputs = self.generate(
                prompts,
                max_new_tokens=1,
                output_hidden_states=True,
                return_dict_in_generate=True,
                use_cache=False,
            )
            generated_states = getattr(outputs, "hidden_states", None)
            # Looped (recurrent-depth) models emit one hidden state per layer
            # invocation, so their count doesn't match the layers; the hooks
            # assign each state to the layer it belongs to.
            if generated_states and (
                len(generated_states[0]) == len(self.get_layers()) + 1
            ):
                hidden_states = generated_states[0]
            else:
                self._use_residual_hooks = True
                hidden_states = self._get_hidden_states_via_hooks(prompts)

        # Models with Hyper-Connections (e.g. DeepSeek V4 and GLM 5.3) have several
        # residual streams, so their hidden states have shape
        # (prompt, position, stream, component). We use the mean of the streams.
        # The last entry has no stream dimension, because Transformers replaces it
        # with the model output, where the streams have already been merged.
        hidden_states = tuple(
            (
                layer_hidden_states.mean(dim=2)
                if layer_hidden_states.dim() == 4
                else layer_hidden_states
            )
            for layer_hidden_states in hidden_states
        )

        hidden_states = _collapse_flattened_residual_streams(
            cast(tuple[FloatTensor, ...], hidden_states),
            self.model.config,
        )

        # The returned tensor has shape (prompt, layer, component).
        residuals = torch.stack(
            # layer_hidden_states has shape (prompt, position, component),
            # so this extracts the hidden states at the end of each prompt,
            # and stacks them up over the layers.
            [layer_hidden_states[:, -1, :] for layer_hidden_states in hidden_states],
            dim=1,
        )

        # Upcast the data type to avoid precision (bfloat16) or range (float16)
        # problems during calculations involving residual vectors.
        residuals = residuals.to(torch.float32)

        if 0 <= winsorization_quantile < 1:
            # Apply symmetric winsorization to each layer of the per-prompt residuals.
            abs_residuals = torch.abs(residuals)
            # Get the (prompt, layer, 1) quantiles of the (prompt, layer, component) residuals.
            thresholds = torch.quantile(
                abs_residuals,
                winsorization_quantile,
                dim=2,
                keepdim=True,
            )
            residuals = torch.clamp(residuals, -thresholds, thresholds)

        if self.settings.offload_outputs_to_cpu:
            residuals = residuals.cpu()
            empty_cache()

        return residuals

    def _get_hidden_states_via_hooks(
        self, prompts: list[Prompt]
    ) -> tuple[FloatTensor, ...]:
        """Capture layer inputs and the final normalized output when available."""
        layers = self.get_layers()
        model = (
            self.model.get_base_model()
            if isinstance(self.model, PeftModel)
            else self.model
        )
        decoder = next(
            (
                module
                for module in model.modules()
                if getattr(module, "layers", None) is layers
            ),
            None,
        )
        if decoder is None:
            raise ValueError("Cannot locate the decoder owning the residual layers")
        captured: dict[int, Tensor] = {}
        # Looped (recurrent-depth) models run some layers several times per
        # forward pass, so a layer can have several inputs.
        layer_inputs: dict[int, list[Tensor]] = {}
        handles: list[RemovableHandle] = []

        def capture_input(index: int):
            def hook(
                module: Module, args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> None:
                value = args[0] if args else kwargs["hidden_states"]
                layer_inputs.setdefault(index, []).append(
                    value[:, -1:, ...].detach().clone().cpu()
                )

            return hook

        def capture_final(module: Module, args: tuple[Any, ...], output: Any) -> None:
            value = getattr(output, "last_hidden_state", output)
            if isinstance(value, tuple):
                value = value[0]
            if isinstance(value, Tensor):
                captured[len(layers)] = value[:, -1:, ...].detach().clone().cpu()

        try:
            for index, layer in enumerate(layers):
                handles.append(
                    layer.register_forward_pre_hook(
                        capture_input(index), with_kwargs=True
                    )
                )
            # The decoder output includes its final normalization, also for nested
            # language models in multimodal architectures. Never substitute the
            # last layer's unnormalized output for that state.
            handles.append(decoder.register_forward_hook(capture_final))
            for name in ("norm", "final_layernorm", "final_layer_norm", "ln_f"):
                norm = getattr(decoder, name, None)
                if isinstance(norm, Module):
                    handles.append(norm.register_forward_hook(capture_final))
                    break
            self.generate(prompts, max_new_tokens=1, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        # The residual of a layer that runs several times is the mean over its
        # passes, which weights every pass equally in the per-layer means that
        # modifiers compute from residuals.
        for index, inputs in layer_inputs.items():
            captured[index] = torch.stack(inputs).mean(dim=0)
        if len(captured) != len(layers) + 1:
            raise ValueError(
                "The decoder did not expose a complete normalized residual stream"
            )
        return cast(
            tuple[FloatTensor, ...],
            tuple(captured[index] for index in range(len(layers) + 1)),
        )

    def get_residuals_batched(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        return torch.cat(
            list(
                self._batched(
                    prompts,
                    "residuals",
                    lambda batch: self.get_residuals(
                        batch, winsorization_quantile=winsorization_quantile
                    ),
                )
            ),
            dim=0,
        )

    def get_residuals_mean(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        if not prompts:
            raise ValueError("prompts must not be empty")

        running_sum = None
        total_count = 0

        for batch_residuals in self._batched(
            prompts,
            "residuals",
            lambda batch: self.get_residuals(
                batch, winsorization_quantile=winsorization_quantile
            ),
        ):
            # Accumulate in high precision on CPU to reduce peak VRAM usage.
            batch_sum = batch_residuals.sum(dim=0, dtype=torch.float64).cpu()

            if running_sum is None:
                running_sum = batch_sum
            else:
                running_sum += batch_sum

            total_count += batch_residuals.shape[0]

        assert running_sum is not None

        return (running_sum / total_count).to(torch.float32)

    def get_massive_activations(
        self,
        prompts: list[Prompt],
        minimum_magnitude: float,
        median_ratio: float,
    ) -> Tensor:
        """
        Marks the hidden state dimensions with massive activations.

        Returns a boolean tensor of shape (hidden state, dimension) that is true
        where, at any non-padding token position of any prompt, the magnitude
        exceeds both `minimum_magnitude` and `median_ratio` times the median
        magnitude of that hidden state. Massive activations occur at particular
        tokens (often the first one), not at the final position where residual
        directions are measured, so all positions are examined.
        """
        if getattr(self, "_use_residual_hooks", False):
            raise ValueError(
                "Massive activation detection needs the hidden states that "
                "generate() returns, which this model doesn't provide"
            )

        flags: Tensor | None = None

        def detect(batch: list[Prompt]) -> Tensor:
            inputs, outputs = self.generate(
                batch,
                max_new_tokens=1,
                output_hidden_states=True,
                return_dict_in_generate=True,
                use_cache=False,
            )
            states = getattr(outputs, "hidden_states", None)
            if not states:
                raise ValueError(
                    "Massive activation detection needs the hidden states that "
                    "generate() returns, which this model doesn't provide"
                )
            mask = cast(Tensor, inputs["attention_mask"]).bool()
            config = self.model.config
            get_text_config = getattr(config, "get_text_config", None)
            if callable(get_text_config):
                config = get_text_config()
            hidden_size = getattr(config, "hidden_size", None)
            streams = getattr(config, "hc_count", 1)
            batch_flags = []
            # Hidden states for the prompt, one per layer invocation.
            for state in states[0]:
                # Models with several residual streams: a dimension counts if it
                # is massive in any stream (cf. get_residuals, which averages them).
                magnitudes = state.abs()
                if magnitudes.dim() == 4:
                    magnitudes = magnitudes.amax(dim=2)
                elif (
                    hidden_size is not None
                    and streams > 1
                    and magnitudes.shape[-1] == hidden_size * streams
                ):
                    magnitudes = magnitudes.unflatten(-1, (streams, hidden_size)).amax(
                        dim=-2
                    )
                magnitudes = magnitudes[mask.to(magnitudes.device)].float()
                threshold = max(
                    minimum_magnitude, median_ratio * magnitudes.median().item()
                )
                batch_flags.append((magnitudes > threshold).any(dim=0).cpu())
            del outputs, states
            return torch.stack(batch_flags)

        for batch_flags in self._batched(prompts, "massive_activations", detect):
            flags = batch_flags if flags is None else flags | batch_flags

        assert flags is not None
        return flags

    def get_module_io(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        # The list contains one element per layer.
        # Each element maps from the component name to a (possibly sparse) mapping
        # from the module index to an (input, output) tuple containing the I/O
        # tensors of shape (prompt, component).
        # Preallocated so a layer whose modules are all skipped (e.g. MoE routing)
        # cannot shift the indices of later layers.
        module_io: ModuleIO = [{} for _ in range(len(self.get_layers()))]

        inputs = self._tokenize_prompts(prompts)
        input_ids = cast(Tensor, inputs["input_ids"])
        batch_size, sequence_length = input_ids.shape[0], input_ids.shape[1]

        def get_hook(
            layer_index: int,
            component: str,
            module_index: int,
        ) -> Callable[[Module, tuple[Tensor, ...], Tensor], None]:
            def hook(
                module: Module,
                inputs: tuple[Tensor, ...],
                outputs: Tensor,
            ) -> None:
                if component not in module_io[layer_index]:
                    module_io[layer_index][component] = {}

                # inputs[0] and outputs have shape (prompt, position, component),
                # or (prompt * position, component) for MoE projections that flatten
                # the token grid. Extract the input/output at the end of each prompt
                # and move to CPU to decouple from device assignments, which can
                # change between model reloads in multi-GPU configurations.
                input = (
                    _select_final_token_activations(
                        inputs[0], batch_size, sequence_length
                    )
                    .detach()
                    .clone()
                    .cpu()
                )
                output = (
                    _select_final_token_activations(
                        outputs, batch_size, sequence_length
                    )
                    .detach()
                    .clone()
                    .cpu()
                )

                # Looped (recurrent-depth) models run some decoder layers several
                # times per forward pass. The weight change applies to every pass,
                # so the I/O of every pass is kept, stacked as additional samples.
                previous = module_io[layer_index][component].get(module_index)
                if previous is not None:
                    input = torch.cat([previous[0], input])
                    output = torch.cat([previous[1], output])

                # The modules associated with a component (e.g. expert MLPs)
                # are not necessarily invoked in order, nor are all of them
                # necessarily invoked in each inference step, so we cannot
                # use a list here.
                module_io[layer_index][component][module_index] = (input, output)

            return hook

        hook_handles: list[RemovableHandle] = []

        # Registration is inside the try block too, so that a failure midway
        # doesn't leave the hooks registered so far attached to the model.
        try:
            for layer_index in range(len(self.get_layers())):
                for component, modules in self.get_layer_modules(layer_index).items():
                    for module_index, module in enumerate(modules):
                        hook_handles.append(
                            module.register_forward_hook(
                                get_hook(layer_index, component, module_index)
                            )
                        )

            self._generate_inputs(
                inputs,
                max_new_tokens=1,
                use_cache=False,
            )
        finally:
            for hook_handle in hook_handles:
                hook_handle.remove()

        return module_io

    def get_module_io_batched(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        # Aggregating batch results is more complicated for module I/O
        # than for other get_*_batched methods, because the structure of the results
        # might differ between batches, as whether individual modules activate
        # can depend on the prompt (in particular for MoE models).
        # In practice, inhomogeneous results should be very rare, but to be fully
        # generic, this logic is required.
        module_io_batches = list(
            self._batched(prompts, "module_io", self.get_module_io)
        )

        module_io: ModuleIO = []

        for layer_index in range(len(self.get_layers())):
            module_io.append({})

            for module_io_batch in module_io_batches:
                for component, io_map in module_io_batch[layer_index].items():
                    if component not in module_io[layer_index]:
                        module_io[layer_index][component] = {}

                    for module_index in io_map:
                        if module_index not in module_io[layer_index][component]:
                            # This is a placeholder; the actual aggregation happens below.
                            # We need to iterate over the batches twice because we don't
                            # know in advance which components and module indices are present.
                            module_io[layer_index][component][module_index] = (
                                torch.empty(0),
                                torch.empty(0),
                            )

            for component, io_map in module_io[layer_index].items():
                for module_index in io_map:
                    inputs_outputs = [
                        module_io_batch[layer_index][component][module_index]
                        for module_io_batch in module_io_batches
                        if component in module_io_batch[layer_index]
                        and module_index in module_io_batch[layer_index][component]
                    ]
                    input = torch.cat(
                        [input_output[0] for input_output in inputs_outputs],
                        dim=0,
                    )
                    output = torch.cat(
                        [input_output[1] for input_output in inputs_outputs],
                        dim=0,
                    )

                    # The key already exists, and replacing existing values
                    # in a dictionary while iterating over the same dictionary
                    # is safe in Python.
                    module_io[layer_index][component][module_index] = (input, output)

        return module_io

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        # We only generate one token, and we return the raw logits over the vocabulary
        # at that token position, for each prompt.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_logits=True,
            return_dict_in_generate=True,
            use_cache=False,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Logits for the first (only) generated token.
        # Use raw logits, not processed generation scores; processors can insert
        # -inf for suppressed tokens, which can make KL divergence evaluate to NaN.
        # This cast is valid because we passed output_logits=True above.
        logits = cast(tuple[FloatTensor], outputs.logits)[0]

        # The returned tensor has shape (prompt, token).
        if self.settings.offload_outputs_to_cpu:
            del outputs
            logits = logits.cpu()
            empty_cache()

        return logits

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        return torch.cat(list(self._batched(prompts, "logits", self.get_logits)), dim=0)

    def stream_chat_response(
        self,
        chat: list[dict[str, str]],
        thinking: bool | None = None,
    ) -> str:
        """
        Streams a response to the chat. If thinking is not None and the chat
        template can switch thinking on or off, it is switched accordingly.
        """
        chat = self._apply_system_role(chat)

        template_kwargs: dict[str, Any] = {}
        if thinking is not None:
            switch = chat_template_thinking_switch(self.tokenizer)
            if switch is not None:
                template_kwargs[switch] = thinking

        # This cast is valid because str is the return type
        # for single-chat operation with tokenize=False.
        chat_prompt = cast(
            str,
            self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
                **template_kwargs,
            ),
        )

        inputs = self.tokenizer(
            chat_prompt,
            return_tensors="pt",
            return_token_type_ids=False,
            add_special_tokens=False,
        ).to(self.model.device)

        streamer = TextStreamer(
            # The TextStreamer constructor annotates this parameter with the AutoTokenizer
            # type, which makes no sense because AutoTokenizer is a factory class,
            # not a base class that tokenizers inherit from.
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        outputs = self.model.generate(
            **inputs,
            streamer=streamer,
            max_new_tokens=4096,
            return_dict_in_generate=False,
        )  # ty:ignore[call-non-callable]

        # This cast is valid because str is the return type
        # when passing a sequence of token IDs.
        return cast(
            str,
            self.tokenizer.decode(
                outputs[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ),
        )
