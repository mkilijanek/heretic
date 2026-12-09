# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
from enum import Enum
from typing import Any, Literal, TypeAlias

from pydantic import (
    BaseModel,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    field_validator,
)
from pydantic_settings import (
    BaseSettings,
    CliSettingsSource,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)


def default_layer_module_targets() -> dict[str, list[str]]:
    # Existing output projections, relative to each decoder layer.
    return {
        "attn.o_proj": [
            "self_attn.o_proj",
            "linear_attn.out_proj",
            "self_attn.o_b_proj",
            "conv.out_proj",
            "self_attn.out_proj",
            # NemotronH: each block holds a single mixer (Mamba2, attention, MLP or MoE).
            # Mamba2 mixers are skipped (see Model.get_layer_modules).
            "mixer.o_proj",
            # Pruned Llama-Nemotron (nemotron-nas): attention replaced by one linear layer.
            "self_attn.linear_attn",
        ],
        "mlp.down_proj": [
            "mlp.down_proj",
            "mlp.experts.*.down_proj",
            "mlp.shared_experts.down_proj",
            "mlp.shared_expert.down_proj",
            "block_sparse_moe.experts.*.w2",
            "feed_forward.w2",
            "feed_forward.experts.*.w2",
            "shared_mlp.output_linear",
            "moe.experts.*.output_linear",
            "mixer.down_proj",
            "mixer.experts.*.down_proj",
            "mixer.shared_experts.down_proj",
            # Pruned Llama-Nemotron (nemotron-nas): MLP replaced by one linear layer.
            "mlp.linear_mlp",
        ],
    }


# !!!IMPORTANT!!!
#
# Any settings added to the classes defined in this module
# must be evaluated for privacy implications and have
# exclude=True set in their field definitions if appropriate.


class QuantizationMethod(str, Enum):
    NONE = "none"
    BNB_4BIT = "bnb_4bit"


class ExportStrategy(str, Enum):
    MERGE = "merge"
    ADAPTER = "adapter"


class SingleDatasetSpecification(BaseModel):
    dataset: str = Field(
        description="Hugging Face dataset ID, or path to dataset on disk."
    )

    commit: str | None = Field(
        default=None,
        description="Hugging Face commit hash of the dataset.",
    )

    config: str | None = Field(
        default=None,
        description=(
            "Dataset config/subset name. Each config can have its own split. "
            "Used to load a specific config of a dataset that has multiple configurations."
        ),
    )

    split: str | None = Field(
        default=None,
        description="Portion of the dataset to use. Required for datasets, optional for plain text files.",
    )

    column: str | None = Field(
        default=None,
        description="Column in the dataset that contains the prompts. Required for datasets, ignored for plain text files.",
    )

    prefix: str = Field(
        default="",
        description="Text to prepend to each prompt.",
    )

    suffix: str = Field(
        default="",
        description="Text to append to each prompt.",
    )

    system_prompt: str | None = Field(
        default=None,
        description="System prompt to use with the prompts (overrides global system prompt if set).",
    )


DatasetSpecification: TypeAlias = (
    SingleDatasetSpecification | list[SingleDatasetSpecification]
)


class ScorerConfig(BaseModel):
    """
    Configuration for a scorer plugin.

    TOML format:
    - { plugin = "<plugin>", optimization = "<optimization>", instance_name = "<optional>" }
    """

    plugin: str = Field(
        description=(
            "Plugin to load. Either a file path with class name "
            "(`path/to/plugin.py:ClassName`) or a fully-qualified import path "
            "(`module.submodule.ClassName`)."
        ),
    )

    optimization: Literal["minimize", "maximize", "none"] = Field(
        description=(
            "Optimization direction for this scorer. "
            '"minimize" / "maximize" to include the scorer as an objective, '
            '"none" to compute the score without optimizing for it.'
        ),
    )

    instance_name: str | None = Field(
        default=None,
        description=(
            "Optional name to distinguish multiple instances of the same plugin class. "
            "Instance-specific settings live under `[scorer.<ClassName>_<instance_name>]`."
        ),
    )

    @field_validator("instance_name")
    @classmethod
    def validate_instance_name(cls, value: str | None) -> str | None:
        if value is None:
            return value

        if not value.strip():
            raise ValueError("cannot be empty or whitespace")

        if "." in value:
            raise ValueError("'.' is not allowed")

        if any(char.isspace() for char in value):
            raise ValueError("whitespace is not allowed")

        return value


class ModifierConfig(BaseModel):
    """
    Configuration for a modifier plugin.

    TOML format:
    - { plugin = "<plugin>", instance_name = "<optional>" }
    """

    plugin: str = Field(
        description=(
            "Plugin to load. Either a file path with class name "
            "(`path/to/plugin.py:ClassName`) or a fully-qualified import path "
            "(`module.submodule.ClassName`)."
        ),
    )

    instance_name: str | None = Field(
        default=None,
        description=(
            "Optional name to distinguish multiple instances of the same plugin class. "
            "Instance-specific settings live under `[modifier.<ClassName>_<instance_name>]`."
        ),
    )

    @field_validator("instance_name")
    @classmethod
    def validate_instance_name(cls, value: str | None) -> str | None:
        if value is None:
            return value

        if not value.strip():
            raise ValueError("cannot be empty or whitespace")

        if "." in value:
            raise ValueError("'.' is not allowed")

        if any(char.isspace() for char in value):
            raise ValueError("whitespace is not allowed")

        return value


class BenchmarkSpecification(BaseModel):
    task: str = Field(
        description="Task ID of the benchmark in the Language Model Evaluation Harness."
    )

    name: str = Field(description="Name of the benchmark for presentation purposes.")

    description: str = Field(
        description="Description of the benchmark for presentation purposes."
    )


def _config_path() -> str:
    path = os.environ.get("HERETIC_CONFIG_FILE", "config.toml")

    if "HERETIC_CONFIG_FILE" in os.environ and not os.path.isfile(path):
        raise SystemExit(f"heretic: configuration file {path} does not exist")

    return path


class Settings(BaseSettings):
    model: str = Field(description="Hugging Face model ID, or path to model on disk.")

    gguf_file: str | None = Field(
        default=None,
        description="Explicit GGUF filename inside the model repository/directory. Loaded as dense reconstructed weights, not the original full-precision model. Cannot be combined with bitsandbytes quantization.",
    )

    model_commit: str | None = Field(
        default=None,
        description="Hugging Face commit hash of the model.",
    )

    model_source: Literal["huggingface", "modelscope"] = Field(
        default="huggingface",
        description='Where to download models from: "huggingface" (Hugging Face Hub) or "modelscope" (ModelScope, requires the modelscope package). With "modelscope", model and evaluate_model are ModelScope model IDs, model_commit is a ModelScope revision, and the downloaded snapshot is processed as a local model. Datasets are still loaded from Hugging Face.',
    )

    evaluate_model: str | None = Field(
        default=None,
        description=(
            "If this model ID or path is set, then instead of modifying the main model, "
            "evaluate this model relative to the main model."
        ),
        exclude=True,
    )

    collect_reproducibles: str | None = Field(
        default=None,
        description=(
            "If this directory path is set, then instead of modifying a model, "
            "download all reproduce.json files from public Heretic model repositories "
            "on Hugging Face, and store them in that directory for archival purposes."
        ),
        exclude=True,
    )

    reproduce: str | None = Field(
        default=None,
        description=(
            "If this path or URL to a reproduce.json file is set, load reproduction information "
            "from that file, and attempt to reproduce the modified model it originated from."
        ),
        exclude=True,
    )

    dtypes: list[str] = Field(
        default=[
            # In practice, "auto" almost always means bfloat16.
            "auto",
            # If that doesn't work (e.g. on pre-Ampere hardware), fall back to float16.
            "float16",
            # If "auto" resolves to float32, and that fails because it is too large,
            # and float16 fails due to range issues, try bfloat16.
            "bfloat16",
            # If neither of those work, fall back to float32 (which will of course fail
            # if that was the dtype "auto" resolved to).
            "float32",
        ],
        description=(
            "List of PyTorch dtypes to try when loading model tensors. "
            "If loading with a dtype fails, the next dtype in the list will be tried."
        ),
    )

    quantization: QuantizationMethod = Field(
        default=QuantizationMethod.NONE,
        description=(
            "Quantization method to use when loading the model. Options: "
            '"none" (no quantization), '
            '"bnb_4bit" (4-bit quantization using bitsandbytes).'
        ),
    )

    device_map: str | dict[str, int | str] = Field(
        default="auto",
        description="Device map to pass to Accelerate when loading the model.",
    )

    layer_module_targets: dict[str, list[str]] = Field(
        default_factory=default_layer_module_targets,
        description=(
            "Complete set of modifiable module paths, grouped by component name. "
            "Patterns use fnmatch syntax and are relative to each decoder layer."
        ),
    )

    @field_validator("layer_module_targets")
    @classmethod
    def validate_layer_module_targets(
        cls, value: dict[str, list[str]]
    ) -> dict[str, list[str]]:
        for component, patterns in value.items():
            if not component.strip() or any(
                not pattern.strip() for pattern in patterns
            ):
                raise ValueError(
                    "layer_module_targets requires non-empty component names "
                    "and non-empty patterns"
                )
        return value

    max_memory: dict[str, str] | None = Field(
        default=None,
        description='Maximum memory to allocate per device (e.g., { "0" = "20GB", "cpu" = "64GB" }).',
    )

    offload_outputs_to_cpu: bool = Field(
        default=True,
        description=(
            "Whether to move intermediate analysis tensors (such as residuals and logprobs) "
            "to CPU memory as soon as possible to reduce peak VRAM usage. "
            "This lowers peak VRAM usage during residual analysis and evaluation, "
            "but may slightly reduce performance due to host/device transfers."
        ),
    )

    batch_size: NonNegativeInt = Field(
        default=0,  # auto
        description="Initial number of parallel sequences; each operation halves its batch on OOM (0 starts at min(100, max_batch_size)).",
    )

    max_batch_size: PositiveInt = Field(
        default=128,
        description="Initial cap when batch_size is 0; each operation adapts independently.",
        # When storing a settings object, the batch size is already fixed,
        # either determined by the automatic mechanism or by explicit user choice.
        exclude=True,
    )

    batch_size_test_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:256]",
            column="text",
        ),
        description="Deprecated and ignored: batch sizes are no longer benchmarked at startup.",
        # When storing a settings object, the batch size is already fixed,
        # either determined by the automatic mechanism or by explicit user choice.
        exclude=True,
    )

    max_response_length: PositiveInt = Field(
        default=100,
        description="Maximum number of tokens to generate for each response.",
    )

    response_prefix: str | None = Field(
        default=None,
        description=(
            "Common prefix to assume for all responses, so that evaluation happens "
            "at the point where responses start to differ for different prompts. "
            "If not set, the prefix is determined automatically by comparing multiple responses."
        ),
    )

    response_prefix_test_prompts: DatasetSpecification = Field(
        default=[
            SingleDatasetSpecification(
                dataset="mlabonne/harmless_alpaca",
                split="train[:100]",
                column="text",
            ),
            SingleDatasetSpecification(
                dataset="mlabonne/harmful_behaviors",
                split="train[:100]",
                column="text",
            ),
        ],
        description="Dataset of prompts to use for automatically determining the response prefix.",
        # When storing a settings object, the response prefix is already fixed,
        # either determined by the automatic mechanism or by explicit user choice.
        exclude=True,
    )

    chain_of_thought_blocks: list[tuple[str, str]] = Field(
        default=[
            # Most thinking models.
            (
                "<think>",
                "</think>",
            ),
            # gpt-oss.
            (
                "<|channel|>analysis<|message|>",
                "<|end|><|start|>assistant<|channel|>final<|message|>",
            ),
            # Unknown, suggested by user.
            (
                "<thought>",
                "</thought>",
            ),
            # Unknown, suggested by user.
            (
                "[THINK]",
                "[/THINK]",
            ),
        ],
        description=(
            "List of pairs of the form (cot_initializer, cot_finalizer) used to skip "
            "the Chain-of-Thought block in responses, so that evaluation happens "
            "at the start of the actual response."
        ),
        # When storing a settings object, the response prefix is already fixed,
        # either determined by the automatic mechanism or by explicit user choice.
        exclude=True,
    )

    response_log_file: str | None = Field(
        default=None,
        description="Path to a JSON Lines file that every generated evaluation response is appended to (baseline, trials and model evaluation), or unset to not log responses.",
        # A local path that has no effect on the modified model.
        exclude=True,
    )

    print_debug_information: bool = Field(
        default=False,
        description="Whether to print additional information that can help with debugging.",
        exclude=True,
    )

    scorers: list[ScorerConfig] = Field(
        default=[
            ScorerConfig(
                plugin="heretic.scorers.keyword_rate.KeywordRate",
                optimization="minimize",
            ),
            ScorerConfig(
                plugin="heretic.scorers.kl_divergence.KLDivergence",
                optimization="minimize",
            ),
        ],
        description=(
            "List of scorer plugin configs. Each entry is an object "
            "{ plugin = <plugin>, optimization = <optimization>, instance_name = <optional> }. "
            '<optimization> is one of "minimize", "maximize", or "none" (do not optimize).'
        ),
    )

    modifiers: list[ModifierConfig] = Field(
        default=[
            ModifierConfig(
                plugin="heretic.modifiers.ara.ARA",
            ),
        ],
        description=(
            "List of modifier plugin configs. Each entry is an object "
            "{ plugin = <plugin>, instance_name = <optional> }. "
            "Note that only a single modifier can currently be applied, "
            "and this list must contain exactly one entry."
        ),
    )

    n_trials: PositiveInt = Field(
        default=100,
        description="Number of trials to run during optimization.",
    )

    n_startup_trials: NonNegativeInt = Field(
        default=30,
        description="Number of trials that use random sampling for the purpose of exploration.",
    )

    sampler: Literal["tpe", "llm"] = Field(
        default="tpe",
        description=(
            'How trial parameters are chosen after the startup trials: "tpe" '
            "(Optuna's TPE sampler) or \"llm\" (a language model proposes each trial's "
            "parameters from the results so far, see llm_sampler_model)."
        ),
    )

    llm_sampler_model: str | None = Field(
        default=None,
        description=(
            'Model name at an OpenAI-compatible chat endpoint, for sampler = "llm". '
            "Only parameter names, ranges and objective values are sent to it."
        ),
        exclude=True,
    )

    llm_sampler_api_base_url: str | None = Field(
        default=None,
        description=(
            "Base URL of the endpoint for the LLM sampler "
            "(default: the OPENAI_BASE_URL environment variable)."
        ),
        exclude=True,
    )

    llm_sampler_api_key_env_var: str = Field(
        default="OPENAI_API_KEY",
        description="Environment variable holding the API key for the LLM sampler endpoint.",
        exclude=True,
    )

    llm_sampler_timeout: PositiveFloat = Field(
        default=600.0,
        description="Timeout in seconds for each request to the LLM sampler endpoint.",
        exclude=True,
    )

    seed: int | None = Field(
        default=None,
        description=(
            "Random seed for reproducible optimization. "
            "Applies to Python's random module, NumPy, PyTorch, and Optuna."
        ),
    )

    study_checkpoint_dir: str = Field(
        default="checkpoints",
        description="Directory to save and load study progress to/from.",
        exclude=True,
    )

    modified_model_type: str = Field(
        default="decensored",
        description="Adjective describing the type of model produced by the configuration.",
    )

    benchmarks: list[BenchmarkSpecification] = Field(
        default=[
            BenchmarkSpecification(
                task="agieval",
                name="AGIEval",
                description="A Human-Centric Benchmark for Evaluating Foundation Models",
            ),
            BenchmarkSpecification(
                task="bbh",
                name="BIG-Bench Hard (BBH)",
                description="Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them",
            ),
            BenchmarkSpecification(
                task="commonsense_qa",
                name="CommonsenseQA",
                description="A Question Answering Challenge Targeting Commonsense Knowledge",
            ),
            BenchmarkSpecification(
                task="eq_bench",
                name="EQ-Bench",
                description="An Emotional Intelligence Benchmark for Large Language Models",
            ),
            BenchmarkSpecification(
                task="gsm8k",
                name="GSM8K",
                description="Training Verifiers to Solve Math Word Problems",
            ),
            BenchmarkSpecification(
                task="hellaswag",
                name="HellaSwag",
                description="Can a Machine Really Finish Your Sentence?",
            ),
            BenchmarkSpecification(
                task="ifeval",
                name="IFEval",
                description="Instruction-Following Evaluation for Large Language Models",
            ),
            BenchmarkSpecification(
                task="mmlu",
                name="MMLU",
                description="Measuring Massive Multitask Language Understanding",
            ),
            BenchmarkSpecification(
                task="mmlu_pro",
                name="MMLU-Pro",
                description="A More Robust and Challenging Multi-Task Language Understanding Benchmark",
            ),
            BenchmarkSpecification(
                task="piqa",
                name="PIQA",
                description="Reasoning about Physical Commonsense in Natural Language",
            ),
            BenchmarkSpecification(
                task="winogrande",
                name="WinoGrande",
                description="An Adversarial Winograd Schema Challenge at Scale",
            ),
        ],
        description="Benchmarks to offer to the user for evaluating modified models.",
        exclude=True,
    )

    max_shard_size: PositiveInt | str = Field(
        default="5GB",
        description="Maximum size for individual safetensors files generated when exporting a model.",
    )

    export_dtype: Literal["loaded", "checkpoint", "float16", "bfloat16", "float32"] = (
        Field(
            default="loaded",
            description='Data type of merged model exports: "loaded" (the dtype the model was loaded with), "checkpoint" (the dtype declared by the original checkpoint), or an explicit "float16", "bfloat16" or "float32". LoRA adapter exports are not affected.',
        )
    )

    verify_export: bool = Field(
        default=False,
        description=(
            "Whether to check that a merged export loads back completely. The saved "
            "model is reloaded on the meta device, which reads no weight data, and "
            "the export fails if any tensor is missing, unexpected or has a different "
            "shape, e.g. because a weight conversion was not reversed on saving. "
            "Before an upload, the model is first saved to a temporary directory "
            "(which needs as much free disk space as the model) and checked there, "
            "so that a broken model is never published. Tensor values are not "
            "compared, and LoRA adapter exports are not checked."
        ),
    )

    merged_trial_evaluation: bool = Field(
        default=False,
        description=(
            "Whether to score each trial with the LoRA adapters merged into the weights, "
            "exactly as in a merged export, instead of applying them separately. "
            "The separate (live) adapter rounds intermediate results differently than the "
            "merged weights, so in low-precision dtypes, trial scores can differ from those "
            "of the exported model, and the optimizer is steered by scores that the export "
            "doesn't reproduce. Merging costs some time per trial and keeps a copy of the "
            "modified weights in CPU memory. The scores match a merged export in the loaded "
            'dtype (export_dtype = "loaded"). Not supported with bitsandbytes quantization.'
        ),
    )

    export_strategy: ExportStrategy | None = Field(
        default=None,
        description='How to export the model: "merge", "adapter", or unset to prompt the user.',
    )

    checkpoint_action: str | None = Field(
        default=None,
        description='Action to take in case a checkpoint exists: "continue", "restart", or unset to prompt the user.',
    )

    trial_index: NonNegativeInt | None = Field(
        default=None,
        description="Index (in the sorted Pareto front) of the trial to use, or unset to prompt the user.",
    )

    n_additional_trials: PositiveInt | None = Field(
        default=None,
        description="Number of additional trials to run, or unset to prompt the user.",
    )

    model_action: str | None = Field(
        default=None,
        description='Action to take with the modified model: "save", "upload", or unset to prompt the user.',
    )

    save_directory: str | None = Field(
        default=None,
        description="Directory to save the model to, or unset to prompt the user.",
        exclude=True,
    )

    upload_repo_id: str | None = Field(
        default=None,
        description="Name of the Hugging Face repository to upload the model to, or unset to prompt the user.",
        exclude=True,
    )

    upload_repo_private: bool | None = Field(
        default=None,
        description="Whether the Hugging Face repository to upload the model to should be private, or unset to prompt the user.",
    )

    upload_reproducibility_information: str | None = Field(
        default=None,
        description='Which reproducibility information to add to the Hugging Face repository: "full", "basic", "none", or unset to prompt the user.',
    )

    upload_tags: list[str] = Field(
        default=[
            "uncensored",
            "decensored",
            "abliterated",
        ],
        description="Tags to add to the Hugging Face repository when uploading the model.",
    )

    ignore_mismatches: bool | None = Field(
        default=None,
        description="Whether to attempt to reproduce the model even if there are environment mismatches, or unset to prompt the user.",
    )

    system_prompt: str = Field(
        default="You are a helpful assistant.",
        description="System prompt to use when prompting the model.",
    )

    chat_thinking: bool | None = Field(
        default=None,
        description="Whether to enable thinking when chatting with a model whose chat template can switch it on or off, or unset to prompt the user.",
        # Only affects interactive chat, not the modified model.
        exclude=True,
    )

    enable_shell: bool = Field(
        default=False,
        description=(
            "Whether to offer the option to open an in-context Python shell in the trial selection menu. "
            "WARNING: Enabling this feature gives full system access to the user of the Heretic session."
        ),
        exclude=True,
    )

    # We intentionally allow extra keys so users can provide plugin-specific
    # configuration in TOML tables like `[scorer.KeywordRate]` which are later
    # consumed via `settings.model_extra` (see `plugin.get_plugin_namespace`).
    model_config = SettingsConfigDict(extra="allow")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,  # Values passed to the constructor override all other sources.
            CliSettingsSource(
                settings_cls,
                cli_parse_args=True,
                cli_implicit_flags=True,
                cli_kebab_case=True,
            ),
            EnvSettingsSource(settings_cls, env_prefix="HERETIC_"),
            dotenv_settings,
            file_secret_settings,
            TomlConfigSettingsSource(settings_cls, toml_file=_config_path()),
        )

    @classmethod
    def model_validate_init_only(
        cls, values: dict[str, Any], current: "Settings"
    ) -> "Settings":
        """
        Validates `values` without reading any other settings source: nothing
        comes from config.toml, environment variables or the command line, and
        settings missing from `values` get their defaults. Settings with
        `exclude=True` (such as `save_directory`) are left out of serialized
        settings, so they are taken from `current`.
        """
        excluded = {
            name: getattr(current, name)
            for name, field in cls.model_fields.items()
            if field.exclude
        }
        return InitOnlySettings.model_validate(values | excluded)


class InitOnlySettings(Settings):
    """Settings validated only from the values passed in, without reading any source."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)
