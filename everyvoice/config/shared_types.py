"""
Types shared among all EV modules, though not always super fast to load.
Tiny type defs that load in milliseconds can go into type_definitions.py.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cached_property
from pathlib import Path, PurePath
from typing import Annotated, Any, Literal, Optional, get_args, get_origin

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    ValidationInfo,
    model_validator,
)
from typing_extensions import Self

from everyvoice.config.utils import (
    PossiblyRelativePath,
    PossiblyRelativePathMustExist,
    PossiblySerializedCallable,
)

_init_context_var = ContextVar("_init_context_var", default=None)

# Validation context key set by ConfigModel.from_checkpoint_dump()
FROM_CHECKPOINT_CONTEXT = "from_checkpoint"


@contextmanager
def init_context(value: dict[str, Any]) -> Iterator[None]:
    """
    This context manager is use in tandem with pydantic to pass down a context to validators.
    As described in [Using validation context with BaseModel initialization]
    (https://docs.pydantic.dev/2.0/usage/validators/#using-validation-context-with-basemodel-initialization):
    Although there is no way to specify a context in the standard BaseModel
    initializer, you can work around this through the use of
    contextvars.ContextVar and a custom __init__ method.
    """
    token = _init_context_var.set(value)  # type: ignore
    try:
        yield
    finally:
        _init_context_var.reset(token)


def _is_path_type(annotation: Any) -> bool:
    """Whether a field's declared type is, or may be, a Path, e.g., Path,
    PossiblyRelativePath, or Optional[PossiblyRelativePath]."""
    # On Python 3.10, generic aliases like list[Path] are instances of type, so
    # check get_origin() first to make sure we look inside them.
    if get_origin(annotation) is None and isinstance(annotation, type):
        return issubclass(annotation, PurePath)
    # Unwrap Annotated, Optional, other Unions and containers like list[Path]
    return any(_is_path_type(arg) for arg in get_args(annotation))


def _without_paths(value: Any, dumped: Any) -> Any:
    """Return dumped, the model_dump() of value, without any paths.

    Removes Path values, and the fields declared as paths in the pydantic models
    in value, whatever their values. value is walked alongside dumped only to
    find those declarations: it can be None where it's not available.
    """
    if isinstance(dumped, dict):
        if isinstance(value, BaseModel):
            fields = type(value).model_fields
            return {
                key: _without_paths(getattr(value, key, None), item)
                for key, item in dumped.items()
                if not isinstance(item, PurePath)
                and not (key in fields and _is_path_type(fields[key].annotation))
            }
        source = value if isinstance(value, Mapping) else {}
        return {
            key: _without_paths(source.get(key), item)
            for key, item in dumped.items()
            if not isinstance(item, PurePath)
        }
    if isinstance(dumped, (list, tuple)):
        sources = value if isinstance(value, (list, tuple)) else ()
        if len(sources) != len(dumped):
            sources = (None,) * len(dumped)
        items = [
            _without_paths(source, item)
            for source, item in zip(sources, dumped)
            if not isinstance(item, PurePath)
        ]
        return items if isinstance(dumped, list) else tuple(items)
    return dumped


class ConfigModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"$schema": "http://json-schema.org/draft-07/schema#"},
    )

    @model_validator(mode="before")
    @classmethod
    def _keep_unvalidated_defaults_from_checkpoint(
        cls, data: Any, info: ValidationInfo
    ) -> Any:
        """When loading a config from a checkpoint (see from_checkpoint_dump()),
        drop the fields with validate_default=False whose value is their default:
        they then stay unvalidated, as in a config that doesn't set them.

        Checkpoints saved before model_checkpoint_dump() stripped them contain the
        default save_dir values, e.g., "logs_and_checkpoints", and validating
        them creates those directories in the current directory.
        """
        if not (info.context and info.context.get(FROM_CHECKPOINT_CONTEXT)):
            return data
        if not isinstance(data, dict):
            return data
        return {
            name: value
            for name, value in data.items()
            if not (
                name in cls.model_fields
                and cls.model_fields[name].validate_default is False
                and value == cls.model_fields[name].default
            )
        }

    @classmethod
    def from_checkpoint_dump(cls, dumped: dict[str, Any]) -> Self:
        """Build a config from its model_checkpoint_dump(), saved in a checkpoint.

        Use this, not cls(**dumped), whenever a config comes from a checkpoint:
        see _keep_unvalidated_defaults_from_checkpoint().
        """
        # Not model_validate(context=...): PartialLoadConfig.__init__, which
        # pydantic calls for nested configs too, takes its context from
        # init_context()
        with init_context({FROM_CHECKPOINT_CONTEXT: True}):
            return cls(**dumped)

    def model_checkpoint_dump(self):
        """When saving a configuration to a checkpoint, we have to ensure that it is:

            - A JSON-serializable dict, to allow interoperability between different
              versions of EveryVoice and Pydantic.
            - Contains no Paths, which are validated by Pydantic and throw ValidationErrors
              if the path does not exist. Checkpoints by their nature will be shared
              across different environments so we cannot guarantee the presence of any Path
              used during initial training.

        Therefore we dump the model checkpoint (which will serialize functions into a
        string format) and then remove all paths from it, recursively.

        Fields declared as paths are removed whatever their values: a field with
        validate_default=False keeps its default as given, e.g., the str
        "logs_and_checkpoints", and loading a checkpoint that contains it would
        validate it, creating that directory in the current directory.

        Returns:
            dict: A JSON-serializable dict containing no paths
        """
        # Can't use mode='json': the Paths must be filtered first
        return _without_paths(self, self.model_dump())

    def update_config(self, new_config: dict):
        """Update the config with new values"""
        new_data = self.combine_configs(dict(self), new_config)
        self.__init__(**new_data)  # type: ignore
        return self

    @staticmethod
    def combine_configs(orig_dict: dict | Sequence, new_dict: Mapping):
        """See https://stackoverflow.com/questions/3232943/update-value-of-a-nested-dictionary-of-varying-depth"""
        if isinstance(orig_dict, Sequence):
            orig_list = list(orig_dict)
            for key_s, val in new_dict.items():
                key_i = int(key_s)
                if isinstance(val, Mapping):
                    tmp = ConfigModel.combine_configs(orig_list[key_i], val)
                    orig_list[key_i] = tmp
                else:
                    orig_list[key_i] = val
            return orig_list

        orig_dict = dict(orig_dict)
        new_dict = dict(new_dict)
        for key, val in new_dict.items():
            if isinstance(val, Mapping):
                tmp = ConfigModel.combine_configs(orig_dict.get(key, {}), val)
                orig_dict[key] = tmp
            else:
                orig_dict[key] = new_dict[key]
        return orig_dict


class PartialLoadConfig(ConfigModel):
    """Models that have partial models which requires a context to properly load."""

    # [Using validation context with BaseModel initialization](https://docs.pydantic.dev/2.3/usage/validators/#using-validation-context-with-basemodel-initialization)
    def __init__(__pydantic_self__, **data: Any) -> None:
        __pydantic_self__.__pydantic_validator__.validate_python(
            data,
            self_instance=__pydantic_self__,
            context=_init_context_var.get(),
        )

    @classmethod
    def path_relative_to_absolute(cls, value: Path | str, info: ValidationInfo) -> Path:
        """
        Given `value` a relative path from `config` and a `config_path` defined in `info`, transform `value` into an absolute path.
        """
        # Make sure value is a path because it can be a string when we load a model that is not partial.
        path = Path(value)
        if info.context and path is not None and not path.is_absolute():
            config_path = info.context.get("config_path", Path("."))
            path = (config_path.parent / path).resolve()
        return path


class LoggerConfig(PartialLoadConfig):
    """The logger configures all the information needed for where to store your experiment's logs and checkpoints.
    The structure of your logs will then be:
    <name> / <version> / <sub_dir>
    <sub_dir> will be generated by calling <sub_dir_callable> each time the LoggerConfig is constructed.
    """

    name: str = Field(
        default="BaseExperiment",
        title="Experiment Name",
        description="The name of the experiment. The structure of your logs will be <name> / <version> / <sub_dir>.",
    )

    save_dir: PossiblyRelativePathMustExist = Field(
        default="logs_and_checkpoints",  # type: ignore[assignment]
        validate_default=False,  # keep False: True causes dir creation when we don't want it
        description="The directory to save your checkpoints and logs to.",
    )

    sub_dir_callable: PossiblySerializedCallable = Field(
        default="everyvoice.utils.get_current_time",
        validate_default=True,
        description="The function that generates a string to call your runs - by default this is a timestamp. The structure of your logs will be <name> / <version> / <sub_dir> where <sub_dir> is a timestamp.",
    )

    version: str = Field(
        default="base",
        description="The version of your experiment. The structure of your logs will be <name> / <version> / <sub_dir>.",
    )

    @cached_property
    def sub_dir(self) -> str:
        return self.sub_dir_callable()


class BaseTrainingConfig(PartialLoadConfig):
    batch_size: int = Field(
        default=16,
        description="The number of samples to include in each batch when training. If you are running out of memory, consider lowering your batch_size.",
    )
    save_top_k_ckpts: int = Field(
        default=5, description="The number of checkpoints to save."
    )
    # According to
    # [ModelCheckpoint](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.ModelCheckpoint.html#lightning.pytorch.callbacks.ModelCheckpoint),
    # ckpt_epochs and ckpt_steps must be None or non-negative.
    # 0 is the same as None, and disables checkpointing
    ckpt_steps: Annotated[int, Field(ge=0)] | None = Field(
        default=None,
        description="The interval (in steps) for saving a checkpoint. By default checkpoints are saved every epoch using the 'ckpt_epochs' hyperparameter",
    )
    ckpt_epochs: Annotated[int, Field(ge=0)] | None = Field(
        default=1,
        description="The interval (in epochs) for saving a checkpoint. You can also save checkpoints after n steps by using 'ckpt_steps'",
    )
    val_check_interval: int | float | None = Field(
        default=500,
        description="How often to check the validation set."
        " Pass a float in the range [0.0, 1.0] to check after a fraction of the training epoch."
        " Pass an int to check after a fixed number of training batches.",
    )
    check_val_every_n_epoch: Optional[int] = Field(
        default=None,
        description="Run validation after every n epochs. Defaults to 1, but if you have a small dataset you should change this to be larger to speed up training",
    )
    max_epochs: int = Field(
        default=1000, description="Stop training after this many epochs"
    )
    max_steps: int = Field(
        default=100000, description="Stop training after this many steps"
    )
    finetune_checkpoint: PossiblyRelativePath | None = Field(
        default=None,
        description="Start this experiment from this checkpoint, as set by finetune_mode. To continue an interrupted run, use 'everyvoice train ... --auto-resume' (CLI) or train(..., auto_resume=True) (API) instead.",
    )
    finetune_mode: Literal["weights-only", "full-state"] = Field(
        default="weights-only",
        description="How finetune_checkpoint is loaded when this experiment starts."
        " 'weights-only' loads its weights and starts the optimizer, learning rate schedule and step counter fresh."
        " 'full-state' also continues its optimizer, learning rate schedule, step and epoch, so max_steps and max_epochs count from the checkpoint's step."
        " It also describes how this run trains, so it still applies when auto-resume (--auto-resume or auto_resume=True) continues the run from its own last checkpoint.",
    )
    training_filelist: PossiblyRelativePath = Field(
        default="path/to/your/preprocessed/training_filelist.psv",
        validate_default=True,
        description="The path to a filelist containing samples belonging to your training set.",
    )
    validation_filelist: PossiblyRelativePath = Field(
        default="path/to/your/preprocessed/validation_filelist.psv",
        validate_default=True,
        description="The path to a filelist containing samples belonging to your validation set.",
    )
    filelist_loader: PossiblySerializedCallable = Field(
        default="everyvoice.utils.generic_psv_filelist_reader",
        validate_default=True,
        description="Advanced. The function to use to load the filelist.",
    )
    logger: LoggerConfig = Field(
        default_factory=LoggerConfig,
        description="The configuration for the logger.",
    )
    val_data_workers: int = Field(
        default=0,
        description="The number of CPU workers to use when loading data during validation.",
    )
    train_data_workers: int = Field(
        default=4,
        description="The number of CPU workers to use when loading data during training.",
    )

    @model_validator(mode="after")
    def multually_exclusive_ckpt_options(self) -> "BaseTrainingConfig":
        """
        As documented in
        [ModelCheckpoint](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.ModelCheckpoint.html#lightning.pytorch.callbacks.ModelCheckpoint),
        `ckpt_steps` and `ckpt_epochs` have to be mutually exclusive.
        """
        if self.ckpt_epochs is not None and self.ckpt_steps is not None:
            raise ValueError("ckpt_epochs and ckpt_steps have to be mutually exclusive")
        return self


class ContactInformation(ConfigModel):
    contact_name: str = Field(
        description="The name of the contact person or organization responsible for answering questions related to this model."
    )
    contact_email: EmailStr = Field(
        description="The email address of the contact person or organization responsible for answering questions related to this model."
    )


class BaseModelWithContact(PartialLoadConfig):
    # TODO: finish guide in docs
    contact: ContactInformation = Field(
        description="EveryVoice requires a contact name and email to help prevent misuse. Please read our Guide <https://docs.everyvoice.ca/latest/> to understand more about the importance of misuse prevention with TTS."
    )


class BaseOptimizer(ConfigModel):
    learning_rate: float = Field(
        default=1e-4, description="The initial learning rate to use"
    )
    eps: float = Field(
        default=1e-8,
        description="Advanced. The value of optimizer constant Epsilon, used for numerical stability.",
    )
    weight_decay: float = 0.01


class RMSOptimizer(BaseOptimizer):
    alpha: float = Field(
        default=0.99,
        description="Advanced. The value of RMSProp optimizer alpha smoothing constant.",
    )
    name: str = Field(default="rms", description="The name of the optimizer to use.")


class AdamOptimizer(BaseOptimizer):
    betas: tuple[float, float] = Field(
        default=(0.9, 0.98),
        description="Advanced. The values of the Adam Optimizer beta coefficients.",
    )
    name: str = Field(default="adam", description="The name of the optimizer to use.")


class AdamWOptimizer(BaseOptimizer):
    betas: tuple[float, float] = Field(
        default=(0.9, 0.98),
        description="Advanced. The values of the AdamW Optimizer beta coefficients.",
    )
    name: str = Field(default="adamw", description="The name of the optimizer to use.")


class NoamOptimizer(AdamOptimizer):
    warmup_steps: int = Field(
        default=1000,
        description="The number of steps to increase the learning rate before starting to decrease it.",
    )
    name: str = Field(default="noam", description="The name of the optimizer to use.")


G2PCallable = Callable[[str], list[str]]
