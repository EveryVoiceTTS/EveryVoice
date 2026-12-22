import csv
import hashlib
import os
import re
import sys
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any, Optional
from unicodedata import normalize

from everyvoice import exceptions, logger
from everyvoice.config.type_definitions import TargetTrainingTextRepresentationLevel

# Audio file extensions accepted as raw input data, in order of preference
# (lossless formats first). The preprocessor always writes .wav files out.
SUPPORTED_AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".flac", ".mp3")
LOSSY_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".mp3"})
LOSSY_AUDIO_WARNING = (
    "MP3 is a lossy format: compression artifacts in your training data will be "
    "learned by the model and degrade output quality. If a lossless original "
    "(.wav or .flac) of these recordings exists, please use that instead. "
    "Do NOT simply convert your .mp3 files to .wav: that will not remove the "
    "artifacts, it only hides the fact that the audio is lossy."
)


def strip_audio_extension(basename: str) -> str:
    """Remove a supported audio file extension from the end of basename, if present.

    >>> strip_audio_extension("a/b.flac")
    'a/b'
    >>> strip_audio_extension("a.wav.b")
    'a.wav.b'
    >>> strip_audio_extension("x.WAV")
    'x'
    """
    for ext in SUPPORTED_AUDIO_EXTENSIONS:
        if basename.lower().endswith(ext):
            return basename[: -len(ext)]
    return basename


def find_audio_file(data_dir: str | Path, basename: str) -> Optional[Path]:
    """Find the audio file for basename in data_dir.

    basename may contain subdirectories (e.g. "scripted/utt001") and may or
    may not already include a supported extension. If it does not, each of
    SUPPORTED_AUDIO_EXTENSIONS is tried in order (lowercase, then uppercase).

    Returns the path of the audio file, or None if not found.
    """
    data_dir = Path(data_dir)
    if basename.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS):
        path = data_dir / basename
        if path.exists():
            return path
    for ext in SUPPORTED_AUDIO_EXTENSIONS:
        for candidate_ext in (ext, ext.upper()):
            path = data_dir / (basename + candidate_ext)
            if path.exists():
                return path
    return None


def expected_audio_path(data_dir: str | Path, basename: str) -> Path:
    """The path to report for a missing audio file: basename with .wav appended,
    unless it already has a supported audio extension.

    >>> str(expected_audio_path("d", "a/b"))
    'd/a/b.wav'
    >>> str(expected_audio_path("d", "a/b.flac"))
    'd/a/b.flac'
    """
    if basename.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS):
        return Path(data_dir) / basename
    return Path(data_dir) / (basename + SUPPORTED_AUDIO_EXTENSIONS[0])


# Regular expression matching whitespace:
_whitespace_re = re.compile(r"\s+")
# Regular expression matching non-slug characters:
special_chars = re.compile(r"[\W]+")


def slugify(
    text: str, repl: str = "-", limit_to_n_characters: Optional[int] = None
) -> str:
    """Create a slugified representation of input text
       (i.e. without special characters) and optionally
       limited to a specific number of characters.

       >>> slugify('gya?a')
       'gya-a'

       >>> slugify('gya?a', repl='')
       'gyaa'

       >>> slugify('gya?a', limit_to_n_characters=3)
       'gya'

       >>> slugify('!@#$%^&*(){}<>? :;|+=/\\'"', limit_to_n_characters=3)
       '-'

       >>> slugify('!@#$%^&*(){}<>? :;|+=/\\'"', repl='', limit_to_n_characters=3)
       ''

    Args:
        text (str): text to slugify
        repl (str): character to replace special character with. defaults to -
        limit_to_n_characters (Optional[int]): return first n characters of output

    Returns:
        str: slugified string
    """
    slugified_text = re.sub(special_chars, repl, text)

    if limit_to_n_characters is None:
        return slugified_text
    else:
        return slugified_text[:limit_to_n_characters]


BASENAME_MAX_LENGTH = 20


def truncate_basename(basename: str) -> str:
    """
    Shortens basename to BASENAME_MAX_LENGTH and uses the rest of basename to generate a sha1.
    This is done to make sure the file name stays short but that two utterances
    starting with the same prefix doesn't get ovverridden.

    >>> truncate_basename("a short name")
    'a-short-name'

    >>> len(truncate_basename("this is a very long basename that exceeds the limit"))
    29
    """
    basename_cleaned = slugify(basename)
    if len(basename_cleaned) <= BASENAME_MAX_LENGTH:
        return basename_cleaned

    m = hashlib.sha1()
    m.update(bytes(basename, encoding="UTF-8"))
    return basename_cleaned[:BASENAME_MAX_LENGTH] + "-" + m.hexdigest()[:8]


def resolve_chunked_basename(chunk_basenames: list[str], full_text: str) -> str:
    """
    Determine the basename to use for a (possibly multi-chunk) synthesized utterance.

    A filelist-provided basename is duplicated identically across every chunk
    of the same utterance, so if all of ``chunk_basenames`` agree, that value
    is a real basename and is used as-is, however long it is: this is what
    lets synthesized files line up with the filenames a fine-tuning
    dataloader expects. Otherwise, no real basename was available and each
    chunk was assigned its own auto-generated slug, so we fall back to
    slugifying/truncating the reassembled raw text of the whole utterance.

    >>> resolve_chunked_basename(["utt1", "utt1", "utt1"], "some text")
    'utt1'

    >>> resolve_chunked_basename(["chunk-a", "chunk-b"], "Hello world")
    'Hello-world'
    """
    if len(set(chunk_basenames)) == 1:
        return chunk_basenames[0]
    return truncate_basename(slugify(full_text))


def filter_dataset_based_on_target_text_representation_level(
    target_text_representation_level: TargetTrainingTextRepresentationLevel,
    dataset: list[dict],
    name: str,
    batch_size: int,
) -> list[dict]:
    # remove dataset samples that don't exist for the target training representation
    match target_text_representation_level:
        case TargetTrainingTextRepresentationLevel.characters:
            target_training_text_key = "character_tokens"
        case (  # noqa: E211
            TargetTrainingTextRepresentationLevel.ipa_phones
            | TargetTrainingTextRepresentationLevel.phonological_features
        ):
            target_training_text_key = "phone_tokens"
        case _:
            raise NotImplementedError(
                f"{target_text_representation_level} have not yet been implemented."
            )

    filtered_dataset = [
        item
        for item in dataset
        if target_training_text_key in item and item[target_training_text_key]
    ]
    n_filtered_items = len(dataset) - len(filtered_dataset)
    if n_filtered_items:
        logger.warning(
            f"Removing {n_filtered_items} from your {name} set because they do not have text values for the target training representation level {target_text_representation_level}. Either change the target training representation level or update the information in your data and re-run preprocessing if you want to use this data."
        )
        dataset = filtered_dataset
    if batch_size > len(filtered_dataset):
        raise exceptions.BadDataError(
            f"Sorry you do not have enough {target_text_representation_level} data in your current {name} filelist to run the model with a batch size of {batch_size}."
        )
    return dataset


def check_dataset_size(batch_size: int, number_of_samples: int, name: str):
    if batch_size > number_of_samples:
        reduce_train_split = (
            "You can also decrease the train split to increase the number of samples in your validation dataset."
            if "val" in name
            else ""
        )
        raise exceptions.BadDataError(
            f"Your {name} dataset only has {number_of_samples} samples, but you have a defined batch size of {batch_size}. Please either add more data or decrease your batch size. {reduce_train_split}"
        )


def return_configs_from_dir(dir: Path) -> dict[str, Path]:
    return {os.path.basename(path)[:-5]: path for path in dir.glob("*.yaml")}


def get_current_time():
    return str(int(datetime.now().timestamp()))


def _flatten(structure, key="", path="", flattened=None):
    """
    >>> _flatten({"a": {"b": 2, "c": {"d": "e"}, "f": 4}, "g": 5})
    {'a_b': 2, 'a_c_d': 'e', 'a_f': 4, 'g': 5}
    """
    if flattened is None:
        flattened = {}
    if not isinstance(structure, dict):
        flattened[(f"{path}_" if path else "") + key] = structure
    else:
        for new_key, value in structure.items():
            _flatten(value, new_key, (f"{path}_" if path else "") + key, flattened)
    return flattened


def load_config_from_json_or_yaml_path(path: Path):
    import json

    import yaml

    if not path.exists():
        raise ValueError(f"Config file '{path}' does not exist")
    with open(path, "r", encoding="utf8") as f:
        config = json.load(f) if path.suffix == ".json" else yaml.safe_load(f)
    if not config:
        raise exceptions.ConfigError(f"Your configuration at {path} is empty")
    return config


def expand_config_string_syntax(config_arg: str) -> dict:
    """Expand a string of the form "key1=value1" into a dict."""
    config_dict: Any = {}
    try:
        key, value = config_arg.split("=")
    except ValueError as e:
        raise ValueError(f"Invalid config string: {config_arg} - missing '='") from e
    current_dict = config_dict
    keys = key.split(".")
    for key in keys[:-1]:
        current_dict[key] = {}
        current_dict = current_dict[key]
    current_dict[keys[-1]] = value
    return config_dict


def update_config_from_cli_args(arg_list: list[str], config):
    if arg_list is None or not arg_list:
        return config
    for arg in arg_list:
        key, value = arg.split("=")
        logger.info(f"Updating config '{key}' to value '{value}'")
        config = config.update_config(expand_config_string_syntax(arg))


def original_hifigan_leaky_relu(x):
    import torch.nn.functional as F

    return F.leaky_relu(x, 0.1)


def plot_spectrogram(spectrogram):
    import matplotlib.pylab as plt

    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(im, ax=ax)

    fig.canvas.draw()
    plt.close()

    return fig


def write_filelist(files, path):
    with open(path, "w", encoding="utf8") as f:
        if not files:
            logger.warning(f"Writing empty filelist file {path}")
            print("", file=f)  # header line, empty because we don't know the fields
            return
        # The base set of expected fieldnames
        fieldnames = [
            "basename",
            "language",
            "speaker",
            "characters",
            "character_tokens",
            "phones",
            "phone_tokens",
        ]
        # The fieldnames we actually found
        found_fieldnames = sorted(files[0].keys())
        # Use fieldnames in the order we expect, and append unexpected ones to the end
        fieldnames = [x for x in fieldnames if x in found_fieldnames] + [
            x for x in found_fieldnames if x not in fieldnames
        ]
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            delimiter="|",
            quoting=csv.QUOTE_NONE,
            escapechar="\\",
            lineterminator="\n",
        )
        writer.writeheader()
        for f in files:
            writer.writerow(f)


def lower(text):
    """
    >>> lower("MiXeD ÇÀSÉ")
    'mixed çàsé'
    """
    return text.lower()


def nfc_normalize(text):
    """
    >>> nfc_normalize("éçà")
    'éçà'
    """
    return normalize("NFC", text)


def read_festival(
    path,
    record_limit: int = 0,  # if non-zero, read only this many records
    text_field_name: str = "text",
) -> list[dict[str, str]]:
    """Read Festival format into filelist
    Args:
        path (Path): Path to festival format filelist
        record_limit: if non-zero, read only that many records
        text_field_name (str): the keyname for the returned text. Default is 'text'.
    Raises:
        ValueError: the file is not valid festival input
    """
    festival_pattern = re.compile(
        r"""
    \(\s*
    (?P<basename>[\w\d\-\_.]*)
    \s*
    "(?P<text>[^"]*)"
    \s*\)
    """,
        re.VERBOSE,
    )
    data = []
    f: Iterable[str]
    with open(path, encoding="utf-8") as f:
        if record_limit:
            f = islice(f, record_limit)
        for line in f:
            if match := re.search(festival_pattern, line.strip()):
                basename = match["basename"].strip()
                text = match["text"].strip()
                data.append({"basename": basename, text_field_name: text})
            else:
                raise ValueError(f'File {path} is not in the "festival" format.')
    return data


def sniff_and_return_filelist_data(path):
    """Sniff csv, and return dialect if not festival format:
    ( LJ0002 "this is the festival format" )
    Args:
        path (Path): path to filelist
    Returns:
        False if not csv
    """
    festival_pattern = re.compile(r'\( [\w\d_]* "[^"]*" \)')
    with open(path, newline="", encoding="utf8") as f:
        data = f.read(1024)
        f.seek(0)
        if re.search(festival_pattern, data):
            return read_festival(path)
        else:
            dialect = csv.Sniffer().sniff(data)
            reader = csv.DictReader(f, dialect=dialect)
            return list(reader)


def generic_dict_loader(
    path: str | Path,
    delimiter="|",
    quoting=csv.QUOTE_NONE,
    escapechar="\\",
    fieldnames=None,
    file_has_header_line=True,
    record_limit: int = 0,
) -> list[dict]:
    """This is the base function that should be used to parse *sv style tabular filelists.
        The psv variant can also be imported with generic_psv_filelist_reader
        The csv variant can be imported with generic_csv_filelist_reader

    Args:
        path (_type_): path to *sv tabular filelist
        delimiter (str, optional): column delimiter. Defaults to "|".
        quoting (_type_, optional): quoting strategy. Defaults to csv.QUOTE_NONE.
        escapechar (str, optional): escape character. Defaults to "\".
        fieldnames (_type_, optional): fieldnames to parse. Defaults to None.
        file_has_header_line (bool, optional): whether file has header line. Defaults to True.
        record_limit (int): if non-zero, read only this many records. Defaults to 0.

    Returns:
        list[dict]: a list of dicts representing the rows in the filelist
    """
    assert fieldnames is not None or file_has_header_line
    f: Iterable[str]
    with open(path, "r", newline="", encoding="utf8") as f:
        if record_limit:
            f = islice(f, record_limit)
        reader = csv.DictReader(
            f,
            fieldnames=fieldnames,
            delimiter=delimiter,
            quoting=quoting,
            escapechar=escapechar,
        )
        # When fieldnames is given, csv.DictReader assumes the first line is a data
        # line.  Skip it if the file has a header line.
        if fieldnames and file_has_header_line:
            next(reader)
        files = []
        for file in list(reader):
            if "basename" in file:
                file["basename"] = os.path.splitext(file["basename"])[0]
            files.append(file)
    return files


generic_psv_filelist_reader = generic_dict_loader
generic_xsv_filelist_reader = generic_dict_loader
generic_csv_filelist_reader = partial(generic_dict_loader, delimiter=",")


def collapse_whitespace(text: str):
    """
    >>> collapse_whitespace("  asdf  	   qwer   ")
    ' asdf qwer '
    """
    return re.sub(_whitespace_re, " ", text)


def strip_text(text: str):
    """
    >>> strip_text("  asdf  qwer ")
    'asdf  qwer'
    """
    return text.strip()


@contextmanager
def tqdm_joblib_context(tqdm_instance):
    """Context manager to make tqdm compatible with joblib.Parallel

    Runs the parallel jobs using joblib, but displays the nicer tqdm progress bar
    Only tested with tqdm.tqdm, but should also work with tqdm.notepad.tqdm and
    other variants

    Usage:
        with tqdm_joblib_context(tqdm(desc="my description", total=len(job_list))):
            joblib.Parallel(n_jobs=cpus)(delayed(fn)(item) for item in job_list)
    """
    import joblib.parallel

    class ParallelCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, out):
            tqdm_instance.update(n=self.batch_size)
            super().__call__(out)

    old_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = ParallelCallback
    try:
        yield
    finally:
        tqdm_instance.close()
        joblib.parallel.BatchCompletionCallBack = old_callback


def n_times(n: int) -> str:
    """Return a grammatically correct version of n times for n > 0.

    >>> n_times(1)
    'once'
    >>> n_times(2)
    'twice'
    >>> n_times(1001)
    '1001 times'
    """
    if n == 1:
        return "once"
    if n == 2:
        return "twice"
    return f"{n} times"


def pydantic_validation_error_shortener(e) -> str:
    """
    Helper function to shorten pydantic's ValidationError message to only show the first and last extra inputs.
    """
    a = str(e).splitlines()
    if len(a) > 7:
        return "\n".join(a[:4] + ["..."] + a[-3:])
    return str(e)


@contextmanager
def spinner(message: str = "Loading"):
    """Spinner for slow imports or model loading operations.

    Usage:
        with spinner():
            # do expensive imports and loads
    """
    from yaspin import yaspin
    from yaspin.core import Spinner

    interval = 333 if sys.stdout.isatty() else 15000
    with yaspin(
        spinner=Spinner("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏", interval), text=f"{message}...", timer=True
    ) as spinner:
        yield spinner
        spinner.ok("Done")


def check_file_not_empty(file_path: str | Path):
    """Raise ValueError if file_path does not exist or is an empty file.

    torch.load yields a core dump on an empty file, avoid that with a early checks
    """
    path = Path(file_path)
    if not path.exists():
        raise ValueError(f"File '{file_path}' does not exist")
    if path.stat().st_size == 0:
        raise ValueError(f"File '{file_path}' is empty")
