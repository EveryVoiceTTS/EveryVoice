# Adapted by the NRC for the purposes of EveryVoice, from
# https://github.com/fakerybakery/txtsplit
# which describes itself as
#   Tortoise TTS's text splitter, repackaged. All credit goes to the author of Tortoise TTS.
# Tortoise TTS: https://github.com/neonbjb/tortoise-tts
# License: Apache License 2.0

import re
from typing import TYPE_CHECKING, Optional

from everyvoice import logger

if TYPE_CHECKING:
    from everyvoice.config.text_config import TextConfig


def resolve_split_params(
    text_config: "TextConfig",
    language: Optional[str],
    *,
    desired_length: int = 100,
    max_length: int = 200,
) -> "tuple[bool, tuple[int, int, str, str]]":
    """Resolve the parameters for text chunking from a model's ``TextConfig``.

    Returns ``(split_text, (desired_length, max_length, strong_boundaries,
    weak_boundaries))``, where the second element can be splatted straight into
    ``chunk_text``. ``desired_length``/``max_length`` are passed through as given
    -- callers that have per-model length statistics resolve those first and
    supply them here; the boundary lookup (and its fallbacks) is shared.
    """
    split_text: bool = text_config.split_text

    strong_boundaries = ""
    weak_boundaries = ""

    if split_text:
        try:
            effective_language = language or ""
            strong_boundaries = text_config.boundaries[effective_language].strong
            weak_boundaries = text_config.boundaries[effective_language].weak
        except KeyError:
            logger.warning(
                f"Boundaries for language '{language}' could not be found in "
                "TextConfig. Chunking will not be performed."
            )

    return split_text, (
        int(desired_length),
        int(max_length),
        strong_boundaries,
        weak_boundaries,
    )


def chunk_text(
    text: str,
    desired_length: int = 100,
    max_length: int = 200,
    strong_boundaries: str = "!?.",
    weak_boundaries: str = ":;,",
) -> list[str]:
    """
    Split text into chunks of approximately `desired_length`,
    trying to preserve sentence boundaries (!?.), with commas as lower-priority fallbacks.
    """
    return [
        chunk
        for chunk, _space_after in chunk_text_with_spacing(
            text, desired_length, max_length, strong_boundaries, weak_boundaries
        )
    ]


def chunk_text_with_spacing(  # noqa: C901
    text: str,
    desired_length: int = 100,
    max_length: int = 200,
    strong_boundaries: str = "!?.",
    weak_boundaries: str = ":;,",
) -> list[tuple[str, bool]]:
    """
    Split text into chunks as chunk_text() does, and tell how to join them back.

    Returns: a (chunk, space_after) pair for each chunk, where space_after says
        whether text had whitespace between this chunk and the next one.
    """
    # Validate arguments
    assert desired_length < max_length

    # Normalize input
    text = re.sub(r"\n\n+", "\n", text)
    text = re.sub(r"\s+", " ", text)

    chunks = []
    current = ""
    pos = 0
    end = len(text)
    in_quote = False
    strong_splits = []
    weak_splits = []

    def peek(offset):
        idx = pos + offset
        if 0 <= idx < end:
            return text[idx]
        return ""

    def add_split(type_):
        if type_ == "strong":
            strong_splits.append(len(current))
        elif type_ == "weak":
            weak_splits.append(len(current))

    def commit():
        nonlocal current, strong_splits, weak_splits
        if current.strip():
            chunks.append(current.strip())
        current = ""
        strong_splits = []
        weak_splits = []

    while pos < end:
        char = text[pos]
        current += char

        # Handle quote toggling
        if char == '"':
            in_quote = not in_quote

        # Record potential split points
        if not in_quote:
            if char == "\n":
                add_split("strong")
            elif char in strong_boundaries and peek(1) in "\n ":
                add_split("strong")
            elif char in weak_boundaries and peek(1) in "\n ":
                add_split("weak")

        # If chunk is too long, find best place to split
        if len(current) >= max_length:
            split_at = None
            if strong_splits and len(current) > desired_length / 2:
                split_at = strong_splits[-1]
            elif weak_splits and len(current) > desired_length / 2:
                split_at = weak_splits[-1]

            if split_at:
                chunks.append(current[:split_at].strip())
                current = current[split_at:].lstrip()
            else:
                # fallback: force split at max_length
                chunks.append(current.strip())
                current = ""

            strong_splits = []
            weak_splits = []

        # Early commit on strong boundary
        elif not in_quote and (
            char == "\n" or (char in strong_boundaries and peek(1) in "\n ")
        ):
            if len(current) >= desired_length:
                commit()

        pos += 1

    if current.strip():
        chunks.append(current.strip())

    # Each chunk is a stripped slice of text, and only whitespace separates
    # consecutive chunks, so searching from the end of the previous chunk finds
    # exactly where each one is.
    spans = []
    search_from = 0
    for chunk in chunks:
        start = text.index(chunk, search_from)
        search_from = start + len(chunk)
        spans.append((chunk, start, search_from))

    # Final filtering
    non_lexical = rf"^[\s{re.escape(strong_boundaries + weak_boundaries)}]*$"
    kept = [span for span in spans if span[0] and not re.match(non_lexical, span[0])]

    # space_after: whether there is whitespace in text between a chunk and the next
    result = []
    for i, (chunk, _start, end) in enumerate(kept):
        if i + 1 < len(kept):
            next_start = kept[i + 1][1]
            space_after = bool(re.search(r"\s", text[end:next_start]))
        else:
            space_after = False
        result.append((chunk, space_after))
    return result
