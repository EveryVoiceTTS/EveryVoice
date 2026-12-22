"""Synthesis output shared by the models: the Utterance base class, and combining
the chunks of each input text.

Deliberately light: no torch imports.
"""

import dataclasses
from collections.abc import Iterable, Iterator
from typing import Any, TypeVar

from everyvoice.utils import resolve_chunked_basename


@dataclasses.dataclass(kw_only=True)
class Utterance:
    """One synthesized chunk of input text, or a whole text once combined.

    Each model shall subclass this and add its own outputs.

    Chunked utterances use chunk_index and is_last_chunk to track their positions.

    Complete utterances (whether they were never chunked or they were recombined) will
    have chunk_index == 0 and is_last_chunk == True.

    Attributes:
        index: which input text this is a chunk of (its position in the input)
        chunk_index: the position of this chunk within its input text
        is_last_chunk: whether this is the last chunk of its input text
        space_after: whether the input text had whitespace after this chunk
        text: the text of this chunk
        basename: as used to synthesize this chunk
        speaker: as used to synthesize this chunk
        language: as used to synthesize this chunk
    """

    index: int
    chunk_index: int
    is_last_chunk: bool
    space_after: bool
    text: str
    basename: str
    speaker: str
    language: str


# Using this _UtteranceT TypeVar lets group_chunks() and combine_chunk_texts() below
# be type checked by mypy according to the subclasses passed by the callers, with
# the return type calculated from the argument type.
# With Python 3.12+, we could have used
#     def group_chunks[U: Utterance](utterances: Iterable[U]) -> ...
# but with Python 3.10 we need TypeVar for clean typing.
_UtteranceT = TypeVar("_UtteranceT", bound=Utterance)


def group_chunks(utterances: Iterable[_UtteranceT]) -> Iterator[list[_UtteranceT]]:
    """Yield the chunks of each input text together, as soon as its last chunk
    comes in.

    Args:
        utterances: the chunks of each text must be consecutive and in order, and
            the last one must come in.

    Raises:
        ValueError: if utterances doesn't respect the conditions above.
    """
    pending: list[_UtteranceT] = []
    for utterance in utterances:
        expected_chunk_index = len(pending)
        if pending and utterance.index != pending[0].index:
            raise ValueError(
                f"Text {pending[0].index} is missing its last chunk: got a chunk of "
                f"text {utterance.index} after its chunk {pending[-1].chunk_index}."
            )
        if utterance.chunk_index != expected_chunk_index:
            raise ValueError(
                f"Chunks of text {utterance.index} are out of order: expected chunk "
                f"{expected_chunk_index}, got chunk {utterance.chunk_index}."
            )
        pending.append(utterance)
        if utterance.is_last_chunk:
            yield pending
            pending = []
    if pending:
        raise ValueError(
            f"Text {pending[0].index} is missing its last chunk: the input ended "
            f"after its chunk {pending[-1].chunk_index}."
        )


def combine_chunk_texts(chunks: list[_UtteranceT], **changes: Any) -> _UtteranceT:
    """The first chunk, as the whole text of chunks, with changes applied.

    - its text is the chunks' texts joined back as in the input text: with a
      single space after the chunks that were followed by a space in the input;
    - its basename is the one shared by all chunks, or else a slug of its text;
    - it has chunk_index 0, is_last_chunk True and space_after False, like a text
      that was not split.
    """
    text = "".join(
        chunk.text + (" " if chunk.space_after else "") for chunk in chunks[:-1]
    )
    text += chunks[-1].text
    return dataclasses.replace(
        chunks[0],
        is_last_chunk=True,
        space_after=False,
        text=text,
        basename=resolve_chunked_basename([chunk.basename for chunk in chunks], text),
        **changes,
    )
