#!/usr/bin/env python

import string
import sys
from pathlib import Path
from unicodedata import normalize

import pytest
from pydantic import ValidationError

from everyvoice import exceptions
from everyvoice.config.text_config import Punctuation, Symbols, TextConfig
from everyvoice.config.type_definitions import TargetTrainingTextRepresentationLevel
from everyvoice.model.feature_prediction.config import FeaturePredictionConfig
from everyvoice.tests.stubs import TEST_CONTACT, capture_logs
from everyvoice.text.features import N_PHONOLOGICAL_FEATURES
from everyvoice.text.lookups import build_lookup, lookuptables_from_data
from everyvoice.text.text_processor import JOINER_SUBSTITUTION, TextProcessor
from everyvoice.text.textsplit import (
    chunk_text,
    chunk_text_with_spacing,
    resolve_split_params,
)
from everyvoice.text.utils import apply_to_replace_helper, is_sentence_final
from everyvoice.utils import (
    collapse_whitespace,
    generic_psv_filelist_reader,
    lower,
    nfc_normalize,
)


class TestText:
    """Basic test for text input configuration"""

    def setup_method(self) -> None:
        self.base_text_processor = TextProcessor(
            TextConfig(symbols=Symbols(letters=list(string.ascii_letters))),
        )

    def test_text_to_sequence(self):
        text = "hello world"
        sequence = self.base_text_processor.encode_text(text)
        assert self.base_text_processor.decode_tokens(sequence, "", "") == text

    def test_token_sequence_to_text(self):
        sequence = [60, 57, 64, 64, 67, 1, 75, 67, 70, 64, 56]
        assert self.base_text_processor.encode_text("hello world") == sequence

    def test_hardcoded_symbols(self):
        assert self.base_text_processor.encode_text("\x80 \x80") == [
            0,
            1,
            0,
        ], "pad should be Unicode PAD symbol and index 0, whitespace should be index 1"

    def test_cleaners_with_upper(self):
        text = "hello world"
        text_upper = "HELLO WORLD"
        upper_text_processor = TextProcessor(
            TextConfig(
                cleaners=[collapse_whitespace, lower],
                symbols=Symbols(letters=list(string.ascii_letters)),
            ),
        )
        sequence = upper_text_processor.encode_text(text_upper)
        assert upper_text_processor.decode_tokens(sequence, "", "") == text

    def test_no_duplicate_punctuation(self):
        with pytest.raises(ValidationError):
            TextConfig(symbols=Symbols(letters=[":"] + list(string.ascii_letters)))

    def test_punctuation(self):
        text = "hello! How are you? My name's: foo;."
        upper_text_processor = TextProcessor(
            TextConfig(
                cleaners=[collapse_whitespace, lower],
                symbols=Symbols(letters=list(string.ascii_letters)),
            ),
        )
        tokens = upper_text_processor.apply_tokenization(
            upper_text_processor.normalize_text(text)
        )
        assert upper_text_processor.apply_punctuation_rules(tokens) == [
            "h",
            "e",
            "l",
            "l",
            "o",
            "<EXCL>",
            " ",
            "h",
            "o",
            "w",
            " ",
            "a",
            "r",
            "e",
            " ",
            "y",
            "o",
            "u",
            "<QINT>",
            " ",
            "m",
            "y",
            " ",
            "n",
            "a",
            "m",
            "e",
            "<QUOTE>",
            "s",
            "<COLON>",
            " ",
            "f",
            "o",
            "o",
            "<SEMICOL>",
            "<PERIOD>",
        ]

    def test_phonological_features(self):
        moh_config = FeaturePredictionConfig(
            contact=TEST_CONTACT,
            text=TextConfig(
                cleaners=[collapse_whitespace, lower, nfc_normalize],
                symbols=Symbols(
                    letters=[
                        "ʌ̃̀ː",
                        "ʌ̃́ː",
                        "t͡ʃ",
                        "d͡ʒ",
                        "ʌ̃́",
                        "ʌ̃ː",
                        "kʰʷ",
                        "ũ̀ː",
                        "ɡʷ",
                        "áː",
                        "àː",
                        "aː",
                        "ʌ̃",
                        "èː",
                        "éː",
                        "iː",
                        "íː",
                        "ìː",
                        "kʷ",
                        "ṹː",
                        "óː",
                        "òː",
                        "ʃ",
                        "d",
                        "ɡ",
                        "á",
                        "a",
                        "é",
                        "e",
                        "í",
                        "i",
                        "k",
                        "n",
                        "ṹ",
                        "ũ",
                        "ó",
                        "o",
                        "r",
                        "h",
                        "t",
                        "s",
                        "w",
                        "f",
                        "j",
                        "ʔ",
                    ]
                ),
            ),
        )
        moh_text_processor = TextProcessor(moh_config.text)
        normalized_text = moh_text_processor.normalize_text("shéːkon")
        one_hot_tokens = moh_text_processor.encode_text(
            normalized_text, quiet=True
        )  # this finds ː as OOV
        g2p_tokens = moh_text_processor.encode_text(
            normalized_text, lang_id="moh", apply_g2p=True
        )
        feats = moh_text_processor.encode_text(
            normalized_text,
            lang_id="moh",
            apply_g2p=True,
            encode_as_phonological_features=True,
        )
        assert moh_text_processor.decode_tokens(g2p_tokens, "", "") == "séːɡũ"
        assert len(g2p_tokens) == len(feats)
        assert len(g2p_tokens) != len(one_hot_tokens)
        assert len(feats[0]) == N_PHONOLOGICAL_FEATURES

    def test_duplicates_removed(self):
        duplicate_symbols_text_processor = TextProcessor(
            TextConfig(
                symbols=Symbols(letters=list(string.ascii_letters), duplicate=["e"])
            )
        )
        assert (
            len([x for x in duplicate_symbols_text_processor.symbols if x == "e"]) == 1
        )

    def test_empty_symbol_dropped_after_normalization(self):
        # a to_replace rule (or cleaner) that collapses a symbol to '' must not
        # leave '' in the declared symbol set
        config = TextConfig(
            symbols=Symbols(letters=list(string.ascii_letters)),
            to_replace={"x": ""},
        )
        assert "" not in config.symbols.letters

    def test_to_replace_sorted_longest_key_first(self):
        # rules are applied in dict order via re.sub, so a shorter key must
        # never come before a longer key it's a substring of, or the longer
        # rule would never get a chance to match
        config = TextConfig(to_replace={"a": "1", "abc": "2", "ab": "3"})
        assert list(config.to_replace.keys()) == ["abc", "ab", "a"]

    def test_to_replace_helper_applies_longest_key_first(self):
        # if 'a' were applied before 'abc', 'abc' would become '1bc' before
        # the 'abc' rule ever got a chance to match
        config = TextConfig(to_replace={"a": "1", "abc": "2"})
        assert apply_to_replace_helper("abc", config.to_replace) == "2"

    def test_bad_symbol_configuration(self):
        with pytest.raises(ValidationError):
            TextProcessor(
                TextConfig(symbols=Symbols(letters=list(string.ascii_letters), bad=[1]))
            )

    def test_dipgrahs(self):
        digraph_text_processor = TextProcessor(
            TextConfig(
                symbols=Symbols(letters=list(string.ascii_letters), digraph=["ee"])
            )
        )
        text = "ee"  # should be treated as "ee" and not two instances of "e"
        sequence = digraph_text_processor.encode_text(text)
        assert len(sequence) == 1

    def test_normalization(self):
        # This test doesn't really test very much, but just here to highlight that base cleaning doesn't involve NFC
        accented_text_processor = TextProcessor(
            TextConfig(
                cleaners=[nfc_normalize],
                symbols=Symbols(letters=list(string.ascii_letters), accented=["é"]),
            ),
        )
        text = "he\u0301llo world"
        sequence = accented_text_processor.encode_text(text)
        assert accented_text_processor.decode_tokens(sequence, "", "") != text
        assert accented_text_processor.decode_tokens(sequence, "", "") == normalize(
            "NFC", text
        )
        assert self.base_text_processor.normalize_text(text) != normalize("NFC", text)

    def test_missing_symbol(self):
        text = "h3llo world"
        sequence = self.base_text_processor.encode_text(text)
        assert self.base_text_processor.decode_tokens(sequence) != text
        assert "3" in self.base_text_processor.missing_symbols
        assert self.base_text_processor.missing_symbols["3"] == 1

    def test_use_slash(self):
        text = "word/token"
        text_processor = TextProcessor(
            TextConfig(symbols=Symbols(letters=list(string.ascii_letters) + ["/"])),
        )
        sequence = text_processor.encode_text(text)
        decoded = text_processor.decode_tokens(sequence)
        assert decoded == "w/o/r/d/" + JOINER_SUBSTITUTION + "/t/o/k/e/n"
        encoded = text_processor.encode_escaped_string_sequence(decoded)
        assert encoded == sequence

        with pytest.raises(exceptions.OutOfVocabularySymbolError):
            # / is OOV, so JOINER_SUBSTITUTION will also be OOV
            self.base_text_processor.encode_escaped_string_sequence(decoded)

    def test_encode_string_tokens(self):
        assert self.base_text_processor.encode_string_tokens(
            ["a", "b", ",", " ", "c"]
        ) == self.base_text_processor.encode_escaped_string_sequence("a/b/,/ /c")
        with pytest.raises(exceptions.OutOfVocabularySymbolError):
            self.base_text_processor.encode_string_tokens(["oov"])
        with pytest.raises(exceptions.OutOfVocabularySymbolError):
            self.base_text_processor.encode_string_tokens([JOINER_SUBSTITUTION])

    def test_is_sentence_final(self):
        assert is_sentence_final("!")
        assert is_sentence_final("?")
        assert is_sentence_final(".")
        assert is_sentence_final("᙮")
        assert not is_sentence_final("¡")
        assert not is_sentence_final("¿")


class TestLookupTable:
    def test_build_lookup(self):
        """Make sure the original order of the keys is preserved"""
        key = "speaker"
        data = [
            {key: "Samuel"},
            {key: "Eric"},
            {key: "Eric"},
            {key: "Marc"},
            {key: "Aidan"},
            {key: "Marc"},
            {key: "Samuel"},
        ]
        speaker2id = build_lookup(data, key)
        assert speaker2id == {
            "Samuel": 0,
            "Eric": 1,
            "Marc": 2,
            "Aidan": 3,
        }


class TestLookupTables:
    def test_lookuptables_from_data(self):
        """
        Text looluptables for a multilangual and multispeaker.
        """
        base_path = Path(__file__).parent / "data/lookuptable/"
        lang2id, speaker2id = lookuptables_from_data(
            (
                generic_psv_filelist_reader(base_path / "training_filelist.psv"),
                generic_psv_filelist_reader(base_path / "validation_filelist.psv"),
            )
        )
        assert lang2id == {
            "crk": 0,
            "git": 1,
            "str": 2,
        }, "Language lookup tables differ"
        assert speaker2id == {
            "0": 0,
            "1": 1,
            "2": 2,
            "3": 3,
        }, "Speaker lookup tables differ."

    def test_no_language(self):
        """
        Test a datasest that has no language.
        """

        def remove_language(data: list[dict[str, str]]) -> list[dict[str, str]]:
            for d in data:
                del d["language"]
            return data

        base_path = Path(__file__).parent / "data/lookuptable/"
        lang2id, speaker2id = lookuptables_from_data(
            (
                remove_language(
                    generic_psv_filelist_reader(base_path / "training_filelist.psv")
                ),
                remove_language(
                    generic_psv_filelist_reader(base_path / "validation_filelist.psv")
                ),
            )
        )
        assert lang2id == {}, "Language lookup tables differ"
        assert speaker2id == {
            "0": 0,
            "1": 1,
            "2": 2,
            "3": 3,
        }, "Speaker lookup tables differ."

    def test_no_speaker(self):
        """
        Test a datasest that has no speaker.
        """

        def remove_speaker(data: list[dict[str, str]]) -> list[dict[str, str]]:
            for d in data:
                del d["speaker"]
            return data

        base_path = Path(__file__).parent / "data/lookuptable/"
        lang2id, speaker2id = lookuptables_from_data(
            (
                remove_speaker(
                    generic_psv_filelist_reader(base_path / "training_filelist.psv")
                ),
                remove_speaker(
                    generic_psv_filelist_reader(base_path / "validation_filelist.psv")
                ),
            )
        )
        assert lang2id == {
            "crk": 0,
            "git": 1,
            "str": 2,
        }, "Language lookup tables differ"
        assert speaker2id == {}, "Speaker lookup tables differ."


class TestPunctuation:
    def test_all(self):
        """Make sure we get the union of all punctuation characters when calling `all`."""
        punctuation = Punctuation()
        assert punctuation.all == {
            "?",
            "¿",
            "!",
            "¡",
            ",",
            ";",
            '"',
            "'",
            "«",
            "”",
            ":",
            "»",
            "-",
            "—",
            ".",
            "“",
            "…",
            "]",
            "}",
            "[",
            ")",
            "*",
            "{",
            "(",
        }


class TestSymbols:
    def test_all_except_punctuation(self):
        """Not withstanding the random new member variables defined by the
        user, we should get the union of them excluding what is in
        `punctuation`.
        """
        symbols = Symbols(
            dataset1=["a", "b"],
            dataset2=["X", "Y", "Z"],
        )
        assert symbols.all_except_punctuation == {"a", "b", "X", "Y", "Z", "<SIL>"}

    def test_for_representation_level(self):
        """Suffixed {label}_characters/{label}_phones fields should only be
        included for a matching level; unsuffixed fields (like the bare
        `letters` field here) are always included regardless of level.
        """
        symbols = Symbols(
            letters=["a", "b"],
            ds1_characters=["X", "Y"],
            ds1_phones=["p", "q"],
        )
        assert symbols.for_representation_level(None) == symbols.all_except_punctuation
        assert symbols.for_representation_level(
            TargetTrainingTextRepresentationLevel.characters
        ) == {"a", "b", "X", "Y", "<SIL>"}
        assert symbols.for_representation_level(
            TargetTrainingTextRepresentationLevel.ipa_phones
        ) == {"a", "b", "p", "q", "<SIL>"}
        # phonological_features are computed from phone symbols, so they map
        # to the same _phones suffix as ipa_phones
        assert symbols.for_representation_level(
            TargetTrainingTextRepresentationLevel.phonological_features
        ) == {"a", "b", "p", "q", "<SIL>"}


class TestTextSplit:
    def test_strong_boundary(self):
        a = "There are approximately 70 Indigenous languages spoken in Canada from 10 distinct language families."
        b = "As a consequence of the residential school system and other policies of cultural suppression, the majority of these languages now have fewer than 500 fluent speakers remaining, most of them elderly."
        text = a + " " + b
        assert [a, b] == chunk_text(text)

    def test_weak_boundary(self):
        a = "There are approximately 70 Indigenous languages spoken in Canada from 10 distinct language families; as a consequence of the residential school system and other policies of cultural suppression,"
        b = "the majority of these languages now have fewer than 500 fluent speakers remaining, most of them elderly."
        text = a + " " + b
        assert [a, b] == chunk_text(text)

    def test_custom_desired_length(self):
        a = "There are approximately 70 Indigenous languages spoken in Canada!"
        b = "Among these, there are 10 distinct language families."
        c = "As a consequence of the residential school system and other policies of cultural suppression,"
        d = "the majority of these languages now have fewer than 500 fluent speakers remaining."
        e = "Most fluent speakers are elderly."
        text = a + " " + b + " " + c + " " + d + " " + e
        assert [a + " " + b, c + " " + d, e] == chunk_text(text, 75, 1000)

    def test_normalization(self):
        a = "Welcome to the EveryVoice Documentation! Please read the background section below."
        text = "       Welcome to     the EveryVoice       Documentation!\n\n\n\nPlease read the background section below.                        "
        assert [a] == chunk_text(text)

    def test_quote_toggling(self):
        text = 'There are approximately "70 Indigenous languages spoken in Canada. The majority of these languages" now have fewer than 500 fluent speakers remaining.'
        assert [text] == chunk_text(text, 75, 1000)

    def test_invalid_lengths(self):
        text = "Hello, world!"
        with pytest.raises(AssertionError):
            chunk_text(text, 200, 100)

    def test_no_boundaries(self):
        """
        When there are no boundaries, chunk_text should split at the max length (possibly in the middle of a word).
        """
        a = "There are approximately 70 Indigenous languages spoken in Canada from 10 distinct language families. As a consequence of the residential school system and other policies of cultural suppression, the m"
        b = "ajority of these languages now have fewer than 500 fluent speakers remaining, most of them elderly."
        text = a + b
        assert [a, b] == chunk_text(text, weak_boundaries="", strong_boundaries="")

    def test_custom_weak_boundaries(self):
        """
        Test that a split DOES NOT occur on the SENĆOŦEN , character.
        """
        # This text, in SENĆOŦEN, is the W̱SÁNEĆ Mission Statement (https://wsanecschoolboard.ca/sencoten-language/)
        a = "W̱UĆIST TŦE SKÁLs I,"  # This sentence is intentionally broken up mid-word
        b = "TŦE Ś,X̱ENAṈs ĆSE LÁ,E TŦE ÁLEṈENEȻ TŦE W̱SÁNEĆ."
        text = a + " " + b
        # With custom weak boundaries
        assert a not in chunk_text(text, 15, 30, weak_boundaries=":;")
        # Without custom weak boundaries
        assert a in chunk_text(text, 15, 30)

    def test_custom_strong_boundaries(self):
        """
        Test that the a split occurs on ᙮, the Cree full stop.
        """
        # This text, in East Cree, is from the 'Marriage and Inuits in the old days' story (https://www.eastcree.org/cree/en/stories/)
        a = "ᐧᐋᔥᑭᒡ ᐃᓐᑖᐦ ᑖᐹ ᐧᐃᒡ ᓃᔓᑳᐳᐧᐃᒡ ᐊᐧᐋᓂᒌ ᒥᒄ ᒌᐦ ᐧᐄᒋᒥᑑᒡ ᐋᑳ ᑭᐧᐹ ᐧᐃᒡ ᑖᑦ ᐋᔨᒻᐦᐋᐅᒋᒫᐤ᙮"
        b = "ᐄᔥᒋᒫᐅᒡ ᒌᐦ ᓂᐱᐦᐋᐅᒡ ᐄᔨᔨᐤᐦ ᒥᒄ ᒌᐦ ᑖᐤ ᐹᔨᒄ ᐄᔥᒌᒫᐤ ᐋᑳ ᐧᐃᒡ ᒦᐧᔮᔨᑎ ᐋᐦ ᓂᐱᐦᐄᐧᐋᑦ ᑳᐦ ᐧᐄᑎᒥᐧᐋᑦ ᐋᓂᔮᐦ ᐄᔨᔨᐤᐦ ᐋᐃᑖᔨᑎᒦᒡ ᐄᔥᒋᒫᐤ ᒑᓂᐱᐦᐋᔨᒡ ᑳᓂᑎᐧᐋᔨᑎᒧᐧᐋᑦ ᒋᔥᑖᒫᐤ᙮"
        text = a + " " + b
        # Behaviour with custom strong boundary
        assert [a, b] == chunk_text(text, 50, 200, strong_boundaries="᙮")
        # Without custom strong boundary
        assert [text] == chunk_text(text, 50, 200)


def rejoin(chunks: list[tuple[str, bool]]) -> str:
    """Join chunk_text_with_spacing()'s chunks back together, as documented"""
    return "".join(
        chunk + (" " if space_after else "") for chunk, space_after in chunks
    )


class TestTextSplitWithSpacing:
    def test_boundaries(self):
        text = "One two three. Four five six, seven eight nine."
        chunks = chunk_text_with_spacing(text, 10, 20)
        assert chunks == [
            ("One two three.", True),
            ("Four five six,", True),
            ("seven eight nine.", False),
        ]
        assert rejoin(chunks) == text

    def test_cut_in_a_word(self):
        """A chunk cut at max_length in the middle of a word has no space after"""
        text = "abcdefghij klmnopqrst uvwxyz"
        chunks = chunk_text_with_spacing(text, 5, 10, "", "")
        assert chunks == [
            ("abcdefghij", True),  # cut just before a space
            ("klmnopqrs", False),  # cut in the middle of a word
            ("t uvwxyz", False),
        ]
        assert rejoin(chunks) == text

    def test_chunks_left_out(self):
        """Chunks of only punctuation are left out: the space around them stays"""
        chunks = chunk_text_with_spacing("bye now. ..... Again", 5, 50)
        assert chunks == [("bye now.", True), ("Again", False)]
        chunks = chunk_text_with_spacing("abcdefghij" + "." * 10 + "klm", 5, 10, ".")
        assert chunks == [("abcdefghij", False), ("klm", False)]

    def test_normalized_whitespace(self):
        text = "  One two\tthree.\n\nFour   five six.  "
        chunks = chunk_text_with_spacing(text, 10, 20)
        assert rejoin(chunks) == "One two three. Four five six."

    @pytest.mark.parametrize(
        "text, lengths",
        [
            ("Hello, world!", (100, 200)),
            ("", (100, 200)),
            ("...", (100, 200)),
            ("x" * 25 + " tail, and then. More text here! Done", (10, 20)),
        ],
    )
    def test_same_chunks_as_chunk_text(self, text, lengths):
        assert [chunk for chunk, _ in chunk_text_with_spacing(text, *lengths)] == (
            chunk_text(text, *lengths)
        )


class TestResolveSplitParams:
    """The shared boundary/param resolver used by both the FastSpeech2 and
    StyleTTS2 synthesis paths."""

    def _config(self, split_text=True, boundaries=None):
        return TextConfig(
            split_text=split_text,
            boundaries=boundaries if boundaries is not None else {},
        )

    def test_split_disabled_returns_empty_boundaries(self):
        split, params = resolve_split_params(self._config(split_text=False), "eng")
        assert split is False
        assert params == (100, 200, "", "")

    def test_known_language_uses_configured_boundaries(self):
        config = self._config(boundaries={"eng": {"strong": "!?.", "weak": ":;,"}})
        split, params = resolve_split_params(config, "eng")
        assert split is True
        assert params == (100, 200, "!?.", ":;,")

    def test_unknown_language_warns_and_falls_back_to_no_boundaries(self):
        config = self._config(boundaries={"eng": {"strong": "!?.", "weak": ":;,"}})
        with capture_logs() as logs:
            split, params = resolve_split_params(config, "fra")
        assert split is True
        assert params == (100, 200, "", "")
        assert any("could not be found" in message for message in logs)

    def test_desired_and_max_length_passthrough(self):
        config = self._config(boundaries={"eng": {"strong": "!?.", "weak": ":;,"}})
        _, params = resolve_split_params(
            config, "eng", desired_length=42, max_length=99
        )
        assert params == (42, 99, "!?.", ":;,")


if __name__ == "__main__":
    pytest.main(sys.argv)
