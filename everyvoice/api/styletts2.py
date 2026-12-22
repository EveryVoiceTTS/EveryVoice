"""
Programmatic API to the EveryVoice StyleTTS2_lightning module

This API is intended for use as a stand-alone script or a Jupyter notebook or a
service like HuggingFace.

Before using this API, you must have prepared your data and configuration files using
the EveryVoice new-project wizard:

    everyvoice new-project

From there, you can start using the API, which largely parallels the CLI

Usage:

from everyvoice.api import styletts2
# preprocess and train
config = styletts2.load_config("config/everyvoice-text-to-wav.yaml")
styletts2.preprocess(config)
styletts2.train(config, mode="first")
styletts2.train(config, mode="second")

# load the model
model_path = "logs_and_checkpoints/E2E-Experiment/base/checkpoints/stage-2-last.ckpt"
model = styletts2.load_model(model_path)

texts = ["utterance 1", "utterance 2"]

# synthesize in memory: one Utterance per text, as soon as it is ready; the voice
# and style come from the reference audio
for utterance in styletts2.synthesize(model, texts, reference="reference.wav"):
    utterance.text, utterance.wav, utterance.sample_rate

# a reference's style can be computed once and reused across calls
style = styletts2.encode_reference(model, "reference.wav")

# each text can have its own reference, speaker, language or basename
texts = [
    styletts2.SynthesisInput("utterance 1", reference="other-reference.wav"),
    "utterance 2",
]

# synthesize and write files, as `everyvoice synthesize text-to-wav` does
styletts2.synthesize_to_files(model, texts, "output_dir", ["wav"], reference=style)

# the same pipeline step by step
# Note that EveryVoice automatically splits long inputs into chunks for improved
# naturalness: styletts2.text_to_wav() splits inputs and styletts2.combine_chunks()
# combines results
utterances = styletts2.text_to_wav(model, texts, reference=style)  # one per chunk
utterances = styletts2.combine_chunks(utterances)  # one Utterance per input text
utterances = styletts2.write_to_files(  # optional: write files
    utterances, model, "output_dir", ["wav"]
)
for utterance in utterances:  # nothing runs until you iterate
    utterance.text, utterance.wav, utterance.sample_rate
"""

from everyvoice.model.e2e.StyleTTS2_lightning.styletts2.api import (
    SynthesisInput,
    Utterance,
    combine_chunks,
    encode_reference,
    load_config,
    load_model,
    preprocess,
    synthesize,
    synthesize_to_files,
    text_to_wav,
    train,
    write_to_files,
)

__all__ = [
    "load_config",
    "preprocess",
    "train",
    "load_model",
    "encode_reference",
    "synthesize",
    "synthesize_to_files",
    "text_to_wav",
    "combine_chunks",
    "write_to_files",
    "SynthesisInput",
    "Utterance",
]
