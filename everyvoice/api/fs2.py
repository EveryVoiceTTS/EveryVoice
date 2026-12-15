"""
Programmatic API to the EveryVoice FastSpeech2_lightning module

This API is intended for use as a stand-alone script or a Jupyter notebook or a
service like HuggingFace.

Before using this API, you must have prepared your data and configuration files using
the EveryVoice new-project wizard:

    everyvoice new-project

From there, you can start using the API, which largely parallels the CLI

Usage:

from everyvoice.api import fs2, hfgl
# preprocess and train
config = fs2.load_config("config/everyvoice-text-to-spec.yaml")
fs2.preprocess(config)
fs2.train(config)

# load models
model_path = "logs_and_checkpoints/FeaturePredictionExperiment/base/checkpoints/last.ckpt"
model = fs2.load_model(model_path)
vocoder_path = "logs_and_checkpoints/VocoderExperiment/base/checkpoints/last.ckpt"
vocoder = hfgl.load_model(vocoder_path)

texts = ["utterance 1", "utterance 2"]

# synthesize in memory: one Utterance per text, as soon as it is ready
for utterance in fs2.synthesize(model, texts, vocoder=vocoder):
    utterance.text, utterance.spec, utterance.wav, utterance.sample_rate

# synthesize and write files, as `everyvoice synthesize from-text` does
fs2.synthesize_to_files(model, texts, "output_dir", ["wav"], vocoder=vocoder)

# the same pipeline step by step, e.g., to work on whole batches
# Note that EveryVoice automatically splits long inputs into chunks for improved
# naturalness: fs2.text_to_spec() splits inputs and fs2.combine_chunks() combines results
batches = fs2.text_to_spec(model, texts)  # spectrograms, by batches of chunks
batches = fs2.spec_to_wav(batches, vocoder)  # optional: generate waveforms
utterances = fs2.unbatch(batches)  # one Utterance per chunk
utterances = fs2.combine_chunks(utterances)  # one Utterance per input text
utterances = fs2.write_to_files(  # optional: write files
    utterances, model, "output_dir", ["wav"], vocoder=vocoder
)
for utterance in utterances:  # nothing runs until you iterate
    utterance.text, utterance.spec, utterance.wav, utterance.sample_rate
"""

from everyvoice.model.feature_prediction.FastSpeech2_lightning.fs2.api import (
    SynthesisBatch,
    SynthesisInput,
    Utterance,
    combine_chunks,
    load_config,
    load_model,
    preprocess,
    spec_to_wav,
    synthesize,
    synthesize_to_files,
    text_to_spec,
    train,
    unbatch,
    write_to_files,
)

__all__ = [
    "load_config",
    "preprocess",
    "train",
    "load_model",
    "synthesize",
    "synthesize_to_files",
    "text_to_spec",
    "spec_to_wav",
    "unbatch",
    "combine_chunks",
    "write_to_files",
    "SynthesisInput",
    "SynthesisBatch",
    "Utterance",
]
