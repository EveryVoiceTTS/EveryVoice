"""
Programmatic API to the EveryVoice HiFiGAN_iSTFT_lightning module

This API is intended for use as a stand-alone script or a Jupyter notebook or a
service like HuggingFace.

Use this API directly for training and for copy synthesis from Mel spectrograms.

For a full synthesis pipeline from text, use the fs2 API instead, where its
spec_to_wav() and synthesize*() functions wrap hfgl copy synthesis in an
optimized way.

Before using this API, you must have prepared your data and configuration files using
the EveryVoice new-project wizard:

    everyvoice new-project

From there, you can start using the API, which largely parallels the CLI

Usage:

from everyvoice.api import hfgl
config = hfgl.load_config("config/everyvoice-spec-to-wav.yaml")
# preprocess and train
# hfgl.preprocess() is not necessary if you already ran fs2.preprocess() in the
# same project
hfgl.preprocess(config)
hfgl.train(config)

# load model
vocoder_path = "logs_and_checkpoints/VocoderExperiment/base/checkpoints/last.ckpt"
vocoder = hfgl.load_model(vocoder_path)

spec_path = "synthesis_output/synthesized_spec/test--speaker_0--eng--spec-pred-22050-mel-librosa.pt"
spec = hfgl.load_spec(spec_path, vocoder.device)

# Perform copy synthesis in memory:
wav, sample_rate = hfgl.synthesize(vocoder, spec)

# Perform copy synthesis on disk:
wav_path = hfgl.synthesize_file(vocoder, spec_path)
"""

from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.api import (
    load_config,
    load_model,
    load_spec,
    preprocess,
    synthesize,
    synthesize_file,
    train,
)

__all__ = [
    "load_config",
    "preprocess",
    "train",
    "load_model",
    "load_spec",
    "synthesize",
    "synthesize_file",
]
