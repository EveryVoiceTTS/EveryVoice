"""Tests for the HiFiGAN vocoder (hfgl).

TO MIGRATE: these tests belong in the HiFiGAN_iSTFT_lightning submodule. They live
here only because that submodule doesn't have its own tests folder and CI yet.
Move this whole file there when it does.
"""

import pytest
import torch
import torch.nn.functional as F

from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.config import HiFiGANConfig
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.model import HiFiGAN
from everyvoice.model.vocoder.HiFiGAN_iSTFT_lightning.hfgl.utils import (
    synthesize_data,
)
from everyvoice.tests.stubs import TEST_CONTACT

# A smaller generator than the default, to keep the tests fast
SMALL = {"upsample_initial_channel": 64}
# istft_layer upsamples by 4 itself, so it needs fewer upsampling layers
ISTFT = {
    "istft_layer": True,
    "upsample_rates": [8, 8],
    "upsample_kernel_sizes": [16, 16],
}
GENERATOR_CONFIGS = [
    pytest.param(SMALL, id="waveform"),
    pytest.param(SMALL | {"resblock": "2"}, id="waveform-resblock2"),
    pytest.param(SMALL | ISTFT, id="istft"),
    pytest.param(SMALL | ISTFT | {"resblock": "2"}, id="istft-resblock2"),
]


def make_vocoder(model_config: dict) -> HiFiGAN:
    """A randomly initialized vocoder, set up for synthesis as
    load_hifigan_from_checkpoint() does"""
    torch.manual_seed(0)
    vocoder = HiFiGAN(HiFiGANConfig(contact=TEST_CONTACT, model=model_config))
    vocoder.generator.eval()
    vocoder.generator.remove_weight_norm()
    return vocoder


def random_spec(n_mels: int, n_frames: int) -> torch.Tensor:
    return torch.randn(1, n_mels, n_frames) * 2 - 5


@pytest.mark.parametrize("model_config", GENERATOR_CONFIGS)
def test_padded_batch_matches_items_alone(model_config):
    vocoder = make_vocoder(model_config)
    config = vocoder.config
    n_mels = config.preprocessing.audio.n_mels
    short_spec, long_spec = random_spec(n_mels, 20), random_spec(n_mels, 50)
    short_alone, _ = synthesize_data(short_spec, vocoder, config)
    long_alone, _ = synthesize_data(long_spec, vocoder, config)
    n_samples = short_alone.size(-1)

    # Padding with a non-zero value, as a text-to-spec model's padded batch has
    batch = torch.cat([F.pad(short_spec, (0, 30), value=-5.0), long_spec])
    lengths = torch.tensor([20, 50])
    wavs, _ = synthesize_data(batch, vocoder, config, lengths)

    assert wavs.shape == (2, 1, long_alone.size(-1))
    torch.testing.assert_close(wavs[0, :, :n_samples], short_alone[0])
    assert not wavs[0, :, n_samples:].any()
    torch.testing.assert_close(wavs[1], long_alone[0])

    # Without lengths, the padding does change the short item's waveform: this
    # is what the test above guards against
    unmasked, _ = synthesize_data(batch, vocoder, config)
    assert not torch.allclose(unmasked[0, :, :n_samples], short_alone[0])


@pytest.mark.parametrize("model_config", GENERATOR_CONFIGS)
def test_unpadded_lengths_change_nothing(model_config):
    vocoder = make_vocoder(model_config)
    config = vocoder.config
    spec = random_spec(config.preprocessing.audio.n_mels, 20)
    without_lengths, _ = synthesize_data(spec, vocoder, config)
    with_lengths, _ = synthesize_data(spec, vocoder, config, torch.tensor([20]))
    assert torch.equal(with_lengths, without_lengths)


@pytest.mark.parametrize("model_config", GENERATOR_CONFIGS)
def test_get_output_lengths(model_config):
    generator = make_vocoder(model_config).generator
    n_mels = generator.config.preprocessing.audio.n_mels
    lengths = [7, 20]
    output_sizes = []
    for n_frames in lengths:
        with torch.no_grad():
            output = generator(random_spec(n_mels, n_frames))
        if generator.config.model.istft_layer:
            output, _phase = output
        output_sizes.append(output.size(-1))
    assert generator.get_output_lengths(torch.tensor(lengths)).tolist() == output_sizes
