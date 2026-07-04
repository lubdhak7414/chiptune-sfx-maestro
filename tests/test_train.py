import torch

from chiptune_sfx.model import GPT, GPTConfig
from chiptune_sfx.sample import validate_tokenizer_for_model
from chiptune_sfx.train import get_batch


def test_get_batch_keeps_examples_separate_and_masks_padding():
    data = [(torch.tensor([10, 11, 12], dtype=torch.long), 0)]
    x, y = get_batch(data, block_size=5, batch_size=2, device="cpu", pad_token=0)

    assert x.tolist() == [[10, 11, 12, 0, 0], [10, 11, 12, 0, 0]]
    assert y.tolist() == [[11, 12, -1, -1, -1], [11, 12, -1, -1, -1]]


def test_get_batch_mask_prompt_blanks_targets_before_params_idx():
    data = [(torch.tensor([10, 11, 12, 13], dtype=torch.long), 2)]
    x, y = get_batch(
        data, block_size=5, batch_size=1, device="cpu", pad_token=0, mask_prompt=True
    )

    assert x.tolist() == [[10, 11, 12, 13, 0]]
    assert y.tolist() == [[-1, -1, 13, -1, -1]]


def test_validate_tokenizer_for_model_rejects_vocab_mismatch():
    class FakeTokenizer:
        def get_vocab_size(self):
            return 12

    model = GPT(GPTConfig(vocab_size=10, n_layer=1, n_head=1, n_embd=8, block_size=8))
    try:
        validate_tokenizer_for_model(model, FakeTokenizer())
    except ValueError as exc:
        assert "vocab mismatch" in str(exc)
    else:
        raise AssertionError("expected vocab mismatch")
