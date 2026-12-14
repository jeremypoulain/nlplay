import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nlplay.models.pytorch.classifiers.modern_encoder import ModernEncoderBlock, ModernEncoderClassifier
from nlplay.models.pytorch.layers.layers import GeGLU, ModernMultiHeadAttention, RotaryEmbedding


def test_rope_matches_half_split_definition():
    rope = RotaryEmbedding(4, theta=10000.0)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    rotated, _ = rope(x, x, torch.tensor([1]))
    expected = []
    for i in (0, 1):
        angle = 10000.0 ** (-i / 2)
        expected.append(x[0, i] * math.cos(angle) - x[0, i + 2] * math.sin(angle))
    for i in (0, 1):
        angle = 10000.0 ** (-i / 2)
        expected.append(x[0, i] * math.sin(angle) + x[0, i + 2] * math.cos(angle))
    torch.testing.assert_close(rotated[0], torch.tensor(expected), rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        RotaryEmbedding(5)


def test_rope_preserves_norms_and_only_relative_positions():
    torch.manual_seed(0)
    rope = RotaryEmbedding(16)
    q, k = torch.randn(2, 4, 7, 16), torch.randn(2, 4, 7, 16)
    positions = torch.arange(7).expand(2, 7)
    qr, kr = rope(q, k, positions)
    torch.testing.assert_close(qr.norm(dim=-1), q.norm(dim=-1))
    # shifting both arguments by the same amount leaves their inner products unchanged
    q2, k2 = rope(q, k, positions + 5)
    torch.testing.assert_close((qr * kr).sum(-1), (q2 * k2).sum(-1), rtol=1e-5, atol=1e-5)
    # position 0 is the identity
    q0, _ = rope(q, k, torch.zeros(2, 7, dtype=torch.long))
    torch.testing.assert_close(q0, q)


def test_attention_is_bias_free_by_default_and_validates_shapes():
    attn = ModernMultiHeadAttention(12, 3)
    assert all(proj.bias is None for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.out_proj))
    biased = ModernMultiHeadAttention(12, 3, bias=True)
    assert biased.q_proj.bias is not None and biased.out_proj.bias is not None
    with pytest.raises(ValueError):
        ModernMultiHeadAttention(10, 3)
    with pytest.raises(ValueError):
        ModernMultiHeadAttention(12, 3, local_window=-1)
    with pytest.raises(ValueError):
        ModernMultiHeadAttention(9, 3)  # head_dim 3 is odd, RoPE needs an even dimension


def test_attention_mask_pads_and_local_window():
    attn = ModernMultiHeadAttention(4, 1, local_window=1)
    mask = torch.tensor([[True, True, True, False]])
    additive = attn._attention_mask(mask, 4, torch.device("cpu"), torch.float32)
    allowed = additive == 0
    assert allowed.shape == (1, 1, 4, 4)
    assert allowed[0, 0, 0].tolist() == [True, True, False, False]
    assert allowed[0, 0, 1].tolist() == [True, True, True, False]
    assert allowed[0, 0, 2].tolist() == [False, True, True, False]  # key 3 is padding, key 0 is out of window
    global_attn = ModernMultiHeadAttention(4, 1)
    assert global_attn._attention_mask(None, 4, torch.device("cpu"), torch.float32) is None
    key_only = global_attn._attention_mask(mask, 4, torch.device("cpu"), torch.float32)
    assert key_only.shape == (1, 1, 1, 4) and (key_only == 0)[0, 0, 0].tolist() == [True, True, True, False]


def test_attention_ignores_padding_values_and_side():
    torch.manual_seed(0)
    attn = ModernMultiHeadAttention(16, 4, local_window=3).eval()
    x = torch.randn(2, 8, 16)
    mask = torch.ones(2, 8, dtype=torch.bool)
    mask[0, 5:] = False
    pad = torch.randn(2, 4, 16)
    with torch.no_grad():
        expected = attn(x, mask)
        post = attn(torch.cat([x, pad], 1), torch.cat([mask, torch.zeros(2, 4, dtype=torch.bool)], 1))
        torch.testing.assert_close(post[:, :8], expected)
        pre = attn(torch.cat([pad, x], 1), torch.cat([torch.zeros(2, 4, dtype=torch.bool), mask], 1))
        torch.testing.assert_close(pre[:, 4:], expected)


def test_local_attention_differs_from_global():
    torch.manual_seed(0)
    attn = ModernMultiHeadAttention(16, 4).eval()
    x = torch.randn(2, 12, 16)
    with torch.no_grad():
        global_out = attn(x)
        attn.local_window = 1
        local_out = attn(x)
    assert not torch.allclose(global_out, local_out)


def test_geglu_matches_its_definition():
    torch.manual_seed(0)
    ffn = GeGLU(12, hidden_size=20)
    x = torch.randn(2, 5, 12)
    w1, w3 = ffn.linear_in.weight.chunk(2)
    expected = (F.gelu(x @ w1.T) * (x @ w3.T)) @ ffn.linear_out.weight.T
    torch.testing.assert_close(ffn(x), expected)


def test_block_matches_its_definition():
    torch.manual_seed(0)
    block = ModernEncoderBlock(12, 3, ffn_type="geglu", ffn_size=20, dropout=0.0,
                               attention_type="local", local_window=2, rope_theta=5000.0).double()
    x = torch.randn(3, 7, 12, dtype=torch.double)
    mask = torch.ones(3, 7, dtype=torch.bool)
    mask[0, 5:] = False
    h = x + block.attn(block.norm_attn(x), mask)
    expected = h + block.ffn(block.norm_ffn(h))
    torch.testing.assert_close(block(x, mask), expected)
    assert block.attn.local_window == 2 and block.attn.rotary.theta == 5000.0
    global_block = ModernEncoderBlock(12, 3, attention_type="global", local_window=2)
    assert global_block.attn.local_window is None  # a global layer ignores the window


@pytest.mark.parametrize("attention_pattern", ["global", "alternating"])
@pytest.mark.parametrize("ffn_type", ["swiglu", "geglu"])
def test_classifier_ignores_padding_on_either_side(attention_pattern, ffn_type):
    torch.manual_seed(0)
    model = ModernEncoderClassifier(3, 50, 16, d_model=16, num_layers=4, num_heads=4,
                                    ffn_type=ffn_type, attention_pattern=attention_pattern,
                                    local_window=3, dropout=0.0).eval()
    x = torch.randint(1, 50, (4, 11))
    pad = torch.zeros(4, 6, dtype=torch.long)
    with torch.no_grad():
        expected = model(x)
        torch.testing.assert_close(model(torch.cat([x, pad], 1)), expected)
        torch.testing.assert_close(model(torch.cat([pad, x], 1)), expected)


def test_alternating_pattern_and_thetas():
    model = ModernEncoderClassifier(3, 50, 16, d_model=16, num_layers=7, num_heads=4,
                                    attention_pattern="alternating", global_every=3, local_window=128,
                                    rope_theta=160000.0, local_rope_theta=10000.0)
    pattern = [(b.attention_type, b.attn.local_window, b.attn.rotary.theta) for b in model.blocks]
    assert [p[0] for p in pattern] == ["local", "local", "global", "local", "local", "global", "local"]
    assert pattern[2][1:] == (None, 160000.0) and pattern[0][1:] == (128, 10000.0)

    global_model = ModernEncoderClassifier(3, 50, 16, d_model=16, num_layers=3, num_heads=4,
                                           attention_pattern="global")
    assert all(b.attention_type == "global" for b in global_model.blocks)


def test_local_block_requires_a_window_radius():
    with pytest.raises(ValueError, match="local_window"):
        ModernEncoderBlock(8, 2, attention_type="local")
    # 0 is a valid radius (attend to itself only), a global block ignores the radius
    assert ModernEncoderBlock(8, 2, attention_type="local", local_window=0).attn.local_window == 0
    assert ModernEncoderBlock(8, 2, attention_type="global").attn.local_window is None


def test_classifier_invalid_arguments():
    with pytest.raises(ValueError):
        ModernEncoderClassifier(3, 50, 16, attention_pattern="causal")
    with pytest.raises(ValueError):
        ModernEncoderClassifier(3, 50, 16, global_every=0)
    with pytest.raises(ValueError):
        ModernEncoderClassifier(3, 50, 16, ffn_type="relu")
    with pytest.raises(ValueError):
        ModernEncoderClassifier(3, 50, 16, d_model=15, num_heads=4)


@pytest.mark.parametrize("embedding_size", [8, 12])
def test_classifier_uses_every_parameter(embedding_size):
    torch.manual_seed(0)
    vecs = np.random.default_rng(0).standard_normal((30, embedding_size)).astype(np.float32)
    model = ModernEncoderClassifier(2, 30, embedding_size, d_model=12, num_layers=3, num_heads=3,
                                    attention_pattern="alternating", local_window=2, dropout=0.0,
                                    pretrained_vec=vecs)
    # the embedding is projected to d_model only when the sizes differ
    assert isinstance(model.input_projection, torch.nn.Identity) == (embedding_size == 12)
    assert model.embedding.weight[0].abs().sum() == 0
    torch.testing.assert_close(model.embedding.weight[1:].detach().numpy(), vecs[1:])
    x = torch.randint(1, 30, (3, 11))
    x[0, 8:] = 0
    model(x).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
