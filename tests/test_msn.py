import torch

from npu_clip.msn import CECLIPSideNetwork, ceclip_loss


def test_reported_parameter_count_and_shapes() -> None:
    model = CECLIPSideNetwork()
    # The paper rounds this value to 0.72 M trainable parameters.
    assert 710_000 <= model.trainable_parameter_count() <= 725_000

    image = torch.randn(2, 8, 60, 768)
    text = torch.randn(10, 8, 77, 512)
    eot = torch.full((10,), 76, dtype=torch.long)
    outputs = model(image, text, eot)
    assert outputs.image_embedding.shape == (2, 512)
    assert outputs.text_embedding.shape == (10, 512)

    logits = model.normalized_logits(
        outputs.image_embedding, outputs.text_embedding, 100.0
    )
    loss, parts = ceclip_loss(
        logits,
        torch.tensor([0, 1]),
        outputs.image_embedding,
        torch.randn(2, 512),
        outputs.text_embedding,
        torch.randn(10, 512),
    )
    assert loss.ndim == 0
    assert set(parts) == {
        "classification",
        "image_consistency",
        "text_consistency",
        "total",
    }


def test_low_rank_msn_has_live_input_dependent_gradients() -> None:
    torch.manual_seed(7)
    model = CECLIPSideNetwork(
        layer_count=3,
        visual_width=12,
        text_width=8,
        embedding_dim=6,
        shared_dim=4,
        rank=2,
    )
    visual = torch.randn(5, 3, 7, 12)
    loss = model.forward_image(visual).square().mean()
    loss.backward()

    for layer in model.layers:
        assert torch.count_nonzero(layer.visual_down.b.weight).item() > 0
        gradient = layer.visual_down.b.weight.grad
        assert gradient is not None
        assert torch.count_nonzero(gradient).item() > 0
