from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LowRankLinear(nn.Module):
    """Linear layer W = B @ A with an output bias."""

    def __init__(self, in_features: int, out_features: int, rank: int) -> None:
        super().__init__()
        self.a = nn.Linear(in_features, rank, bias=False)
        self.b = nn.Linear(rank, out_features, bias=True)
        nn.init.kaiming_uniform_(self.a.weight, a=5**0.5)
        # Keep both factors non-zero so the input-dependent path remains
        # trainable from the first update. The residual fusion keeps its
        # initial contribution small.
        nn.init.kaiming_uniform_(self.b.weight, a=5**0.5)
        nn.init.zeros_(self.b.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.b(self.a(x))


class MSNLayer(nn.Module):
    """One partially shared multimodal side-network layer."""

    def __init__(
        self,
        visual_width: int,
        text_width: int,
        shared_dim: int,
        rank: int,
    ) -> None:
        super().__init__()
        self.visual_down = LowRankLinear(visual_width, shared_dim, rank)
        self.visual_up = LowRankLinear(shared_dim, visual_width, rank)
        self.text_down = LowRankLinear(text_width, shared_dim, rank)
        self.text_up = LowRankLinear(shared_dim, text_width, rank)
        self.shared = nn.Linear(shared_dim, shared_dim)

    def visual(self, x: Tensor) -> Tensor:
        return self.visual_up(F.relu(self.shared(F.relu(self.visual_down(x)))))

    def text(self, x: Tensor) -> Tensor:
        return self.text_up(F.relu(self.shared(F.relu(self.text_down(x)))))


@dataclass(frozen=True)
class SideOutputs:
    image_embedding: Tensor
    text_embedding: Tensor


class CECLIPSideNetwork(nn.Module):
    """Edge-side CE-CLIP MSN-LR with trainable CLIP projection matrices.

    The cloud transmits one feature tensor per side layer. The first tensor
    initializes the receiver, and subsequent tensors provide residual bases.
    """

    def __init__(
        self,
        *,
        layer_count: int = 8,
        visual_width: int = 768,
        text_width: int = 512,
        embedding_dim: int = 512,
        shared_dim: int = 32,
        rank: int = 2,
        residual_alpha: float = 0.01,
        visual_projection: Tensor | None = None,
        text_projection: Tensor | None = None,
        visual_norm: tuple[Tensor, Tensor] | None = None,
        text_norm: tuple[Tensor, Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.layer_count = layer_count
        self.visual_width = visual_width
        self.text_width = text_width
        self.embedding_dim = embedding_dim
        self.residual_alpha = residual_alpha
        self.layers = nn.ModuleList(
            MSNLayer(visual_width, text_width, shared_dim, rank)
            for _ in range(layer_count)
        )
        self.visual_projection = nn.Parameter(
            torch.empty(visual_width, embedding_dim)
        )
        self.text_projection = nn.Parameter(torch.empty(text_width, embedding_dim))
        self.register_buffer("visual_norm_weight", torch.ones(visual_width))
        self.register_buffer("visual_norm_bias", torch.zeros(visual_width))
        self.register_buffer("text_norm_weight", torch.ones(text_width))
        self.register_buffer("text_norm_bias", torch.zeros(text_width))
        self.reset_projections(visual_projection, text_projection)
        self.reset_norms(visual_norm, text_norm)

    def reset_projections(
        self,
        visual_projection: Tensor | None,
        text_projection: Tensor | None,
    ) -> None:
        with torch.no_grad():
            if visual_projection is None:
                nn.init.normal_(self.visual_projection, std=self.visual_width**-0.5)
            else:
                self.visual_projection.copy_(visual_projection)
            if text_projection is None:
                nn.init.normal_(self.text_projection, std=self.text_width**-0.5)
            else:
                self.text_projection.copy_(text_projection)

    def reset_norms(
        self,
        visual_norm: tuple[Tensor, Tensor] | None,
        text_norm: tuple[Tensor, Tensor] | None,
    ) -> None:
        with torch.no_grad():
            if visual_norm is not None:
                self.visual_norm_weight.copy_(visual_norm[0])
                self.visual_norm_bias.copy_(visual_norm[1])
            if text_norm is not None:
                self.text_norm_weight.copy_(text_norm[0])
                self.text_norm_bias.copy_(text_norm[1])

    def forward_image(self, cloud_layers: Tensor) -> Tensor:
        self._validate_layers(cloud_layers, self.visual_width, "image")
        adapted = cloud_layers[:, 0]
        for index, layer in enumerate(self.layers):
            residual_base = cloud_layers[:, index]
            adapted = residual_base + self.residual_alpha * layer.visual(adapted)
        # Mean-pool the adapted tokens before normalization and projection.
        pooled = F.layer_norm(
            adapted.mean(dim=1),
            (self.visual_width,),
            self.visual_norm_weight,
            self.visual_norm_bias,
        )
        return pooled @ self.visual_projection

    def forward_text(self, cloud_layers: Tensor, eot_indices: Tensor) -> Tensor:
        self._validate_layers(cloud_layers, self.text_width, "text")
        adapted = cloud_layers[:, 0]
        for index, layer in enumerate(self.layers):
            residual_base = cloud_layers[:, index]
            adapted = residual_base + self.residual_alpha * layer.text(adapted)
        pooled = adapted[
            torch.arange(adapted.shape[0], device=adapted.device), eot_indices
        ]
        pooled = F.layer_norm(
            pooled,
            (self.text_width,),
            self.text_norm_weight,
            self.text_norm_bias,
        )
        return pooled @ self.text_projection

    def forward(
        self,
        image_layers: Tensor,
        text_layers: Tensor,
        eot_indices: Tensor,
    ) -> SideOutputs:
        return SideOutputs(
            self.forward_image(image_layers),
            self.forward_text(text_layers, eot_indices),
        )

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def normalized_logits(
        self,
        image_embedding: Tensor,
        text_embedding: Tensor,
        logit_scale: Tensor | float,
    ) -> Tensor:
        image_embedding = F.normalize(image_embedding, dim=-1)
        text_embedding = F.normalize(text_embedding, dim=-1)
        return logit_scale * image_embedding @ text_embedding.t()

    def _validate_layers(self, x: Tensor, width: int, name: str) -> None:
        if x.ndim != 4:
            raise ValueError(f"{name} layers must be [B,L,T,D]")
        if x.shape[1] != self.layer_count or x.shape[-1] != width:
            raise ValueError(
                f"unexpected {name} shape {tuple(x.shape)}; expected L={self.layer_count}, D={width}"
            )


def ceclip_loss(
    logits: Tensor,
    labels: Tensor,
    side_image: Tensor,
    cloud_image: Tensor,
    side_text: Tensor,
    cloud_text: Tensor,
    consistency_lambda: float = 8.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    classification = F.cross_entropy(logits, labels)
    image_consistency = (1.0 - F.cosine_similarity(side_image, cloud_image)).mean()
    # Text consistency is computed over the training samples,
    # therefore class embeddings are gathered with the batch labels (classes
    # appearing more than once in a minibatch contribute more than once).
    batch_side_text = side_text[labels]
    batch_cloud_text = cloud_text[labels]
    text_consistency = (
        1.0 - F.cosine_similarity(batch_side_text, batch_cloud_text)
    ).mean()
    consistency = image_consistency + text_consistency
    total = classification + consistency_lambda * consistency
    return total, {
        "classification": classification.detach(),
        "image_consistency": image_consistency.detach(),
        "text_consistency": text_consistency.detach(),
        "total": total.detach(),
    }
