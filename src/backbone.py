from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class ImageCloudFeatures:
    """Frozen cloud output consumed by the image side network."""

    layers: Tensor  # [batch, side_layers, retained_tokens, visual_width]
    original_embedding: Tensor  # [batch, embedding_dim]
    retained_indices: Tensor  # [batch, retained_tokens], class token included


@dataclass(frozen=True)
class TextCloudFeatures:
    """Frozen cloud output consumed by the text side network."""

    layers: Tensor  # [classes, side_layers, context_length, text_width]
    original_embedding: Tensor  # [classes, embedding_dim]
    eot_indices: Tensor  # [classes]


class FrozenCLIPBackbone(nn.Module):
    """Feature-only OpenCLIP wrapper implementing CE-CLIP's cloud partition.

    The pretrained model is always frozen. The final visual self-attention map
    drives Semantic Token Reduction (STR); the same retained token indices are
    then applied to every transmitted visual layer.
    """

    def __init__(
        self,
        model_name: str,
        pretrained: str | Path,
        *,
        side_start_layer: int = 5,
        side_end_layer: int = 12,
        keep_ratio: float = 0.30,
        force_quick_gelu: bool = True,
    ) -> None:
        super().__init__()
        try:
            import open_clip
        except ImportError as exc:  # pragma: no cover - environment guard
            raise RuntimeError("open_clip_torch is required") from exc

        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError("keep_ratio must be in (0, 1]")
        if side_start_layer < 1 or side_end_layer < side_start_layer:
            raise ValueError("invalid side layer range")

        self.model_name = model_name
        self.side_start_layer = side_start_layer
        self.side_end_layer = side_end_layer
        self.keep_ratio = keep_ratio
        self.model = open_clip.create_model(
            model_name,
            pretrained=str(pretrained),
            force_quick_gelu=force_quick_gelu,
            weights_only=False,
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.eval()

        visual_blocks = self.model.visual.transformer.resblocks
        text_blocks = self.model.transformer.resblocks
        if side_end_layer > len(visual_blocks) or side_end_layer > len(text_blocks):
            raise ValueError("side layer range exceeds backbone depth")

    @property
    def visual_projection(self) -> Tensor:
        return self.model.visual.proj.detach()

    @property
    def text_projection(self) -> Tensor:
        return self.model.text_projection.detach()

    @property
    def visual_norm(self) -> tuple[Tensor, Tensor]:
        norm = self.model.visual.ln_post
        return norm.weight.detach(), norm.bias.detach()

    @property
    def text_norm(self) -> tuple[Tensor, Tensor]:
        norm = self.model.ln_final
        return norm.weight.detach(), norm.bias.detach()

    @property
    def logit_scale(self) -> Tensor:
        return self.model.logit_scale.detach().exp()

    def tokenize(self, texts: Sequence[str]) -> Tensor:
        return self.tokenizer(list(texts))

    @staticmethod
    def _compute_attention_weights(attn_module: nn.Module, x: Tensor) -> Tensor:
        """Compute softmax attention weights from Q/K projections.

        Replaces the removed ``need_weights=True`` path in newer PyTorch.
        Returns per-head weights: ``[B, num_heads, seq_len, seq_len]``.
        """
        embed_dim = attn_module.in_proj_weight.shape[1]
        num_heads = attn_module.num_heads
        head_dim = embed_dim // num_heads
        scale = head_dim ** -0.5
        B, N, _ = x.shape

        q = F.linear(
            x,
            attn_module.in_proj_weight[:embed_dim],
            attn_module.in_proj_bias[:embed_dim]
            if attn_module.in_proj_bias is not None
            else None,
        )
        k = F.linear(
            x,
            attn_module.in_proj_weight[embed_dim : 2 * embed_dim],
            attn_module.in_proj_bias[embed_dim : 2 * embed_dim]
            if attn_module.in_proj_bias is not None
            else None,
        )

        ln_q = getattr(attn_module, "ln_q", None)
        ln_k = getattr(attn_module, "ln_k", None)
        if ln_q is not None:
            q = ln_q(q)
        if ln_k is not None:
            k = ln_k(k)

        q = q.reshape(B, N, num_heads, head_dim).transpose(1, 2)
        k = k.reshape(B, N, num_heads, head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * scale
        return attn.softmax(dim=-1)

    def train(self, mode: bool = True) -> "FrozenCLIPBackbone":
        # The cloud backbone is frozen even while the edge network trains.
        super().train(False)
        self.model.eval()
        return self

    @torch.no_grad()
    def extract_image(self, images: Tensor) -> ImageCloudFeatures:
        visual = self.model.visual
        x = visual._embeds(images)
        selected_layers: list[Tensor] = []
        final_attention: Tensor | None = None

        for layer_number, block in enumerate(visual.transformer.resblocks, start=1):
            if layer_number == len(visual.transformer.resblocks):
                # PyTorch 2.13+ removed need_weights from MultiheadAttention,
                # so compute the attention matrix manually from Q/K projections.
                normalized = block.ln_1(x)
                final_attention = self._compute_attention_weights(
                    block.attn, normalized
                )
            x = block(x)

            if self.side_start_layer <= layer_number <= self.side_end_layer:
                selected_layers.append(x)

        if final_attention is None:
            raise RuntimeError("failed to capture final visual attention")

        indices = self._semantic_token_indices(final_attention, x.shape[1])
        reduced = torch.stack(
            [self._gather_tokens(layer, indices) for layer in selected_layers], dim=1
        )
        pooled = visual.ln_post(x[:, 0])
        original = pooled @ visual.proj
        return ImageCloudFeatures(reduced, original, indices)

    @torch.no_grad()
    def extract_text(self, tokens: Tensor) -> TextCloudFeatures:
        model = self.model
        cast_dtype = model.transformer.get_cast_dtype()
        x = model.token_embedding(tokens).to(cast_dtype)
        x = x + model.positional_embedding.to(cast_dtype)
        selected_layers: list[Tensor] = []

        for layer_number, block in enumerate(model.transformer.resblocks, start=1):
            x = block(x, attn_mask=model.attn_mask)
            if self.side_start_layer <= layer_number <= self.side_end_layer:
                selected_layers.append(x)

        normalized = model.ln_final(x)
        eot_indices = tokens.argmax(dim=-1)
        pooled = normalized[
            torch.arange(normalized.shape[0], device=normalized.device), eot_indices
        ]
        original = pooled @ model.text_projection
        return TextCloudFeatures(
            torch.stack(selected_layers, dim=1), original, eot_indices
        )

    def _semantic_token_indices(self, attention: Tensor, token_count: int) -> Tensor:
        # PyTorch MHA returns [B, heads, query_tokens, key_tokens]. Average
        # across heads and query positions exactly as described by CE-CLIP.
        if attention.ndim != 4:
            raise ValueError(f"unexpected attention shape: {tuple(attention.shape)}")
        scores = attention.mean(dim=1).mean(dim=1)
        patch_scores = scores[:, 1:]
        keep_patches = max(1, int(torch.ceil(torch.tensor(
            self.keep_ratio * patch_scores.shape[1]
        )).item()))
        patch_indices = patch_scores.topk(keep_patches, dim=-1).indices + 1
        # Stable spatial order is retained after ranking.
        patch_indices = patch_indices.sort(dim=-1).values
        class_index = torch.zeros(
            (attention.shape[0], 1), dtype=torch.long, device=attention.device
        )
        indices = torch.cat((class_index, patch_indices), dim=1)
        if indices.shape[1] > token_count:
            raise RuntimeError("STR selected more tokens than available")
        return indices

    @staticmethod
    def _gather_tokens(features: Tensor, indices: Tensor) -> Tensor:
        gather_index = indices.unsqueeze(-1).expand(-1, -1, features.shape[-1])
        return features.gather(dim=1, index=gather_index)
