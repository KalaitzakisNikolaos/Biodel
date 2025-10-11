from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import torch
import torch.nn as nn


def build_mlp(dims, dropout: float):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


@dataclass
class CVAEConfig:
    input_dim: int
    n_classes: int
    latent_dim: int = 32
    hidden_dims: tuple = (512, 128)
    dropout: float = 0.1
    beta: float = 1.0  # KL weight
    cls_weight: float = 1.0  # classification weight


class ConditionalVAE(nn.Module):
    def __init__(self, cfg: CVAEConfig):
        super().__init__()
        self.cfg = cfg

        encoder_dims = (cfg.input_dim,) + cfg.hidden_dims
        self.encoder = build_mlp(encoder_dims, cfg.dropout)
        last_hidden = encoder_dims[-1]
        self.mu = nn.Linear(last_hidden, cfg.latent_dim)
        self.logvar = nn.Linear(last_hidden, cfg.latent_dim)

        decoder_dims = (cfg.latent_dim,) + tuple(reversed(cfg.hidden_dims)) + (cfg.input_dim,)
        self.decoder = build_mlp(decoder_dims, cfg.dropout)

        self.classifier = nn.Sequential(
            nn.Linear(cfg.latent_dim, max(64, cfg.n_classes * 8)),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(max(64, cfg.n_classes * 8), cfg.n_classes),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        logits = self.classifier(z)
        return recon, mu, logvar, z, logits

    def loss_function(self, recon_x, x, mu, logvar, logits, y) -> Dict[str, torch.Tensor]:
        recon_loss = nn.functional.mse_loss(recon_x, x, reduction="mean")
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        ce = nn.functional.cross_entropy(logits, y)
        loss = recon_loss + self.cfg.beta * kld + self.cfg.cls_weight * ce
        return {"loss": loss, "recon": recon_loss, "kld": kld, "ce": ce}
