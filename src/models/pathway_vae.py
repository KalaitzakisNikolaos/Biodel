"""Pathway-VAE model skeleton.

Encoder: pathway scores -> latent distribution (mu, logvar)
Decoder: reconstruct pathway scores.
Includes utility for sampling latent and computing loss components.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Dict


def build_mlp(dims, dropout: float):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


@dataclass
class VAEConfig:
    input_dim: int
    latent_dim: int = 32
    hidden_dims: tuple = (512, 128)
    dropout: float = 0.1
    beta: float = 1.0


class PathwayVAE(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.cfg = cfg
        encoder_dims = (cfg.input_dim,) + cfg.hidden_dims
        self.encoder = build_mlp(encoder_dims, cfg.dropout)
        last_hidden = encoder_dims[-1]
        self.mu = nn.Linear(last_hidden, cfg.latent_dim)
        self.logvar = nn.Linear(last_hidden, cfg.latent_dim)

        decoder_dims = (cfg.latent_dim,) + tuple(reversed(cfg.hidden_dims)) + (cfg.input_dim,)
        self.decoder = build_mlp(decoder_dims, cfg.dropout)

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
        return recon, mu, logvar, z

    def loss_function(self, recon_x, x, mu, logvar) -> Dict[str, torch.Tensor]:
        # Reconstruction loss (MSE for now)
        recon_loss = nn.functional.mse_loss(recon_x, x, reduction="mean")
        # KL divergence
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        loss = recon_loss + self.cfg.beta * kld
        return {"loss": loss, "recon": recon_loss, "kld": kld}
