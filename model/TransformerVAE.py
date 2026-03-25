import math
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return x

class TransformerVAE(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 1024,
        latent_dim: int = 128,
        max_len: int = 96,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.max_len = max_len

        # --- embeddings ---
        self.token_embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_id
        )
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len)

        # --- encoder (TransformerEncoder) ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers
        )

        # --- mapowanie na przestrzeń latentną ---
        self.fc_mu = nn.Linear(d_model, latent_dim)
        self.fc_logvar = nn.Linear(d_model, latent_dim)

        # --- decoder (TransformerDecoder) ---
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers
        )

        # z -> wektor pamięci dla dekodera
        self.latent_to_memory = nn.Linear(latent_dim, d_model)

        # wyjście: logits dla każdego tokenu
        self.output_layer = nn.Linear(d_model, vocab_size)

    # --- część VAE: reparametryzacja ---
    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    # --- ENCODER: x -> z, mu, logvar ---
    def encode(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (batch, seq_len) - token IDs (z BOS/EOS i paddingiem)
        """
        # maska paddingu: True tam, gdzie jest pad
        src_key_padding_mask = (x == self.pad_id)  # (B, L)

        # embedding + pozycje
        x_emb = self.token_embedding(x) * math.sqrt(self.d_model)  # (B, L, E)
        x_emb = self.pos_encoding(x_emb)                          # (B, L, E)

        memory = self.encoder(
            x_emb,
            src_key_padding_mask=src_key_padding_mask,
        )  # (L, B, E)

        # bierzemy reprezentację pierwszego tokenu (np. <bos>)
        h = memory[:, 0, :]  # (B, E)

        mu = self.fc_mu(h)         # (B, latent_dim)
        logvar = self.fc_logvar(h) # (B, latent_dim)
        z = self.reparameterize(mu, logvar)

        return z, mu, logvar

    # --- DECODER: (z, x_in) -> logits ---
    def decode(self, z: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        B, L_in = x_in.shape

        # embedding + pozycje: (B, L_in, E)
        tgt_emb = self.token_embedding(x_in) * math.sqrt(self.d_model)
        tgt_emb = self.pos_encoding(tgt_emb)

        # maska autoregresyjna – bool (True = NIE wolno patrzeć)
        tgt_mask = torch.triu(
            torch.ones(L_in, L_in, dtype=torch.bool, device=x_in.device),
            diagonal=1,
        )
        # maska paddingu – też bool
        tgt_key_padding_mask = (x_in == self.pad_id)  # (B, L_in)

        # "pamięć" z latent vectora – sekwencja długości 1: (B, 1, E)
        mem = self.latent_to_memory(z).unsqueeze(1)

        out = self.decoder(
            tgt=tgt_emb,                  # (B, L_in, E)
            memory=mem,                   # (B, 1, E)
            tgt_mask=tgt_mask,            # (L_in, L_in) bool
            tgt_key_padding_mask=tgt_key_padding_mask,
        )  # => (B, L_in, E)

        logits = self.output_layer(out)   # (B, L_in, V)
        return logits

    # --- pełny forward dla treningu ---
    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (batch, seq_len) - pełna sekwencja z BOS i EOS.
        Zwraca:
            logits: (B, L-1, vocab)
            mu: (B, latent_dim)
            logvar: (B, latent_dim)
            y: (B, L-1) - target (x przesunięte o 1)
        """
        # x_in: wszystko oprócz ostatniego tokenu
        # y: wszystko oprócz pierwszego tokenu
        x_in = x[:, :-1].contiguous()
        y = x[:, 1:].contiguous()

        z, mu, logvar = self.encode(x)
        logits = self.decode(z, x_in)

        return logits, mu, logvar, y

