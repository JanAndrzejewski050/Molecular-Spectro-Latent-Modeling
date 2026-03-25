import json
from pathlib import Path
from typing import List, Tuple

import selfies as sf

class SelfiesTokenizer:
    def __init__(self, vocab_path: str | Path):
        vocab_path = Path(vocab_path)
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)

        self.itos: List[str] = vocab["itos"]
        self.stoi: dict[str, int] = vocab["stoi"]

        self.pad_token = vocab["pad_token"]
        self.bos_token = vocab["bos_token"]
        self.eos_token = vocab["eos_token"]
        self.unk_token = vocab["unk_token"]

        self.pad_id = self.stoi[self.pad_token]
        self.bos_id = self.stoi[self.bos_token]
        self.eos_id = self.stoi[self.eos_token]
        self.unk_id = self.stoi[self.unk_token]

    def tokenize(self, selfies_str: str) -> List[str]:
        """SELFIES string -> lista symboli SELFIES."""
        if selfies_str is None:
            return []
        selfies_str = str(selfies_str).strip()
        if selfies_str == "":
            return []
        return list(sf.split_selfies(selfies_str))

    def encode(
        self,
        selfies_str: str,
        max_len: int | None = None,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> List[int]:
        """SELFIES -> lista ID-ków, opcjonalnie z BOS/EOS i paddingiem do max_len."""
        tokens = self.tokenize(selfies_str)

        if add_bos:
            tokens = [self.bos_token] + tokens
        if add_eos:
            tokens = tokens + [self.eos_token]

        ids = [self.stoi.get(tok, self.unk_id) for tok in tokens]

        if max_len is not None:
            if len(ids) > max_len:
                # twardy cutoff
                ids = ids[:max_len]
            else:
                # padding [nop] do max_len
                ids = ids + [self.pad_id] * (max_len - len(ids))

        return ids

    def decode(
        self,
        ids: List[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Lista ID-ków -> SELFIES string."""
        tokens = []
        for i in ids:
            tok = self.itos[i]
            if skip_special_tokens and tok in {
                self.pad_token,
                self.bos_token,
                self.eos_token,
                self.unk_token,
            }:
                continue
            tokens.append(tok)
        return "".join(tokens)

    def make_attention_mask(self, ids: List[int]) -> List[int]:
        """Maska: 1 dla tokenów 'prawdziwych', 0 dla paddingu."""
        return [0 if i == self.pad_id else 1 for i in ids]