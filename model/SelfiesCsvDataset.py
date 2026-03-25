import torch
from torch.utils.data import Dataset
import pandas as pd
from pathlib import Path
from SelfiesTokenizer import SelfiesTokenizer

class SelfiesCsvDataset(Dataset):
    def __init__(self, csv_path: str | Path, tokenizer: SelfiesTokenizer, max_len: int):
        self.tokenizer = tokenizer
        self.max_len = max_len

        df = pd.read_csv(csv_path)
        if "selfies" not in df.columns:
            raise ValueError("CSV musi mieć kolumnę 'selfies'.")

        df["selfies"] = df["selfies"].astype(str)
        df = df[df["selfies"].str.len() > 0].reset_index(drop=True)
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        s = self.df.iloc[idx]["selfies"]
        ids = self.tokenizer.encode(s, max_len=self.max_len)
        attn = self.tokenizer.make_attention_mask(ids)

        ids = torch.tensor(ids, dtype=torch.long)
        attn = torch.tensor(attn, dtype=torch.long)

        return {
            "input_ids": ids,
            "attention_mask": attn,
            "labels": ids.clone(),
        }
