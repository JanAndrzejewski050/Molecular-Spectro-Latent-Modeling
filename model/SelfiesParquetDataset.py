import torch
from torch.utils.data import Dataset
import pandas as pd
from pathlib import Path
from SelfiesTokenizer import SelfiesTokenizer


class SelfiesParquetDataset(Dataset):
    def __init__(self, parquet_dir: str | Path, tokenizer: SelfiesTokenizer, max_len: int):
        self.tokenizer = tokenizer
        self.max_len = max_len

        parquet_dir = Path(parquet_dir)
        dfs = []
        for p in parquet_dir.glob("*.parquet"):
            df = pd.read_parquet(p, columns=["selfies"])
            dfs.append(df)
        self.df = pd.concat(dfs, ignore_index=True)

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
