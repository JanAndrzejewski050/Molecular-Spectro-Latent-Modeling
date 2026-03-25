from pathlib import Path
import json

import pandas as pd
import selfies as sf
from tqdm import tqdm


DATA_DIR = Path("data/multimodal_spectroscopic_dataset_light")
SELFIES_COL = "selfies"
VOCAB_PATH = Path("selfies_vocab.json")


def load_all_selfies(data_dir: Path, selfies_col: str = "selfies", limit_files: int | None = None):
    """Wczytuje wszystkie (lub część) SELFIES z parquetów."""
    selfies_list: list[str] = []

    files = sorted(data_dir.glob("*.parquet"))
    if limit_files is not None:
        files = files[:limit_files]

    for path in tqdm(files, desc="Wczytuję SELFIES do budowy alfabetu"):
        df = pd.read_parquet(path, columns=[selfies_col])
        selfies_list.extend(df[selfies_col].dropna().astype(str).tolist())

    return selfies_list


def main():
    selfies_list = load_all_selfies(DATA_DIR, SELFIES_COL)

    # Alfabet SELFIES z datasetu
    alphabet = sf.get_alphabet_from_selfies(selfies_list)
    alphabet = sorted(list(alphabet))

    # Dodajemy padding [nop], jeśli go nie ma
    PAD = "[nop]"
    if PAD not in alphabet:
        alphabet.append(PAD)

    # Tokeny specjalne (nie są symbolami SELFIES, więc trzymamy je osobno)
    BOS = "<bos>"
    EOS = "<eos>"
    UNK = "<unk>"

    # Kolejność w słowniku: PAD, BOS, EOS, UNK, potem reszta symboli
    # Uwaga: PAD chcemy mieć na indeksie 0
    # alphabet bez PAD (bo PAD chcemy na 0, reszta sortowana dalej):
    base_alphabet = [tok for tok in alphabet if tok != PAD]
    base_alphabet = sorted(base_alphabet)

    itos = [PAD, BOS, EOS, UNK] + base_alphabet
    stoi = {tok: i for i, tok in enumerate(itos)}

    # Zapis słownika
    vocab = {
        "itos": itos,
        "stoi": stoi,
        "pad_token": PAD,
        "bos_token": BOS,
        "eos_token": EOS,
        "unk_token": UNK,
    }

    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)

    # Liczymy maksymalną długość sekwencji w symbolach
    max_len_symbols = max(sf.len_selfies(s) for s in selfies_list)
    print("Zbudowano słownik SELFIES.")
    print("Liczba tokenów w słowniku:", len(itos))
    print("Maks. długość SELFIES (symbole):", max_len_symbols)


if __name__ == "__main__":
    main()
