from typing import List
from misaki import en

g2p = en.G2P(trf=False, british=False, fallback=None) # no transformer, American English

def misaki(normalized_input_text: str) -> List[str]:
    phonemes, tokens = g2p(normalized_input_text)
    print(normalized_input_text)
    print(phonemes)
    return list(phonemes.strip())

if __name__ == "__main__":
    print(misaki("hello world"))
