"""BPE tokenizer trained on the LM corpus.

We use HuggingFace tokenizers (BPE) to keep the toolchain simple. The tokenizer
also exposes encode_word(word) so the concept-pair loader can pre-filter pairs
that fragment into too many subword pieces.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import ByteLevel as ByteLevelProcessor
from tokenizers.trainers import BpeTrainer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def train_bpe(corpus_files: Iterable[str], vocab_size: int, save_path: str) -> Tokenizer:
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    tok.post_processor = ByteLevelProcessor(trim_offsets=True)
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        show_progress=True,
    )
    tok.train(files=list(corpus_files), trainer=trainer)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    tok.save(save_path)
    return tok


def load_bpe(save_path: str) -> Tokenizer:
    return Tokenizer.from_file(save_path)


def encode_word(tok: Tokenizer, word: str, add_prefix_space: bool = True) -> List[int]:
    """Encode a single word. We optionally prefix a space because most words
    inside a sentence will be preceded by whitespace under byte-level BPE.
    """
    text = (" " + word) if add_prefix_space else word
    return tok.encode(text).ids


def encode_text(tok: Tokenizer, text: str) -> List[int]:
    return tok.encode(text).ids


def vocab_size(tok: Tokenizer) -> int:
    return tok.get_vocab_size()
