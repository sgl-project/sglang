from collections.abc import Callable


def _build_byte_decoder() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord(chr(0xA1)), ord(chr(0xAC)) + 1))
        + list(range(ord(chr(0xAE)), ord(chr(0xFF)) + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(c) for c in cs]
    return dict(zip(cs, bs))


_BYTE_DECODER = _build_byte_decoder()


def get_token_byte_decoder(tokenizer) -> Callable[[int], bytes] | None:
    from sglang.srt.tokenizer.tiktoken_tokenizer import TiktokenTokenizer

    if type(tokenizer) is TiktokenTokenizer:
        if tokenizer.decode == TiktokenTokenizer.decode.__get__(tokenizer):
            return tokenizer.tokenizer.decode_single_token_bytes
        return None

    from tokenizers import Tokenizer, decoders
    from transformers import PreTrainedTokenizerFast

    if (
        not isinstance(tokenizer, PreTrainedTokenizerFast)
        or tokenizer.decode != PreTrainedTokenizerFast.decode.__get__(tokenizer)
        or tokenizer._decode != PreTrainedTokenizerFast._decode.__get__(tokenizer)
        or tokenizer.clean_up_tokenization_spaces
    ):
        return None
    backend = tokenizer._tokenizer
    if (
        type(backend) is not Tokenizer
        or type(backend.decoder) is not decoders.ByteLevel
        or backend.decode != Tokenizer.decode.__get__(backend)
        or backend.id_to_token != Tokenizer.id_to_token.__get__(backend)
    ):
        return None

    def token_bytes(token_id: int) -> bytes:
        piece = backend.id_to_token(token_id) or ""
        try:
            return bytes(map(_BYTE_DECODER.__getitem__, piece))
        except KeyError:
            # ByteLevel emits the entire piece verbatim if any character is unmapped.
            return piece.encode()

    return token_bytes
