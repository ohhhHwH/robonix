"""EN→ZH translator via quantized NLLB-200 ONNX (CPU, no torch).

Scene summaries are written in English by the VLM (``summary_en``) while
retrieval queries arrive in Chinese, so a same-language scene embedding
matches better than a cross-lingual one. This translates the English summary
to Chinese before ``BgeEmbedder`` encodes it.

Uses ``Xenova/nllb-200-distilled-600M`` — a 600M-parameter multilingual
machine-translation model exported to quantized ONNX — instead of the earlier
``opus-mt-en-zh`` (74M params, 2019) whose output was garbage on the short
object labels this service actually translates. Reuses the two runtimes
already in the service — ``onnxruntime`` (the same one ``BgeEmbedder`` drives)
plus ``sentencepiece`` for the tokenizer. No torch or transformers dependency.
When any of it is missing the translator degrades to returning the input
unchanged, so the service still boots with English scene embeddings (the
pre-translator behaviour).

Future work: for the few labels this small model still mangles (e.g. the
"potted" subword in "potted_plant"), a fallback could route through a cloud
translation API or an LLM — the service already carries ``MEM_VLM_*``
credentials — instead of emitting ``<unk>``.
"""

from __future__ import annotations

import json
import logging
import re
from typing import List, Optional

import numpy as np

log = logging.getLogger("scribe_mem")

# CJK ideographs — a summary already written in Chinese needs no EN→ZH pass, and
# feeding Chinese into the English source encoder mangles it (e.g. "地球仪" → " ⁇").
_CJK = re.compile(r"[一-鿿]")

# NLLB special/language token ids. These come from the merged tokenizer.json
# (NOT the raw sentencepiece ids, which are offset by the inserted <s>/<pad>/<unk>
# at positions 0/1/3 — the model consumes the tokenizer.json numbering).
_SRC_LANG_ID = 256047   # "eng_Latn"  — prepended to the encoder input
_TGT_LANG_ID = 256200   # "zho_Hans"  — forced first decoder token
_EOS = 2                # "</s>"
_UNK = 3                # "<unk>"

_REPO = "Xenova/nllb-200-distilled-600M"


def _download(repo: str, filename: str) -> str:
    """Fetch one model file, offline cache first (mirrors BgeEmbedder)."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo, filename, local_files_only=True)
    except Exception:
        return hf_hub_download(repo, filename)


class Translator:
    """English→Chinese text translator; a no-op pass-through when unloaded."""

    def __init__(self, *, max_length: int = 128, repetition_penalty: float = 1.0):
        self._max_length = max_length
        self._repetition_penalty = repetition_penalty
        self._loaded = False
        self._enc: Optional[object] = None
        self._dec: Optional[object] = None
        self._dec_wp: Optional[object] = None
        self._spm = None
        self._vocab = None
        self._inv = None
        self._try_load()

    def _try_load(self) -> None:
        try:
            from .onnx_compat import configure_onnxruntime
            import sentencepiece as spm
            import onnxruntime as ort

            configure_onnxruntime()
            self._spm = spm.SentencePieceProcessor(
                model_file=_download(_REPO, "sentencepiece.bpe.model"))
            with open(_download(_REPO, "tokenizer.json"), encoding="utf-8") as f:
                self._vocab = json.load(f)["model"]["vocab"]
            self._inv = {v: k for k, v in self._vocab.items()}
            self._enc = ort.InferenceSession(
                _download(_REPO, "onnx/encoder_model_quantized.onnx"))
            self._dec = ort.InferenceSession(
                _download(_REPO, "onnx/decoder_model_quantized.onnx"))
            self._dec_wp = ort.InferenceSession(
                _download(_REPO, "onnx/decoder_with_past_model_quantized.onnx"))
            self._loaded = True
            log.info("Translator: loaded nllb-200-distilled-600M ONNX (en→zh)")
        except Exception as e:  # noqa: BLE001 — any load failure → no-op
            log.warning(
                "Translator: unavailable (%s); scene embedding stays English", e)
            self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def translate(self, text: str) -> str:
        if not self._loaded or not text or not text.strip():
            return text
        if _CJK.search(text):
            return text  # already Chinese — skip EN→ZH
        try:
            return self._translate(text)
        except Exception as e:  # noqa: BLE001 — runtime failure → input unchanged
            log.warning("Translator: translate failed (%s); returning input", e)
            return text

    def _tokenize(self, text: str) -> List[int]:
        # Underscores in detection class names ("potted_plant") are word
        # separators, not part of the token; the model reads them as such.
        text = text.replace("_", " ")
        return [_SRC_LANG_ID] + [self._vocab.get(p, _UNK)
                                 for p in self._spm.encode_as_pieces(text)] + [_EOS]

    def _detokenize(self, ids: List[int]) -> str:
        # ``<unk>`` (id 3) decodes to a U+FFFD glyph (" ⁇") and carries no
        # meaning — the model emits it when a source subword has no target
        # translation (e.g. "potted_plant" → " ⁇ 子植物"). Drop it so the
        # output stays clean. Future API/LLM translation would render such
        # subwords properly instead of leaving an unk.
        pieces = [self._inv.get(i, "") for i in ids if i != _UNK]
        return self._spm.decode_pieces(pieces)

    def _translate(self, text: str) -> str:
        ids = self._tokenize(text)
        mask = np.ones((1, len(ids)), dtype=np.int64)
        hidden = self._enc.run(None, {"input_ids": np.array([ids], dtype=np.int64),
                                      "attention_mask": mask})[0]

        # NLLB (m2m_100 architecture) starts the decoder from </s>
        # (decoder_start_token_id), then forces the target-language token as the
        # first generated token. Starting straight from zho_Hans instead skips
        # that step and yields degenerate output ("的").
        out = self._dec.run(None, {
            "input_ids": np.array([[_EOS]], dtype=np.int64),
            "encoder_hidden_states": hidden,
            "encoder_attention_mask": mask,
        })
        present = {o.name.replace("present.", "past_key_values."): v
                   for o, v in zip(self._dec.get_outputs()[1:], out[1:])}

        o2 = self._dec_wp.run(None, {
            "input_ids": np.array([[_TGT_LANG_ID]], dtype=np.int64),
            "encoder_attention_mask": mask,
            **present,
        })
        logits = o2[0][0, -1, :].astype(np.float32)
        present.update({o.name.replace("present.", "past_key_values."): v
                        for o, v in zip(self._dec_wp.get_outputs()[1:], o2[1:])})

        out_ids: List[int] = []
        for _ in range(self._max_length):
            if self._repetition_penalty != 1.0:
                for pid in set(out_ids):
                    s = logits[pid]
                    logits[pid] = s / self._repetition_penalty if s >= 0 else s * self._repetition_penalty
            token = int(np.argmax(logits))
            if token == _EOS:
                break
            out_ids.append(token)
            o3 = self._dec_wp.run(None, {
                "input_ids": np.array([[token]], dtype=np.int64),
                "encoder_attention_mask": mask,
                **present,
            })
            logits = o3[0][0, -1, :].astype(np.float32)
            present.update({o.name.replace("present.", "past_key_values."): v
                            for o, v in zip(self._dec_wp.get_outputs()[1:], o3[1:])})
        return self._detokenize(out_ids)
