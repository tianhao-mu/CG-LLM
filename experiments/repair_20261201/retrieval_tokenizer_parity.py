"""Fix the bilingual prototype's omitted existing English stop-word filter.

Preserve v1 outputs. This is an explicitly post-hoc implementation parity check,
not a new held-out retrieval evaluation or a claim of general improvement.
"""
import hashlib
import json
from pathlib import Path
from experiments.repair_20261201 import review_retrieval as rr
from src.rag.hybrid import _EN_STOP


class BilingualBM25StopwordParity(rr.BilingualBM25):
    @staticmethod
    def mixed(text):
        return [t for t in rr.BilingualBM25.mixed(text) if t not in _EN_STOP]

    def describe(self):
        return "bilingual_parallel_bm25_stopword_parity_v2"


def main():
    output=rr.OUT/"retrieval_tokenizer_parity"
    output.mkdir(parents=True,exist_ok=True)
    (output/"freeze.json").write_text(json.dumps({"code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "change":"Apply the original English BM25 stop list equally to mixed-language index and query tokens",
        "new_parameters":False,"test_reuse":"posthoc sensitivity; no independent confirmation"},indent=2))
    original=rr.BilingualBM25
    # Use a frozen reference to the v1 tokenizer to avoid dynamic recursion.
    BilingualBM25StopwordParity.mixed=staticmethod(lambda text:[t for t in original.mixed(text) if t not in _EN_STOP])
    rr.BilingualBM25=BilingualBM25StopwordParity
    rr.OUT=output
    rr.run_retrieval()


if __name__=="__main__":main()
