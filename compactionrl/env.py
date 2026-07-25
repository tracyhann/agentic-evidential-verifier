"""HotpotQA-distractor search environment.

Each episode exposes a pool of 10 titled paragraphs (2 gold, 8 distractors)
through a BM25 search tool. The agent interacts via text tags:
  <search>query</search>  -> top-1 unretrieved paragraph
  <answer>text</answer>   -> terminates the episode

Reward is the SQuAD-style token F1 of the final answer (0 if no answer given).
"""

import math
import re
import string
from collections import Counter


# ---------------------------------------------------------------- QA metrics
def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        return float(pred_tokens == gt_tokens)
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def em_score(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


# ---------------------------------------------------------------- BM25
_token_re = re.compile(r"[a-z0-9]+")


def _tok(text: str):
    return _token_re.findall(text.lower())


class BM25Pool:
    """BM25 (k1=1.5, b=0.75) over one episode's paragraph pool."""

    def __init__(self, paragraphs, k1: float = 1.5, b: float = 0.75):
        # paragraphs: list of (title, text)
        self.paragraphs = paragraphs
        self.k1, self.b = k1, b
        self.doc_toks = [_tok(t + " " + x) for t, x in paragraphs]
        self.doc_len = [len(d) for d in self.doc_toks]
        self.avgdl = max(1.0, sum(self.doc_len) / max(1, len(self.doc_len)))
        self.tfs = [Counter(d) for d in self.doc_toks]
        df = Counter()
        for d in self.doc_toks:
            df.update(set(d))
        n = len(self.doc_toks)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def score(self, query: str, idx: int) -> float:
        s = 0.0
        tf, dl = self.tfs[idx], self.doc_len[idx]
        for w in _tok(query):
            if w not in tf:
                continue
            idf = self.idf.get(w, 0.0)
            f = tf[w]
            s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def topk(self, query: str, exclude: set, k: int = 2):
        order = sorted(
            range(len(self.paragraphs)),
            key=lambda i: (-self.score(query, i), i),
        )
        hits = [i for i in order if i not in exclude]
        return hits[:k]


# ---------------------------------------------------------------- episode env
class SearchEnv:
    """Text-tag tool environment for one HotpotQA question over a shared global corpus."""

    SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)
    ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

    def __init__(self, example: dict, searcher, word_floor: int = 300, max_docs: int = 4):
        self.question = example["question"]
        self.gold = example["answer"]
        self.searcher = searcher
        self.retrieved: set = set()
        self.answer_text = None
        self.word_floor = word_floor   # harder env lowers this -> smaller obs -> more turns
        self.max_docs = max_docs

    def step(self, assistant_text: str):
        """Returns (observation_text_or_None, done)."""
        m_ans = self.ANSWER_RE.search(assistant_text)
        m_sea = self.SEARCH_RE.search(assistant_text)
        # honor whichever tag appears first
        if m_ans and (not m_sea or m_ans.start() < m_sea.start()):
            self.answer_text = m_ans.group(1).strip()
            return None, True
        if m_sea:
            query = m_sea.group(1).strip()
            # accumulate top-ranked unseen results until >=300 words (cap 4 docs):
            # observation bulk is guaranteed, so no query trick can produce a
            # window that both reads evidence and answers (paper's tool outputs
            # are intrinsically bulky; v6 showed stub-selection defeats a top-2 rule)
            idxs = self.searcher.topk(query, self.retrieved, k=self.max_docs)
            if not idxs:
                return "<information>No results found. Try a different query.</information>", False
            parts, words = [], 0
            for idx in idxs:
                self.retrieved.add(idx)
                title, text = self.searcher.docs[idx]
                parts.append(f"Title: {title}\n{text}")
                words += len(text.split()) + len(title.split())
                if words >= self.word_floor:
                    break
            return "<information>" + "\n\n".join(parts) + "</information>", False
        return (
            "<information>Invalid action. Use <search>your query</search> to search, "
            "or <answer>your short answer</answer> to finish.</information>",
            False,
        )

    def reward(self):
        if self.answer_text is None:
            return 0.0, 0.0
        return f1_score(self.answer_text, self.gold), em_score(self.answer_text, self.gold)
