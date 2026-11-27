"""
Continual-learning NLP benchmarks.

Three benchmark tiers:
  1. standard_cl_4task : AG News -> Amazon -> DBpedia -> Yahoo
  2. standard_cl_5task : AG News -> Amazon -> Yelp -> DBpedia -> Yahoo (O-LoRA 5-task)
  3. large_15task      : 4-task + GLUE + SuperGLUE + IMDB

Fixes over initial draft:
  - Separate held-out train_split and eval_split for every task (no train/eval leakage)
  - Stratified subsampling across labels (prevents missing rare classes)
  - T5 loss pad masking (-100 instead of pad_token_id)
  - Causal-LM prompt/target concatenation with -100 prompt masking
  - Conditional trust_remote_code handling compatible with datasets >= 4.0
"""

from __future__ import annotations

import logging
import random
from typing import Any

from src.data.task_orders import get_task_order, resolve_task_orders

logger = logging.getLogger(__name__)


# ── Task registry (16 NLP tasks) ───────────────────────────────────
# Prompt convention follows the official O-LoRA repo (cmnfriend/O-LoRA):
#   <instruction>\nOptions: <comma-separated label surface forms>\n<input block>\nAnswer:
# Labels are natural, spaced, punctuation-light surface forms (no CamelCase, no
# "&"/"/" tokens) taken from O-LoRA's labels.json so that (a) a ~800M T5 can
# reproduce them exactly, (b) the explicit Option list constrains the output set
# and gives vanilla (non-instruction-tuned) T5 a meaningful zero-shot/FWT signal,
# and (c) label-format drift does not get mis-scored as semantic forgetting.
# HF label index order is preserved exactly — only the surface strings changed.
TASK_REGISTRY: dict[str, dict[str, Any]] = {
    # ── Standard CL tasks ──
    "ag_news": {
        "hf_dataset": "ag_news",
        "hf_config": None,
        "split": "train",
        "eval_split": "test",
        "text_col": "text",
        "label_col": "label",
        "label_names": ["World", "Sports", "Business", "Science or Technology"],
        "instruction": "What is the topic of this news article?",
    },
    "amazon": {
        "hf_dataset": "amazon_polarity",
        "hf_config": None,
        "split": "train",
        "eval_split": "test",
        "text_col": "content",
        "label_col": "label",
        "label_names": ["Negative", "Positive"],
        "instruction": "What is the sentiment of this product review?",
    },
    "yelp": {
        "hf_dataset": "yelp_polarity",
        "hf_config": None,
        "split": "train",
        "eval_split": "test",
        "text_col": "text",
        "label_col": "label",
        "label_names": ["Negative", "Positive"],
        "instruction": "What is the sentiment of this review?",
    },
    "dbpedia": {
        "hf_dataset": "fancyzhx/dbpedia_14",
        "hf_config": None,
        "split": "train",
        "eval_split": "test",
        "text_col": "content",
        "label_col": "label",
        "label_names": [
            "Company", "Educational Institution", "Artist", "Athlete",
            "Office Holder", "Mean of Transportation", "Building",
            "Natural Place", "Village", "Animal", "Plant", "Album",
            "Film", "Written Work",
        ],
        "instruction": "What category does this article describe?",
    },
    "yahoo": {
        "hf_dataset": "yahoo_answers_topics",
        "hf_config": None,
        "split": "train",
        "eval_split": "test",
        "text_col": "question_title",
        "text_col_secondary": "question_content",
        "pair_names": ["Title", "Details"],
        "label_col": "topic",
        "label_names": [
            "Society or Culture", "Science or Mathematics", "Health",
            "Education or Reference", "Computers or Internet", "Sports",
            "Business or Finance", "Entertainment or Music",
            "Family or Relationships", "Politics or Government",
        ],
        "instruction": "What is the topic of this question?",
    },
    # ── GLUE subset ──
    "sst2": {
        "hf_dataset": "glue",
        "hf_config": "sst2",
        "split": "train",
        "eval_split": "validation",
        "text_col": "sentence",
        "label_col": "label",
        "label_names": ["Negative", "Positive"],
        "instruction": "What is the sentiment of this sentence?",
    },
    "mnli": {
        "hf_dataset": "glue",
        "hf_config": "mnli",
        "split": "train",
        "eval_split": "validation_matched",
        "text_col": "premise",
        "text_col_secondary": "hypothesis",
        "pair_names": ["Premise", "Hypothesis"],
        "label_col": "label",
        "label_names": ["Entailment", "Neutral", "Contradiction"],
        "instruction": "Does the premise entail the hypothesis?",
    },
    "qnli": {
        "hf_dataset": "glue",
        "hf_config": "qnli",
        "split": "train",
        "eval_split": "validation",
        "text_col": "question",
        "text_col_secondary": "sentence",
        "pair_names": ["Question", "Sentence"],
        "label_col": "label",
        "label_names": ["Entailment", "Not entailment"],
        "instruction": "Does the sentence contain the answer to the question?",
    },
    "qqp": {
        "hf_dataset": "glue",
        "hf_config": "qqp",
        "split": "train",
        "eval_split": "validation",
        "text_col": "question1",
        "text_col_secondary": "question2",
        "pair_names": ["Question 1", "Question 2"],
        "label_col": "label",
        "label_names": ["Not duplicate", "Duplicate"],
        "instruction": "Are these two questions asking the same thing?",
    },
    "mrpc": {
        "hf_dataset": "glue",
        "hf_config": "mrpc",
        "split": "train",
        "eval_split": "validation",
        "text_col": "sentence1",
        "text_col_secondary": "sentence2",
        "pair_names": ["Sentence 1", "Sentence 2"],
        "label_col": "label",
        "label_names": ["Not equivalent", "Equivalent"],
        "instruction": "Are these two sentences semantically equivalent?",
    },
    "cola": {
        "hf_dataset": "glue",
        "hf_config": "cola",
        "split": "train",
        "eval_split": "validation",
        "text_col": "sentence",
        "label_col": "label",
        "label_names": ["Unacceptable", "Acceptable"],
        "instruction": "Is this sentence grammatically acceptable?",
    },
    "rte": {
        "hf_dataset": "glue",
        "hf_config": "rte",
        "split": "train",
        "eval_split": "validation",
        "text_col": "sentence1",
        "text_col_secondary": "sentence2",
        "pair_names": ["Sentence 1", "Sentence 2"],
        "label_col": "label",
        "label_names": ["Entailment", "Not entailment"],
        "instruction": "Does the first sentence entail the second?",
    },
    # ── SuperGLUE subset ──
    "boolq": {
        "hf_dataset": "super_glue",
        "hf_config": "boolq",
        "split": "train",
        "eval_split": "validation",
        "text_col": "question",
        "text_col_secondary": "passage",
        "pair_names": ["Question", "Passage"],
        "label_col": "label",
        "label_names": ["False", "True"],
        "instruction": "Based on the passage, is the answer to the question true?",
    },
    "cb": {
        "hf_dataset": "super_glue",
        "hf_config": "cb",
        "split": "train",
        "eval_split": "validation",
        "text_col": "premise",
        "text_col_secondary": "hypothesis",
        "pair_names": ["Premise", "Hypothesis"],
        "label_col": "label",
        "label_names": ["Entailment", "Contradiction", "Neutral"],
        "instruction": "What is the logical relationship from the premise to the hypothesis?",
    },
    "wic": {
        "hf_dataset": "super_glue",
        "hf_config": "wic",
        "split": "train",
        "eval_split": "validation",
        "text_col": "sentence1",
        "text_col_secondary": "sentence2",
        "pair_names": ["Sentence 1", "Sentence 2"],
        "label_col": "label",
        "label_names": ["False", "True"],
        "instruction": "Is the target word used with the same meaning in both sentences?",
    },
    # ── IMDB ──
    "imdb": {
        "hf_dataset": "imdb",
        "hf_config": None,
        "split": "train",
        "eval_split": "test",
        "text_col": "text",
        "label_col": "label",
        "label_names": ["Negative", "Positive"],
        "instruction": "What is the sentiment of this movie review?",
    },
}


import re as _re
import string as _string

_PUNCT_RE = _re.compile(r"[%s]" % _re.escape(_string.punctuation))


def normalize_answer(text: str) -> str:
    """
    O-LoRA-style answer normalization for exact-match scoring: lowercase, replace
    every punctuation char with a space, then collapse whitespace. Applied
    identically to prediction and gold so minor surface variation (trailing period,
    spacing around punctuation, case) is not mis-scored as forgetting.
    """
    text = (text or "").lower().strip()
    text = _PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


def format_task_example(task_name: str, example: dict[str, Any]) -> tuple[str, str]:
    """
    Format a raw dataset record into (input_text, target_text) using the O-LoRA
    convention:  <instruction>\nOptions: <labels>\n<input block>\nAnswer:

    The instruction + Option list come BEFORE the (possibly long, truncatable)
    input block so that the valid label set always survives `max_length` truncation.
    """
    info = TASK_REGISTRY[task_name]
    options = ", ".join(info["label_names"])

    if "text_col_secondary" in info:
        t1 = example.get(info["text_col"]) or ""
        t2 = example.get(info["text_col_secondary"]) or ""
        n1, n2 = info.get("pair_names", ["Sentence 1", "Sentence 2"])
        block = f"{n1}: {t1}\n{n2}: {t2}"
    else:
        block = example.get(info["text_col"]) or ""

    input_text = f"{info['instruction']}\nOptions: {options}\n{block}\nAnswer:"

    label_idx = int(example[info["label_col"]])
    target_text = info["label_names"][label_idx]
    return input_text, target_text


def stratified_indices(labels: list[int], max_samples: int, seed: int = 42) -> list[int]:
    """Select up to `max_samples` indices balanced across classes."""
    if len(labels) <= max_samples:
        return list(range(len(labels)))

    rng = random.Random(seed)
    by_label: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        if lbl < 0:
            continue
        by_label.setdefault(int(lbl), []).append(idx)

    for idxs in by_label.values():
        rng.shuffle(idxs)

    selected: list[int] = []
    # Round-robin across shuffled class buckets so every class gets equal quota
    pointers = {lbl: 0 for lbl in sorted(by_label.keys())}
    labels_cycle = sorted(by_label.keys())
    while len(selected) < max_samples:
        added_any = False
        for lbl in labels_cycle:
            ptr = pointers[lbl]
            bucket = by_label[lbl]
            if ptr < len(bucket):
                selected.append(bucket[ptr])
                pointers[lbl] = ptr + 1
                added_any = True
                if len(selected) >= max_samples:
                    break
        if not added_any:
            break

    rng.shuffle(selected)
    return selected


def _load_hf_split(hf_dataset: str, hf_config: str | None, split: str):
    """Load HF dataset split, working across both datasets <4.0 and >=4.0."""
    from datasets import load_dataset

    try:
        return load_dataset(hf_dataset, hf_config, split=split)
    except ValueError as err:
        if "trust_remote_code" in str(err):
            return load_dataset(hf_dataset, hf_config, split=split, trust_remote_code=True)
        raise


def load_task_dataset(
    task_name: str,
    tokenizer,
    max_samples: int = 2000,
    max_length: int = 256,
    seed: int = 42,
    split_type: str = "train",
    model_type: str = "seq2seq",
    stratified: bool = True,
):
    """
    Load and tokenize a single CL task for train or held-out eval.

    Parameters
    ----------
    split_type : "train" | "eval"
        Uses `info["split"]` for training and `info["eval_split"]` for eval
        to guarantee zero overlap between train and evaluation data.
    model_type : "seq2seq" | "causal"
        For seq2seq (T5): masks label pad tokens with -100.
        For causal (LLaMA): creates prompt+target sequences with -100 prompt mask
        for training, and prompt-only inputs + label_ids for generation eval.
    """
    info = TASK_REGISTRY[task_name]
    split_name = info["split"] if split_type == "train" else info["eval_split"]

    ds = _load_hf_split(info["hf_dataset"], info.get("hf_config"), split_name)
    label_col = info["label_col"]

    # Subsample BEFORE expensive Python row mapping/filtering (critical for 3.6M-row datasets like amazon_polarity)
    if len(ds) > max_samples:
        if stratified:
            raw_labels = list(ds[label_col])
            indices = stratified_indices(raw_labels, max_samples, seed=seed)
            ds = ds.select(indices)
        else:
            ds = ds.shuffle(seed=seed).select(range(max_samples))
            ds = ds.filter(lambda ex: int(ex[label_col]) >= 0)
    else:
        ds = ds.filter(lambda ex: int(ex[label_col]) >= 0)

    # Format texts
    def _format(example):
        inp, tgt = format_task_example(task_name, example)
        return {"input_text": inp, "target_text": tgt}

    ds = ds.map(_format)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    if model_type == "seq2seq":
        def _tokenize_seq2seq(examples):
            model_inputs = tokenizer(
                examples["input_text"],
                max_length=max_length,
                padding="max_length",
                truncation=True,
            )
            labels = tokenizer(
                examples["target_text"],
                max_length=32,
                padding="max_length",
                truncation=True,
            )
            masked_labels = [
                [tok if tok != pad_id else -100 for tok in seq]
                for seq in labels["input_ids"]
            ]
            model_inputs["labels"] = masked_labels
            return model_inputs

        ds = ds.map(_tokenize_seq2seq, batched=True, remove_columns=ds.column_names)
    elif model_type == "causal":
        eos = tokenizer.eos_token or ""

        def _tokenize_causal(examples):
            input_ids_list, attn_list, labels_list = [], [], []
            for inp, tgt in zip(examples["input_text"], examples["target_text"]):
                # input_text already ends with "...\nAnswer:"; just add the trailing space
                prompt = f"{inp} "
                if split_type == "train":
                    p_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
                    full_ids = tokenizer(
                        f"{prompt}{tgt}{eos}",
                        max_length=max_length,
                        truncation=True,
                        add_special_tokens=True,
                    )["input_ids"]
                    lbls = [-100] * min(len(p_ids), len(full_ids)) + full_ids[len(p_ids):]
                    pad_len = max_length - len(full_ids)
                    input_ids_list.append(full_ids + [pad_id] * pad_len)
                    attn_list.append([1] * len(full_ids) + [0] * pad_len)
                    labels_list.append(lbls + [-100] * pad_len)
                else:
                    # Eval: prompt-only input_ids (left-padded) + target tokens in labels
                    p_enc = tokenizer(
                        prompt,
                        max_length=max_length,
                        truncation=True,
                        add_special_tokens=True,
                    )
                    p_ids = p_enc["input_ids"]
                    pad_len = max_length - len(p_ids)
                    input_ids_list.append([pad_id] * pad_len + p_ids)
                    attn_list.append([0] * pad_len + [1] * len(p_ids))
                    t_ids = tokenizer(
                        tgt,
                        max_length=32,
                        padding="max_length",
                        truncation=True,
                        add_special_tokens=False,
                    )["input_ids"]
                    labels_list.append(t_ids)
            return {
                "input_ids": input_ids_list,
                "attention_mask": attn_list,
                "labels": labels_list,
            }

        ds = ds.map(_tokenize_causal, batched=True, remove_columns=ds.column_names)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    ds.set_format("torch")
    return ds


class CLBenchmark:
    """Wrapper presenting a sequence of NLP tasks for continual learning."""

    def __init__(
        self,
        config: dict,
        tokenizer,
        order_idx: int = 0,
    ):
        self.config = config
        self.tokenizer = tokenizer

        benchmark_cfg = config["benchmark"]
        benchmark_name = benchmark_cfg.get("name", "standard_cl_4task")
        self.benchmark_name = benchmark_name
        self.task_list: list[str] = list(benchmark_cfg["tasks"][benchmark_name])

        orderings = resolve_task_orders(benchmark_cfg, benchmark_name)
        self.task_list = get_task_order(self.task_list, orderings, order_idx)

        self.max_samples = benchmark_cfg.get("samples_per_task", 2000)
        self.eval_samples = benchmark_cfg.get("eval_samples_per_task", 500)
        self.stratified = benchmark_cfg.get("stratified_sampling", True)
        self.max_length = config.get("model", {}).get(
            "max_length",
            config.get("training", {}).get("max_length", 256),
        )
        self.model_type = config.get("model", {}).get("type", "seq2seq")
        self.seed = config.get("project", {}).get("seed", config.get("seed", 42))
        # Eval subset is sampled with a FIXED seed (independent of the training seed)
        # so every seed/run evaluates on the identical held-out set — training
        # stochasticity is then the only source of cross-seed variance.
        self.eval_seed = int(benchmark_cfg.get("eval_seed", 42))

        logger.info(
            "CLBenchmark (%s): %d tasks, order %d -> %s",
            benchmark_name, len(self.task_list), order_idx, self.task_list,
        )

    def __len__(self) -> int:
        return len(self.task_list)

    def __iter__(self):
        for idx, task_name in enumerate(self.task_list):
            logger.info("Loading task %d/%d: %s", idx + 1, len(self), task_name)
            train_ds = load_task_dataset(
                task_name,
                self.tokenizer,
                max_samples=self.max_samples,
                max_length=self.max_length,
                seed=self.seed,
                split_type="train",
                model_type=self.model_type,
                stratified=self.stratified,
            )
            eval_ds = load_task_dataset(
                task_name,
                self.tokenizer,
                max_samples=self.eval_samples,
                max_length=self.max_length,
                seed=self.eval_seed,
                split_type="eval",
                model_type=self.model_type,
                stratified=self.stratified,
            )
            yield idx, task_name, train_ds, eval_ds

    def get_num_labels(self, task_name: str) -> int:
        return len(TASK_REGISTRY[task_name]["label_names"])

    def get_label_names(self, task_name: str) -> list[str]:
        return TASK_REGISTRY[task_name]["label_names"]
