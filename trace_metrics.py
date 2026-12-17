"""TRACe metrics and the text-overlap proxies used by analyze_ragbench.py.

Kept free of the heavy retrieval and LLM dependencies, so they can be tested
on their own. TRACe (Friel et al., 2024) splits RAG quality into Relevance,
Utilization, Adherence and Completeness.
"""
import re

import numpy as np
from sklearn.metrics import roc_auc_score

# Failure-mode thresholds, checked in this order (the first one that fails wins).
RELEVANCE_THRESHOLD = 0.3
UTILIZATION_THRESHOLD = 0.3
ADHERENCE_THRESHOLD = 0.5
COMPLETENESS_THRESHOLD = 0.5


# Retrieval metrics

def compute_retrieval_relevance(ranked_keys, relevant_keys):
    """Compute context relevance: fraction of retrieved context that is relevant."""
    retrieved_set = set(ranked_keys)
    relevant_set = set(relevant_keys)
    if len(retrieved_set) == 0:
        return 0.0
    return len(retrieved_set & relevant_set) / len(retrieved_set)


def compute_retrieval_utilization(ranked_keys, utilized_keys):
    """Compute context utilization: fraction of retrieved context that is utilized.
    
    Per TRACe definition: Utilization = len(utilized ∩ retrieved) / len(retrieved)
    """
    retrieved_set = set(ranked_keys)
    utilized_set = set(utilized_keys)

    if len(retrieved_set) == 0:
        return 0.0
    return len(retrieved_set & utilized_set) / len(retrieved_set)


# Answer-quality proxies (n-gram overlap)

def normalize_text(text):
    """Lowercase, turn punctuation into spaces and collapse whitespace."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def get_ngrams(tokens, n):
    """Set of n-gram tuples in a token list."""
    return set(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))


def compute_adherence_proxy(generated_answer, context_sentences):
    """Proxy for adherence (faithfulness), uses weighted n-gram overlap"""
    if not generated_answer or not context_sentences:
        return np.nan

    answer_norm = normalize_text(generated_answer)
    context_norm = normalize_text(" ".join(context_sentences))

    answer_tokens = answer_norm.split()
    context_tokens = context_norm.split()

    if len(answer_tokens) < 2:
        return 1.0 if all(t in context_tokens for t in answer_tokens) else 0.0

    # Weighted n-gram overlap: unigrams (0.4), bigrams (0.35), trigrams (0.25)
    weights = {1: 0.4, 2: 0.35, 3: 0.25}
    total_score = 0.0

    for n, weight in weights.items():
        answer_ngrams = get_ngrams(answer_tokens, n)
        context_ngrams = get_ngrams(context_tokens, n)
        if len(answer_ngrams) == 0:
            total_score += weight  # trivially covered
            continue
        overlap = len(answer_ngrams & context_ngrams)
        total_score += weight * (overlap / len(answer_ngrams))

    return total_score


def compute_completeness_proxy(generated_answer, reference_answer):
    """Proxy for completeness uses weighted n-gram recall (unigram + bigram)"""
    if not generated_answer or not reference_answer:
        return np.nan

    gen_norm = normalize_text(generated_answer)
    ref_norm = normalize_text(reference_answer)

    gen_tokens = gen_norm.split()
    ref_tokens = ref_norm.split()

    if len(ref_tokens) < 2:
        return 1.0 if all(t in gen_tokens for t in ref_tokens) else 0.0

    # Weighted: unigram recall (0.5), bigram recall (0.5)
    weights = {1: 0.5, 2: 0.5}
    total_score = 0.0

    for n, weight in weights.items():
        ref_ngrams = get_ngrams(ref_tokens, n)
        gen_ngrams = get_ngrams(gen_tokens, n)
        if len(ref_ngrams) == 0:
            total_score += weight
            continue
        overlap = len(ref_ngrams & gen_ngrams)
        total_score += weight * (overlap / len(ref_ngrams))

    return total_score


# Evaluator agreement with the human-annotated labels

def rmse(trues, preds):
    """Root mean squared error over pairs where neither value is NaN."""
    trues = np.array(trues, dtype=float)
    preds = np.array(preds, dtype=float)
    valid = ~np.isnan(preds) & ~np.isnan(trues)
    if valid.sum() == 0:
        return float('nan')
    return np.sqrt(np.mean((preds[valid] - trues[valid])**2))


def auroc_safe(trues, preds):
    """AUROC over non-NaN pairs; NaN when the labels have only one class."""
    trues = np.array(trues, dtype=float)
    preds = np.array(preds, dtype=float)
    valid = ~np.isnan(trues) & ~np.isnan(preds)
    trues, preds = trues[valid], preds[valid]
    if len(np.unique(trues)) < 2:
        return float('nan')
    return roc_auc_score(trues, preds)



# Failure modes

def classify_example(relevance, utilization, completeness, adherence):
    """Label one example with its first failing TRACe stage, or None if any score is missing.

    The order follows the pipeline: retrieval first, then use of the context,
    then grounding, then coverage of the answer.
    """
    scores = [relevance, utilization, completeness, adherence]
    if any(x is None or np.isnan(x) for x in scores):
        return None
    if relevance < RELEVANCE_THRESHOLD:
        return 'Irrelevant Retrieval'
    if utilization < UTILIZATION_THRESHOLD:
        return 'Context Underutilization'
    if adherence < ADHERENCE_THRESHOLD:
        return 'Hallucination'
    if completeness < COMPLETENESS_THRESHOLD:
        return 'Incomplete Answer'
    return 'Adequate'
