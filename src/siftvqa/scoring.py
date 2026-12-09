"""Frozen-model scores used by the model-based selectors (Stage 8; DEV / PILOT ONLY). Pure torch, no model loading, CPU-testable.

Left-padded batch whose last `n_ans` positions are the answer tokens (one answer token plus <|im_end|>): per-example loss is the mean
cross-entropy over those positions (the training loss, per example); the embedding is the mean last-layer hidden state over the real
prompt tokens (image + question + generation prompt), answer tokens excluded."""
import torch
import torch.nn.functional as F

N_ANS = 2


def answer_loss(logits_tail, answer_ids):
    """logits_tail: (B, n_ans + 1, V) = logits at the last n_ans + 1 positions; position j predicts token j + 1.
    answer_ids: (B, n_ans) the target tokens. -> (B,) mean CE over the answer tokens."""
    n = answer_ids.shape[1]
    lp = F.log_softmax(logits_tail[:, :n].float(), dim=-1)
    return -lp.gather(-1, answer_ids.unsqueeze(-1)).squeeze(-1).mean(dim=1)


def prompt_embedding(hidden, attention_mask, n_ans=N_ANS):
    """hidden: (B, T, D) last-layer states; attention_mask: (B, T). Mean over real tokens except the last n_ans. -> (B, D) float32."""
    m = attention_mask.clone().float()
    m[:, -n_ans:] = 0
    return ((hidden.float() * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1))


PROJ_DIM, PROJ_SEED = 128, 8


def random_projection(X, dim=PROJ_DIM, seed=PROJ_SEED):
    """Fixed Gaussian random projection (Johnson-Lindenstrauss) of rows of X to `dim` columns, so the stored embeddings stay small
    (14,400 x 128 float16 about 3.7 MB instead of 118 MB). The matrix depends only on (input width, dim, seed). Rows of at most
    `dim` columns are returned unchanged. -> float32 array."""
    import numpy as np
    X = np.asarray(X, dtype=np.float32)
    if X.shape[1] <= dim:
        return X
    P = np.random.RandomState(seed).standard_normal((X.shape[1], dim)).astype(np.float32) / np.sqrt(dim)
    return X @ P
