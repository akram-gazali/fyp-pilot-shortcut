import torch

from siftvqa.scoring import answer_loss, prompt_embedding


def test_answer_loss_is_mean_ce_over_answer_positions_and_ignores_the_prompt():
    V = 5
    logits = torch.zeros(2, 3, V)
    logits[0, 0, 2] = 10.0
    logits[0, 1, 4] = 10.0           # row 0 predicts tokens 2 then 4 almost surely
    ids = torch.tensor([[2, 4], [1, 1]])
    loss = answer_loss(logits, ids)
    assert loss[0] < 1e-3 and abs(loss[1] - torch.log(torch.tensor(float(V)))) < 1e-5     # row 1 is uniform
    assert answer_loss(logits * 0 + logits, ids).shape == (2,)


def test_embedding_averages_real_prompt_tokens_only():
    h = torch.zeros(1, 5, 2)
    h[0, 1] = torch.tensor([2.0, 4.0]); h[0, 2] = torch.tensor([4.0, 8.0])
    h[0, 3] = 100.0; h[0, 4] = 100.0                           # answer tokens, must not count
    mask = torch.tensor([[0, 1, 1, 1, 1]])                      # one left pad
    assert prompt_embedding(h, mask).tolist() == [[3.0, 6.0]]


def test_random_projection_is_fixed_small_and_roughly_distance_preserving():
    import numpy as np

    from siftvqa.scoring import random_projection
    rng = np.random.RandomState(0)
    X = rng.standard_normal((40, 2048)).astype(np.float32)
    a, b = random_projection(X), random_projection(X)
    assert a.shape == (40, 128) and (a == b).all() and (random_projection(X[:5]) == a[:5]).all()
    d = lambda M: np.linalg.norm(M[0] - M[1:], axis=1)
    ratio = d(a) / d(X)
    assert 0.7 < ratio.min() and ratio.max() < 1.3
    small = rng.standard_normal((3, 8)).astype(np.float32)
    assert (random_projection(small) == small).all()
