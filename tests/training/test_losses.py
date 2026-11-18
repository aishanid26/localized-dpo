import math
import torch
from training.losses import PAD, localized_dpo_loss, region_weights, standard_dpo_loss
from training.split import region_labels, split_pair

def make_toy_batch():
    torch.manual_seed(0)
    chosen, rejected = [1, 2, 3, 4, 5, 9, 9], [1, 2, 3, 7, 9, 9]
    p, s = split_pair(chosen, rejected)
    labels_w = torch.tensor([region_labels(7, p, s)])
    labels_l = torch.tensor([region_labels(6, p, s) + [PAD]])
    rho_w, rho_l = torch.randn(1, 7), torch.randn(1, 7)
    rho_l[0, :p] = rho_w[0, :p]   
    rho_l[0, 6] = 123.0          
    return rho_w, rho_l, labels_w, labels_l

def test_region_weights():
    labels = torch.tensor([[PAD, 0, 1, 2]])
    assert region_weights(labels, 0.25).tolist() == [[0.0, 0.0, 1.0, 0.25]]

def test_lambda_one_equals_standard_dpo():
    rho_w, rho_l, lw, ll = make_toy_batch()
    loc, _ = localized_dpo_loss(rho_w, rho_l, lw, ll, beta=0.1, lam=1.0)
    std, _ = standard_dpo_loss(rho_w, rho_l, lw, ll, beta=0.1)
    torch.testing.assert_close(loc, std)

def test_lambda_zero_differs_from_standard_dpo():
    rho_w, rho_l, lw, ll = make_toy_batch()
    loc, _ = localized_dpo_loss(rho_w, rho_l, lw, ll, beta=0.1, lam=0.0)
    std, _ = standard_dpo_loss(rho_w, rho_l, lw, ll, beta=0.1)
    assert not torch.isclose(loc, std)

def test_margin_matches_hand_computation():
    rho_w, rho_l, lw, ll = make_toy_batch()
    _, margin = localized_dpo_loss(rho_w, rho_l, lw, ll, beta=0.1, lam=0.5)
    expected = 0.1 * ((rho_w[0, 3:5].sum() + 0.5 * rho_w[0, 5:7].sum())
                      - (rho_l[0, 3:4].sum() + 0.5 * rho_l[0, 4:6].sum()))
    torch.testing.assert_close(margin[0], expected)

def test_zero_logratios_give_log_two():
    """At step 0 of training the policy equals the reference, so every rho is 0 and loss = ln 2."""
    _, _, lw, ll = make_toy_batch()
    zeros = torch.zeros(1, 7)
    loss, _ = localized_dpo_loss(zeros, zeros, lw, ll, beta=0.1, lam=0.5)
    assert math.isclose(loss.item(), math.log(2), rel_tol=1e-6)

def test_prefix_and_padding_get_no_gradient():
    rho_w, rho_l, lw, ll = make_toy_batch()
    rho_w.requires_grad_()
    rho_l.requires_grad_()
    loss, _ = localized_dpo_loss(rho_w, rho_l, lw, ll, beta=0.1, lam=0.0)
    loss.backward()
    assert (rho_w.grad[0, :3] == 0).all()      
    assert (rho_w.grad[0, 5:] == 0).all()      
    assert (rho_w.grad[0, 3:5] != 0).all()      
    assert rho_l.grad[0, 6] == 0               
