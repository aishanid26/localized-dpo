import torch
from tests.training.conftest import randomize_lora
from training.data import collate
from training.logratios import per_token_logratios, token_logprobs
from training.losses import localized_dpo_loss, standard_dpo_loss

def test_fresh_adapter_gives_zero_logratios(tiny_model, toy_examples):
    rho_w, rho_l, _, _ = per_token_logratios(tiny_model, collate(toy_examples, pad_token_id=0))
    assert rho_w.abs().max() == 0 and rho_l.abs().max() == 0

def test_shared_prefix_logratios_are_identical(tiny_model, toy_examples):
    randomize_lora(tiny_model)
    rho_w, rho_l, _, _ = per_token_logratios(tiny_model, collate(toy_examples, pad_token_id=0))
    torch.testing.assert_close(rho_w[0, :3], rho_l[0, :3])
    assert not torch.isclose(rho_w[0, 3], rho_l[0, 3])

def test_padding_does_not_change_logratios(tiny_model, toy_examples):
    randomize_lora(tiny_model)
    rho_w, _, _, _ = per_token_logratios(tiny_model, collate(toy_examples, pad_token_id=0))
    seq = torch.tensor([[13, 8, 1]])    
    mask = torch.ones_like(seq)
    policy = token_logprobs(tiny_model, seq, mask)
    with torch.no_grad(), tiny_model.disable_adapter():
        ref = token_logprobs(tiny_model, seq, mask)
    torch.testing.assert_close(rho_w[1, :3], (policy - ref)[0], atol=1e-5, rtol=1e-5)

def test_lambda_one_equals_standard_dpo_on_model_outputs(tiny_model, toy_examples):
    randomize_lora(tiny_model)
    rho_w, rho_l, rw, rl = per_token_logratios(tiny_model, collate(toy_examples, pad_token_id=0))
    loc, _ = localized_dpo_loss(rho_w, rho_l, rw, rl, beta=0.1, lam=1.0)
    std, _ = standard_dpo_loss(rho_w, rho_l, rw, rl, beta=0.1)
    torch.testing.assert_close(loc, std)

def test_only_lora_parameters_get_gradients(tiny_model, toy_examples):
    randomize_lora(tiny_model)
    rho_w, rho_l, rw, rl = per_token_logratios(tiny_model, collate(toy_examples, pad_token_id=0))
    loss, _ = localized_dpo_loss(rho_w, rho_l, rw, rl, beta=0.1, lam=0.5)
    loss.backward()
    for name, param in tiny_model.named_parameters():
        if param.requires_grad:
            assert "lora" in name and param.grad is not None
        else:
            assert param.grad is None
