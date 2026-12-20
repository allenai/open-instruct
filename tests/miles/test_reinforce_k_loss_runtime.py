"""Load and execute REINFORCE-K custom loss against the pinned Miles runtime."""

import math

import pytest
import torch
from miles.backends.training_utils import parallel
from miles.backends.training_utils.data import context_parallel
from miles.backends.training_utils.loss.hub import losses
from miles.utils.ft_utils.process_group_utils import GroupInfo
from test_contract import batch_for, fixture_data, loss_args

from open_instruct.miles.configuration import reinforce_k as rk_config
from open_instruct.miles.losses import reinforce_k_math


def _reference_reinforce_k_loss(logp, logq, adv, mask, beta):
    log_w = (logp - logq).masked_fill(~mask, 0.0)
    pg = -adv * log_w.exp() * mask.float()
    kl = 0.5 * log_w.square() * mask.float()
    denom = mask.float().sum()
    return (pg.sum() + beta * kl.sum()) / denom


def test_reinforce_k_token_terms_match_algorithm1_and_gradients():
    logp = torch.tensor([-0.2, -1.5, -3.2, -0.7, -2.1, -0.05], dtype=torch.float32, requires_grad=True)
    logq = torch.tensor([-0.5, -1.1, -2.8, -1.4, -2.1, -0.45], dtype=torch.float32)
    adv = torch.tensor([1.0, 1.0, -0.5, -0.5, 0.25, 0.25], dtype=torch.float32)
    mask = torch.tensor([True, True, True, True, False, True])
    beta = 1e-3

    pg, kl, diag = reinforce_k_math.reinforce_k_token_terms(logp, logq, adv, mask)
    loss = (pg.sum() + beta * kl.sum()) / mask.float().sum()
    loss.backward()

    ref_logp = logp.detach().clone().requires_grad_(True)
    ref_loss = _reference_reinforce_k_loss(ref_logp, logq, adv, mask, beta)
    ref_loss.backward()

    torch.testing.assert_close(loss, ref_loss)
    torch.testing.assert_close(logp.grad, ref_logp.grad)
    assert logp.grad[4].item() == 0.0
    assert diag["rk_invalid_frac"].sum().item() == 0.0
    assert diag["rk_log_w_clamped_frac"].sum().item() == 0.0


def test_reinforce_k_nonfinite_safety_and_overflow_guard():
    logp = torch.tensor([-1.0, float("-inf"), -0.5, float("nan"), -0.1], dtype=torch.float32, requires_grad=True)
    logq = torch.tensor([-1.2, -0.1, float("-inf"), -0.3, -25.1], dtype=torch.float32)
    adv = torch.tensor([0.5, 1.0, -1.0, 0.2, 1.0], dtype=torch.float32)
    mask = torch.tensor([True, False, True, False, True])

    pg, kl, diag = reinforce_k_math.reinforce_k_token_terms(logp, logq, adv, mask, max_log_ratio=20.0)
    loss = (pg + 1e-3 * kl).sum()
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(logp.grad).all()
    assert logp.grad[1].item() == 0.0
    assert logp.grad[2].item() == 0.0
    assert logp.grad[3].item() == 0.0
    assert diag["rk_invalid_frac"].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]
    assert diag["rk_log_w_clamped_frac"].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert logp.grad[4].item() == pytest.approx(1e-3 * 25.0)


def test_reinforce_k_max_weight_preserves_truncated_gradient_and_settings_bound():
    logp = torch.tensor([-0.2, -0.2], dtype=torch.float32, requires_grad=True)
    logq = torch.tensor([-2.2, -0.3], dtype=torch.float32)  # exp(2.0) > 3.0, exp(0.1) < 3.0
    adv = torch.tensor([1.0, 1.0], dtype=torch.float32)
    mask = torch.tensor([True, True])

    pg, _, _ = reinforce_k_math.reinforce_k_token_terms(logp, logq, adv, mask, max_weight=3.0)
    pg.sum().backward()
    assert pg[0].item() == pytest.approx(-3.0)
    assert logp.grad[0].item() == pytest.approx(-3.0)
    assert logp.grad[1].item() == pytest.approx(-math.exp(0.1), rel=1e-5)

    assert reinforce_k_math.Settings.from_environment({rk_config.ENV_MAX_LOG_RATIO: "40"}).max_log_ratio == 40.0
    with pytest.raises(ValueError, match=rk_config.ENV_MAX_LOG_RATIO):
        reinforce_k_math.Settings.from_environment({rk_config.ENV_MAX_LOG_RATIO: "41"})


def test_reinforce_k_reference_kl_extreme_ratio_has_finite_gradients(monkeypatch):
    trivial = GroupInfo(rank=0, size=1, group=None)
    state = parallel.ParallelState(
        intra_dp=trivial,
        intra_dp_cp=trivial,
        cp=trivial,
        tp=trivial,
        pp=trivial,
        ep=trivial,
        etp=trivial,
        indep_dp=trivial,
    )
    monkeypatch.setattr(parallel, "_parallel_state", state)
    monkeypatch.setenv(rk_config.ENV_BETA, "1e-3")

    initial, samples = fixture_data()
    batch = batch_for(samples, list(range(len(samples))))
    # Force an extreme policy-vs-reference log-ratio (log_p ~ -100 vs ref = -1) on both active and masked tokens.
    extreme_logits = initial.clone()
    extreme_logits[..., :] = 0.0
    for idx, sample in enumerate(samples):
        start, end = sample["total"] - sample["response"] - 1, sample["total"] - 1
        tokens = batch["unconcat_tokens"][idx][sample["total"] - sample["response"] : sample["total"]]
        extreme_logits[idx, start:end].scatter_(-1, tokens.unsqueeze(-1), -100.0)
    batch["ref_log_probs"] = [torch.full_like(lp, -1.0) for lp in batch["rollout_log_probs"]]

    args = loss_args(True)
    args.qkv_format = "bshd"
    args.use_tis = False
    args.use_rollout_logprobs = False
    args.use_kl_loss = True
    args.kl_loss_coef = 0.1
    args.kl_loss_type = "k3"
    args.use_unbiased_kl = True
    args.loss_type = "custom_loss"
    args.custom_loss_function_path = rk_config.LOSS_FUNCTION_PATH
    reducer = context_parallel.get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], True, "bshd", batch["max_seq_lens"]
    )

    logits = extreme_logits.requires_grad_()
    loss, metrics = losses.get_loss_function(args)(args, batch, logits, reducer)
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert "kl_loss" in metrics and torch.isfinite(metrics["kl_loss"])


def test_bernoulli_rollout_kl_matches_exact_formula():
    q = torch.tensor([0.1, 0.5, 0.9, 0.999999])
    p = torch.tensor([0.4, 0.5, 0.6, 0.999999])
    got = reinforce_k_math.bernoulli_rollout_kl(q.log(), p.log())
    expected_0 = 0.1 * math.log(0.1 / 0.4) + 0.9 * math.log(0.9 / 0.6)
    expected_2 = 0.9 * math.log(0.9 / 0.6) + 0.1 * math.log(0.1 / 0.4)
    assert got[0].item() == pytest.approx(expected_0, rel=1e-5)
    assert got[1].item() == pytest.approx(0.0, abs=1e-7)
    assert got[2].item() == pytest.approx(expected_2, rel=1e-5)
    assert torch.isfinite(got[3]) and got[3].item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("qkv_format", ["bshd", "thd"])
@pytest.mark.parametrize("per_token", [True, False])
def test_reinforce_k_custom_loss_matches_reference_in_miles_runtime(monkeypatch, qkv_format, per_token):
    trivial = GroupInfo(rank=0, size=1, group=None)
    state = parallel.ParallelState(
        intra_dp=trivial,
        intra_dp_cp=trivial,
        cp=trivial,
        tp=trivial,
        pp=trivial,
        ep=trivial,
        etp=trivial,
        indep_dp=trivial,
    )
    monkeypatch.setattr(parallel, "_parallel_state", state)
    beta = 0.002
    monkeypatch.setenv(rk_config.ENV_BETA, str(beta))

    initial, samples = fixture_data()
    batch = batch_for(samples, list(range(len(samples))))
    if qkv_format == "thd":
        initial = torch.cat([row[: s["total"]] for row, s in zip(initial, samples, strict=True)]).unsqueeze(0)

    args = loss_args(per_token)
    args.qkv_format = qkv_format
    args.use_tis = False
    args.use_rollout_logprobs = False
    args.loss_type = "custom_loss"
    args.custom_loss_function_path = rk_config.LOSS_FUNCTION_PATH
    reducer = context_parallel.get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
        per_token,
        qkv_format,
        batch["max_seq_lens"],
    )

    logits = initial.clone().requires_grad_()
    loss, metrics = losses.get_loss_function(args)(args, batch, logits, reducer)
    loss.backward()

    # Independent reference directly from logits + rollout_log_probs + advantages.
    ref_logits = initial.clone().requires_grad_()
    expected_pg = ref_logits.new_zeros(())
    expected_kl = ref_logits.new_zeros(())
    offset = 0
    for index, sample in enumerate(samples):
        start, end = sample["total"] - sample["response"] - 1, sample["total"] - 1
        resp_logits = (
            ref_logits[0, offset + start : offset + end] if qkv_format == "thd" else ref_logits[index, start:end]
        )
        offset += sample["total"]
        tokens = batch["unconcat_tokens"][index][sample["total"] - sample["response"] : sample["total"]]
        logp = resp_logits.float().log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        logq = batch["rollout_log_probs"][index].float()
        adv = batch["advantages"][index].float()
        mask = sample["mask"].bool()
        log_w = torch.where(mask, logp - logq, torch.zeros_like(logp))
        pg_i = torch.where(mask, -adv * log_w.exp(), torch.zeros_like(logp))
        kl_i = torch.where(mask, 0.5 * log_w.square(), torch.zeros_like(logp))
        denom = 1.0 if per_token else mask.float().sum().clamp_min(1.0)
        expected_pg = expected_pg + pg_i.sum() / denom
        expected_kl = expected_kl + kl_i.sum() / denom
    expected_loss = expected_pg + beta * expected_kl
    expected_loss.backward()

    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(logits.grad, ref_logits.grad)
    torch.testing.assert_close(metrics["loss"], loss.detach())
    torch.testing.assert_close(metrics["pg_loss"], expected_pg.detach())
    torch.testing.assert_close(metrics["rk_kl_loss"], expected_kl.detach())
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert all(not value.requires_grad for value in metrics.values())
    for required_key in (
        "rk_weight_mean",
        "rk_weight_sq_mean",
        "rk_weight_frac_gt_2",
        "rk_approx_kl",
        "rk_bernoulli_kl",
        "train_rollout_kl",
        "train_rollout_logprob_abs_diff",
        "train_rollout_logprob_abs_diff_max",
    ):
        assert required_key in metrics
