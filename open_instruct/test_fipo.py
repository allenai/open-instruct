"""CPU tests for FIPO, with trainer integration checks when training dependencies are installed."""

import math
import random
import unittest
from importlib.util import find_spec
from itertools import product
from unittest.mock import MagicMock, patch

import torch
from parameterized import parameterized

from open_instruct import fipo

HAS_TRAINER = all(find_spec(name) is not None for name in ("deepspeed", "olmo_core", "ray"))
if HAS_TRAINER:
    from open_instruct import data_types, grpo_utils, model_utils, olmo_core_train_modules, utils
    from open_instruct.rl_utils import masked_mean

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
CHUNKS = (1, 2, 3, 7, 16, 64, 128, 256)
GAMMAS = (0.0, 0.5, 0.95, 2 ** (-1 / 32), 1.0)
INVALID_NUMBERS = (True, False, "1", math.nan, math.inf, -math.inf)


def _matrix_reference(values, mask, gamma, participation=None):
    """Direct quadratic sum, materializing only a strip of the matrix for long sequences."""
    length = values.size(1)
    active = mask > 0
    sources = active if participation is None else active & (participation > 0)
    delta = values.double().masked_fill(~sources, 0)
    result = torch.empty_like(delta)
    if length == 0:
        return result
    powers = torch.pow(gamma, torch.arange(length, dtype=torch.float64))
    # Each row shifts the powers by one token, filling the prefix with zeros.
    padded = torch.cat([powers.new_zeros(length - 1), powers])
    rows = padded.unfold(0, length, 1)
    for start in range(0, length, 256):
        end = min(length, start + 256)
        kernel = rows[length - end : length - start].flip(0)
        result[:, start:end] = delta @ kernel.T
    return result.masked_fill(~active, 0)


def _packed_reference(values, mask, gamma, participation, docs):
    """Evaluate each contiguous run independently, including repeated document IDs."""
    result = torch.empty_like(values, dtype=torch.float64)
    for row, ids in enumerate(docs):
        boundaries = (ids[1:] != ids[:-1]).nonzero().flatten().add(1).tolist()
        for start, end in zip([0, *boundaries], [*boundaries, len(ids)]):
            index = (slice(row, row + 1), slice(start, end))
            result[index] = _matrix_reference(values[index], mask[index], gamma, participation[index])
    return result


def _invalid_parameters():
    for key in vars(fipo.FIPOConfig()):
        if key != "kl_mode":
            for value in INVALID_NUMBERS:
                yield key, value
    for key, values in {
        "gamma": (-0.1, 1.01, None),
        "alpha": (-1, None),
        "kl_mode": ("k4", "", None, 0),
        "clip_low": (-0.1, 1.3),
        "clip_high": (-1, 0, 0.9),
        "max_future_kl": (-1, 0, None),
        "dual_clip": (0, 1, -2),
        "safety_threshold": (0, -1),
        "safety_min_weight": (-0.1, 1.01, None),
        "chunk_size": (0, -1, 1.0, 1.5, None),
    }.items():
        for value in values:
            yield key, value


class TestFIPOConfig(unittest.TestCase):
    def test_validation(self):
        for key, value in _invalid_parameters():
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(ValueError, key):
                    fipo.FIPOConfig(**{key: value})
                with self.assertRaisesRegex(ValueError, key):
                    fipo.validate_fipo_params(**(vars(fipo.FIPOConfig()) | {key: value}))
        fipo.FIPOConfig(clip_low=0, clip_high=None, dual_clip=None, safety_threshold=None, safety_min_weight=0)
        fipo.FIPOConfig(clip_low=1, clip_high=1, safety_min_weight=1)

    def test_half_life(self):
        self.assertAlmostEqual(fipo.gamma_from_half_life(32), 0.9785720620877001)
        self.assertAlmostEqual(fipo.gamma_from_half_life(7.5) ** 7.5, 0.5)
        for bad in (*INVALID_NUMBERS, 0, -1, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "half_life"):
                fipo.gamma_from_half_life(bad)

    def test_scan_validation(self):
        x = torch.ones(1, 2)
        for key, bad in _invalid_parameters():
            if key in ("gamma", "chunk_size"):
                with self.subTest(key=key, value=bad), self.assertRaisesRegex(ValueError, key):
                    fipo.compute_discounted_future_kl(x, x, **({"gamma": 0.95} | {key: bad}))
        with self.assertRaisesRegex(ValueError, "2D"):
            fipo.compute_discounted_future_kl(x[0], x[0], 0.5)
        for key in ("response_mask", "participation_mask", "doc_ids"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                fipo.compute_discounted_future_kl(x, gamma=0.5, **({"response_mask": x} | {key: x.T}))

    def test_influence_validation(self):
        x = torch.ones(2, 3)
        tensors = dict.fromkeys(("new_logprobs", "old_logprobs", "advantages", "ratio", "response_mask", "doc_ids"), x)
        config = fipo.FIPOConfig()
        for key in tensors:
            with self.subTest(key=key), self.assertRaises(ValueError):
                fipo.compute_fipo_influence(**(tensors | {key: x[0]}), config=config)
        config.chunk_size = False
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            fipo.compute_fipo_influence(**tensors, config=config)


class TestFutureKL(unittest.TestCase):
    @parameterized.expand(list(product(GAMMAS, CHUNKS)))
    def test_matrix_parity(self, gamma, chunk):
        generator = torch.Generator().manual_seed(451)
        values = torch.randn(4, 41, generator=generator, dtype=torch.float64)
        mask = torch.rand(values.shape, generator=generator) > 0.6
        mask[0] = True
        mask[1] = False
        mask[2] = (torch.arange(41) % 9) < 4
        participation = torch.rand(values.shape, generator=generator) > 0.3
        participation[0] = True
        for dtype in (torch.float32, torch.float64):
            delta = values.to(dtype)
            actual = fipo.compute_discounted_future_kl(delta, mask, gamma, participation, chunk_size=chunk)
            expected = _matrix_reference(delta, mask, gamma, participation)
            torch.testing.assert_close(
                actual.double(), expected, rtol=0, atol=1e-12 if dtype == torch.float64 else 1e-5
            )

    @parameterized.expand([(0, 0), (0, 5), (3, 0), (1, 1)])
    def test_edge_shapes(self, batch, length):
        for dtype, gamma in product(DTYPES, (0.0, 1e-300, 1 - 1e-8, 1.0)):
            x = torch.ones(batch, length, dtype=dtype)
            result = fipo.compute_discounted_future_kl(x, x, gamma, doc_ids=x)
            torch.testing.assert_close(result, x if dtype == torch.float64 else x.float())

    def test_extreme_discounts_packed(self):
        docs = torch.tensor([[1, 1, 2, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]])
        mask = docs > 0
        mask[1] = False
        values = torch.tensor([[0, 1, 8, 2, 4, 0, 0], [0] * 7], dtype=torch.float64).masked_fill(~mask, math.nan)
        for gamma, chunk in product((0.0, 1e-300, 1 - 1e-8, 1.0), (1, 3, 128)):
            actual = fipo.compute_discounted_future_kl(values, mask, gamma, doc_ids=docs, chunk_size=chunk)
            expected = _packed_reference(values, mask, gamma, mask, docs)
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=0)

    @parameterized.expand([(4096,), (8192,)])
    def test_long_context(self, length):
        generator = torch.Generator().manual_seed(length)
        values = torch.randn(1, length, generator=generator) * 0.05
        mask = torch.rand(1, length, generator=generator) > 0.2
        for gamma in GAMMAS:
            expected = _matrix_reference(values, mask, gamma)
            for dtype, atol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
                with self.subTest(gamma=gamma, dtype=dtype):
                    actual = fipo.compute_discounted_future_kl(values.to(dtype), mask, gamma)
                    torch.testing.assert_close(actual.double(), expected, rtol=0, atol=atol)

    @parameterized.expand([(chunk,) for chunk in CHUNKS])
    def test_packed_documents_and_tool_gaps(self, chunk):
        docs = torch.tensor([[1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 0, 0]])
        mask = torch.tensor([[1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0]])
        values = torch.tensor([[1, 8, 8, 4, 8, 16, 8, 32, 64, 128, 8, 8]], dtype=torch.float64)
        packed = fipo.compute_discounted_future_kl(values, mask, 0.5, doc_ids=docs, chunk_size=chunk)
        independent = torch.cat(
            [
                fipo.compute_discounted_future_kl(v, m, 0.5, chunk_size=chunk)
                for v, m in zip(values.split([5, 3, 2, 2], dim=1), mask.split([5, 3, 2, 2], dim=1))
            ],
            dim=1,
        )
        self.assertTrue(torch.equal(packed, independent))
        self.assertEqual(packed[0, 0], 1 + 4 / 8 + 8 / 16)
        self.assertEqual(packed[0, 5], 16 + 32 / 4)

    def test_non_finite_excluded_sources(self):
        values = torch.tensor([[1.0, math.nan, math.inf, -math.inf, math.nan, math.inf, -math.inf, 2.0]])
        mask = torch.tensor([[1, 0, 0, 0, 1, 1, 1, 1]])
        participates = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 1]])
        for gamma in GAMMAS:
            actual = fipo.compute_discounted_future_kl(values, mask, gamma, participates, chunk_size=3)
            torch.testing.assert_close(
                actual.double(), _matrix_reference(values, mask, gamma, participates), atol=1e-6, rtol=0
            )

    def test_discount_near_one(self):
        values = torch.zeros(1, 8192)
        values[:, -1] = 1.0
        gamma = 1 - 1e-8
        expected = torch.pow(gamma, torch.arange(8191, -1, -1, dtype=torch.float64)).float()
        for chunk in (1, 3, 128):
            actual = fipo.compute_discounted_future_kl(values, torch.ones_like(values), gamma, chunk_size=chunk)
            torch.testing.assert_close(actual[0], expected, rtol=0, atol=1e-7)

    def test_kl_estimators(self):
        x = torch.tensor([[-20.0, -1.0, -1e-8, 0.0, 0.1, 1.0, 20.0]], dtype=torch.float64)
        self.assertTrue(torch.equal(fipo.compute_per_token_kl(x), x))
        for mode, expected in (("k2", x.square() / 2), ("k3", torch.expm1(-x) + x)):
            actual = fipo.compute_per_token_kl(x, mode)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue((actual >= 0).all())
        with self.assertRaisesRegex(ValueError, "kl_mode"):
            fipo.compute_per_token_kl(x, "unknown")


class TestInfluence(unittest.TestCase):
    @parameterized.expand([(1e5, None, 65504.0), (1e5, 1e100, 65504.0), (None, 1e100, 1.0)])
    def test_fp16_extreme_bounds(self, low, high, expected):
        x = torch.ones(1, 2, dtype=torch.float16)
        cfg = fipo.FIPOConfig(clip_low=low, clip_high=high)
        weight, metrics = fipo.compute_fipo_influence(x, x, x, x, torch.tensor([[True, False]]), cfg)
        self.assertEqual(weight.dtype, torch.float16)
        self.assertTrue(torch.isfinite(weight).all())
        torch.testing.assert_close(weight, x.new_tensor([[expected, 1.0]]))
        torch.testing.assert_close(metrics["fipo/influence_weight_avg"], weight.float())

    def test_extreme_finite_scale_and_log_limit(self):
        new = torch.tensor([[-1.0, 0.0, 1.0]])
        x = torch.ones_like(new)
        cfg = fipo.FIPOConfig(gamma=0, alpha=1e100, max_future_kl=1e100, clip_low=None)
        weight, _ = fipo.compute_fipo_influence(new, torch.zeros_like(new), x, x, x, cfg)
        torch.testing.assert_close(weight, torch.tensor([[0.0, 1.0, 1.2]]))

    @parameterized.expand([(str(dtype), dtype) for dtype in DTYPES])
    def test_dtype_detachment_and_overflow(self, _name, dtype):
        new = torch.full((2, 32), 100.0, dtype=dtype, requires_grad=True)
        old = torch.zeros_like(new, requires_grad=True)
        ratio = torch.ones_like(new, requires_grad=True)
        mask = torch.ones_like(new, dtype=torch.bool)
        mask[:, -1] = False
        cfg = fipo.FIPOConfig(gamma=1, max_future_kl=100, clip_low=None, clip_high=None)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            weight, metrics = fipo.compute_fipo_influence(new, old, ratio, ratio, mask, cfg)
        self.assertEqual(weight.dtype, dtype)
        self.assertEqual(set(metrics), set(fipo.FIPO_LOSS_STAT_KEYS[:-1]))
        self.assertEqual(metrics["fipo/future_kl_avg"][0, 0], 20 * 31)
        self.assertEqual(weight[0, -1], 1)
        self.assertGreater(weight[0, 0], 1)
        for value in (weight, *metrics.values()):
            self.assertFalse(value.requires_grad)
            self.assertTrue(torch.isfinite(value).all())

    def test_safety(self):
        ratio = torch.tensor([[2.5, 2.5, 2.5, 2.0, 2.5, 2.5]])
        adv = torch.tensor([[-1, 0, 1, -1, -1, -1]])
        new = torch.tensor([[1.0, 1.0, 1.0, 1.0, -2.0, 1.0]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 0]])
        cfg = fipo.FIPOConfig(gamma=0, clip_low=None)
        weight, metrics = fipo.compute_fipo_influence(new, torch.zeros_like(new), ratio, adv, mask, cfg)
        torch.testing.assert_close(weight, torch.tensor([[1.0, 1.2, 1.2, 1.2, 0.8, 1.0]]))
        torch.testing.assert_close(metrics["fipo/safety_keep_ratio"], torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0, 1.0]]))

    @parameterized.expand(
        [
            (None, None, [0.5, 1, 2], [0, 0, 0]),
            (1, None, [1, 1, 2], [1, 0, 0]),
            (None, 1.2, [0.5, 1, 1.2], [0, 0, 1]),
            (1, 1.2, [1, 1, 1.2], [1, 0, 1]),
        ]
    )
    def test_clipping(self, low, high, expected, clipped):
        ratio = torch.tensor([[0.5, 1.0, 2.0]])
        cfg = fipo.FIPOConfig(gamma=0, clip_low=low, clip_high=high)
        weight, metrics = fipo.compute_fipo_influence(ratio.log(), torch.zeros_like(ratio), ratio, ratio, ratio, cfg)
        torch.testing.assert_close(weight, torch.tensor([expected]).float())
        torch.testing.assert_close(metrics["fipo/clipfrac_avg"], torch.tensor([clipped]).float())

    def test_participation_and_masked_inputs(self):
        new = torch.tensor([[1.0, 2.0, math.nan, 4.0, math.inf, -math.inf]])
        mask = torch.isfinite(new)
        ratio = torch.tensor([[3.0, 3.1, math.nan, 1.0, math.inf, -math.inf]])
        old = torch.where(mask, 0.0, new)
        cfg = fipo.FIPOConfig(gamma=1, alpha=0)
        weight, metrics = fipo.compute_fipo_influence(new, old, ratio, new, mask, cfg)
        torch.testing.assert_close(weight, torch.ones_like(new))
        torch.testing.assert_close(metrics["fipo/future_kl_avg"], torch.tensor([[5.0, 4.0, 0.0, 4.0, 0.0, 0.0]]))
        torch.testing.assert_close(metrics["fipo/participating_frac"], torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]))
        for value in metrics.values():
            self.assertTrue(torch.isfinite(value).all())

    def test_seeded_packed_reference(self):
        rng = random.Random(903)
        generator = torch.Generator().manual_seed(903)
        for trial in range(60):
            shape = (rng.randint(1, 4), rng.randint(1, 65))
            dtype = rng.choice(DTYPES)
            mask = torch.rand(shape, generator=generator) > rng.random()
            docs = (torch.rand(shape, generator=generator) < 0.15).cumsum(1) % 3
            new, old, adv = torch.randn((3, *shape), generator=generator).to(dtype)
            ratio = (new - old).exp()
            cfg = fipo.FIPOConfig(
                gamma=rng.choice(GAMMAS),
                alpha=rng.random(),
                kl_mode=rng.choice(fipo.VALID_FIPO_KL_MODES),
                clip_low=rng.choice([None, 0.5, 1.0]),
                clip_high=rng.choice([1.1, 1.5, 2.0]),
                dual_clip=rng.choice([None, 1.5, 3.0]),
                safety_threshold=rng.choice([None, 1.2, 2.0]),
                safety_min_weight=rng.random(),
                chunk_size=rng.choice(CHUNKS),
            )
            with self.subTest(trial=trial, config=cfg, dtype=dtype):
                weight, metrics = fipo.compute_fipo_influence(new, old, ratio, adv, mask, cfg, docs)
                x = (new.double() - old.double()).clamp(-20, 20)
                delta = {"k1": x, "k2": x.square() / 2, "k3": torch.expm1(-x) + x}[cfg.kl_mode]
                participants = mask if cfg.dual_clip is None else mask & (ratio.double() <= cfg.dual_clip)
                future = _packed_reference(delta, mask, cfg.gamma, participants, docs)
                expected = (cfg.alpha * future).clamp(-20, 20).exp().clamp(cfg.clip_low, cfg.clip_high)
                if cfg.safety_threshold is not None:
                    safety = (adv < 0) & (ratio.double() > cfg.safety_threshold)
                    expected = torch.where(safety, expected.clamp(cfg.safety_min_weight, 1), expected)
                expected = expected.masked_fill(~mask, 1)
                tol = 1e-12 if dtype == torch.float64 else 1e-5
                torch.testing.assert_close(metrics["fipo/future_kl_avg"].double(), future, atol=tol, rtol=tol)
                torch.testing.assert_close(metrics["fipo/influence_weight_avg"].double(), expected, atol=tol, rtol=tol)
                torch.testing.assert_close(weight, expected.to(dtype))
                self.assertTrue(torch.isfinite(weight).all())
                self.assertTrue(((weight >= 0) & (weight <= cfg.clip_high)).all())


@unittest.skipUnless(HAS_TRAINER, "Requires the GRPO training dependencies")
class TestGRPOIntegration(unittest.TestCase):
    def setUp(self):
        self.config = grpo_utils.GRPOExperimentConfig(loss_fn=grpo_utils.GRPOLossType.fipo)
        self.ratio = torch.tensor([[0.5, 1.1, 2.0, 3.0, 4.0, 4.0]], dtype=torch.float64)
        self.adv = torch.tensor([[-1.0, 2.0, 1.0, -2.0, -2.0, 1.0]], dtype=torch.float64)
        self.mask = torch.ones_like(self.ratio, dtype=torch.bool)
        self.old = torch.zeros_like(self.ratio)
        self.new = self.ratio.log()
        self.ones = torch.ones_like(self.ratio)

    def test_config_and_cli(self):
        defaults = grpo_utils.GRPOExperimentConfig()
        self.assertEqual(defaults.loss_fn, grpo_utils.GRPOLossType.dapo)
        self.assertEqual(fipo.FIPOConfig.from_grpo_config(defaults), fipo.FIPOConfig())
        with self.assertRaisesRegex(ValueError, "gamma"):
            fipo.FIPOConfig.from_grpo_config(MagicMock(spec=grpo_utils.GRPOExperimentConfig))
        for key, value in _invalid_parameters():
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                grpo_utils.GRPOExperimentConfig(loss_fn=grpo_utils.GRPOLossType.fipo, **{f"fipo_{key}": value})
        parser = utils.ArgumentParserPlus((grpo_utils.GRPOExperimentConfig,))
        (parsed,) = parser.parse_args_into_dataclasses(
            ["--loss_fn", "fipo", "--fipo_kl_mode", "k3", "--fipo_gamma", "0.9", "--fipo_clip_low", "0.5"]
        )
        self.assertEqual(parsed.loss_fn, grpo_utils.GRPOLossType.fipo)
        self.assertEqual(
            fipo.FIPOConfig.from_grpo_config(parsed), fipo.FIPOConfig(gamma=0.9, kl_mode="k3", clip_low=0.5)
        )

    def test_sequence_parallel_size(self):
        loss_fn = grpo_utils.GRPOLossType.fipo
        cfg = grpo_utils.GRPOExperimentConfig(loss_fn=loss_fn, sequence_parallel_size=1)
        self.assertEqual(cfg.loss_fn, loss_fn)
        for size in (0, 2, 4):
            with (
                self.subTest(size=size),
                self.assertRaisesRegex(ValueError, "FIPO requires sequence_parallel_size == 1"),
            ):
                grpo_utils.GRPOExperimentConfig(loss_fn=loss_fn, sequence_parallel_size=size, deepspeed_stage=3)

    def test_estimator_parity(self):
        expected = model_utils.estimate_kl(self.new, self.ratio)
        for index, mode in enumerate(fipo.VALID_FIPO_KL_MODES):
            self.assertTrue(torch.equal(fipo.compute_per_token_kl(self.new, mode), expected[index]))

    @parameterized.expand([("dapo",), ("cispo",)])
    def test_existing_losses_unchanged(self, loss_fn):
        cfg = grpo_utils.GRPOExperimentConfig(loss_fn=loss_fn)
        rho = torch.tensor([[0.0, 1.0, 0.5, 1.0, 0.0, 2.0]])
        args = (self.new, self.ratio, self.adv, self.old, cfg, rho)
        metrics = {}
        # Freeze the pre-FIPO formulas so a change in shared post-processing also fails this test.
        upper = 1.0 + cfg.clip_higher
        if loss_fn == "dapo":
            unclipped = -self.adv * self.ratio
            clipped = -self.adv * self.ratio.clamp(1.0 - cfg.clip_lower, upper)
            policy = torch.max(unclipped, clipped)
            fraction = (clipped > unclipped).float()
        else:
            policy = -self.adv * self.ratio.detach().clamp(max=upper) * self.new
            fraction = (self.ratio > upper).float()
        kl = model_utils.estimate_kl((self.new - self.old).clamp(-40, 40), self.ratio)[cfg.kl_estimator]
        baseline = (policy * rho, fraction * (rho != 0), kl)
        extended = grpo_utils.compute_grpo_loss(
            *args, old_logprobs=self.old, response_mask=~self.mask, doc_ids=self.ones, fipo_metrics_out=metrics
        )
        self.assertEqual(metrics, {})
        stats = grpo_utils.create_loss_stats(
            1, self.new.device, include_fipo=cfg.loss_fn == grpo_utils.GRPOLossType.fipo
        )
        result = grpo_utils.compute_metrics_from_loss_stats(stats, torch.ones(1))
        self.assertFalse(any(key.startswith("fipo/") for key in result))
        for x, y in zip(baseline, extended):
            self.assertTrue(torch.equal(x, y))

    @parameterized.expand([(None,), (3.0,)])
    def test_exact_dapo_recovery(self, dual_clip):
        self.config.fipo_alpha = 0
        self.config.fipo_dual_clip = dual_clip
        ratio = self.ratio if dual_clip is None else self.ratio.clamp(max=dual_clip)
        self.mask[0, 1] = False
        args = (ratio.log(), ratio, self.adv, self.old)
        baseline = grpo_utils.compute_grpo_loss(*args, grpo_utils.GRPOExperimentConfig(), self.ones)
        actual = grpo_utils.compute_grpo_loss(
            *args, self.config, self.ones, old_logprobs=self.old, response_mask=self.mask
        )
        for x, y in zip(baseline, actual):
            self.assertTrue(torch.equal(x[self.mask], y[self.mask]))

    def test_dual_clip(self):
        self.config.fipo_alpha = 0
        metrics = {}
        loss, clipfrac, _ = grpo_utils.compute_grpo_loss(
            self.new,
            self.ratio,
            self.adv,
            None,
            self.config,
            self.ones,
            old_logprobs=self.old,
            response_mask=self.mask,
            fipo_metrics_out=metrics,
        )
        expected = torch.tensor([[0.8, -2.2, -1.272, 6.0, 6.0, -1.272]], dtype=torch.float64)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(clipfrac, torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 1.0]]))
        torch.testing.assert_close(metrics["fipo/dual_clipfrac_avg"], torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]]))

    @parameterized.expand(list(product(("tis", "icepop", "vaco"), range(4))))
    def test_rho_and_reference_kl(self, correction, estimator):
        cfg = self.config
        cfg.kl_estimator = estimator
        if correction != "tis":
            cfg.rho_mask_upper_bound = 2.0
        cfg.rho_mask_tv_divergence = correction == "vaco"
        vllm = -torch.tensor([[4.0, 1.0, 8.0, 1.0, 4.0, 8.0]], dtype=torch.float64).log()
        rho = grpo_utils.compute_rho_correction(self.old, vllm, self.mask, self.adv, cfg)
        expected_rho = {"tis": [2, 1, 2, 1, 2, 2], "icepop": [0, 1, 0, 1, 0, 0], "vaco": [2, 1, 0, 1, 2, 0]}[
            correction
        ]
        self.assertTrue(torch.equal(rho.weights, torch.tensor([expected_rho])))
        ref = self.old - 0.1
        args = (self.new, self.ratio, self.adv)
        inputs = {"old_logprobs": self.old, "response_mask": self.mask}
        unweighted, clip, _ = grpo_utils.compute_grpo_loss(*args, None, cfg, self.ones, **inputs)
        loss, fraction, kl = grpo_utils.compute_grpo_loss(*args, ref, cfg, rho.weights, **inputs)
        self.assertTrue(torch.equal(loss, unweighted * rho.weights))
        self.assertTrue(torch.equal(fraction, clip * (rho.weights != 0)))
        self.assertTrue(torch.equal(kl, model_utils.estimate_kl(self.new - ref, self.ratio)[estimator]))

    def test_weighted_metrics(self):
        device = torch.device("cpu")
        default = grpo_utils.create_loss_stats(3, device)
        disabled = grpo_utils.create_loss_stats(3, device, include_fipo=False)
        stats = grpo_utils.create_loss_stats(3, device, include_fipo=True)
        self.assertEqual(default.keys(), disabled.keys())
        self.assertEqual(stats.keys() - default.keys(), set(fipo.FIPO_LOSS_STAT_KEYS))
        counts = torch.tensor([2.0, 6.0, 0.0])
        for idx, count in enumerate(counts):
            mask = torch.arange(self.ratio.size(1))[None, :] < count
            metrics = {}
            pg, clipfrac, kl = grpo_utils.compute_grpo_loss(
                self.new,
                self.ratio,
                self.adv,
                self.old,
                self.config,
                self.ones,
                old_logprobs=self.old,
                response_mask=mask,
                fipo_metrics_out=metrics,
            )
            self.assertEqual(set(metrics), set(fipo.FIPO_LOSS_STAT_KEYS))
            metrics["fipo/unknown"] = self.ones
            grpo_utils.populate_sample_loss_stats(
                stats,
                idx,
                pg,
                clipfrac,
                self.ratio,
                (pg + kl).sum(),
                mask,
                self.new,
                self.old,
                None,
                self.config,
                fipo_metrics=metrics,
            )
            for key in fipo.FIPO_LOSS_STAT_KEYS:
                expected = metrics[key][mask].mean().float().item() if count else 0.0
                self.assertEqual(stats[key][idx].item(), expected)
        result = grpo_utils.compute_metrics_from_loss_stats(stats, counts)
        for key in fipo.FIPO_LOSS_STAT_KEYS:
            self.assertEqual(result[key], (0.25 * stats[key][0] + 0.75 * stats[key][1]).item())

    def test_missing_inputs(self):
        for key in ("old_logprobs", "response_mask"):
            inputs = {"old_logprobs": self.old, "response_mask": self.mask}
            del inputs[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                grpo_utils.compute_grpo_loss(self.new, self.ratio, self.adv, None, self.config, self.ones, **inputs)

    def test_policy_gradient(self):
        # Perturb the ratio independently of the fixed policy shifts. Avoid clipping boundaries.
        ratio = torch.tensor([[0.5, 1.1, 1.5, 1.7, 4.0, 4.0]], dtype=torch.float64, requires_grad=True)
        new = ratio.detach().log().requires_grad_()
        old = self.old.requires_grad_()
        self.config.fipo_gamma = 0

        def policy_loss(r):
            return grpo_utils.compute_grpo_loss(
                new, r, self.adv, None, self.config, self.ones, old_logprobs=old, response_mask=self.mask
            )[0]

        self.assertTrue(torch.autograd.gradcheck(policy_loss, (ratio,)))
        policy_loss(ratio).sum().backward()
        self.assertIsNone(new.grad)
        self.assertIsNone(old.grad)
        torch.testing.assert_close(ratio.grad, torch.tensor([[0.0, -2.2, 0.0, 2.4, 0.0, 0.0]], dtype=torch.float64))

    def test_coupled_stop_gradient(self):
        self.config.fipo_gamma = 0.5
        new = torch.tensor([[-0.9375, -0.875, -1.125]], dtype=torch.float64, requires_grad=True)
        old = torch.full_like(new, -1.0)
        ratio = torch.exp(new - old)
        adv = torch.full_like(new, 2.0)
        rho = torch.full_like(new, 0.75)
        pg, _, _ = grpo_utils.compute_grpo_loss(
            new, ratio, adv, None, self.config, rho, old_logprobs=old, response_mask=torch.ones_like(new)
        )
        pg[0, 0].backward()
        # Neither clip is active. All three shifts affect the weight, but only r_0 is differentiated.
        weight = math.exp(0.0625 + 0.5 * 0.125 - 0.5**2 * 0.125)
        expected = -2.0 * 0.75 * weight * math.exp(0.0625)
        self.assertAlmostEqual(new.grad[0, 0].item(), expected, places=14)
        self.assertEqual(new.grad[0, 1:].count_nonzero().item(), 0)

    @parameterized.expand([(str(dtype), dtype) for dtype in DTYPES])
    def test_overflowing_ratio_has_zero_clipped_gradient(self, _name, dtype):
        old = torch.full((1, 3), -1000.0, dtype=dtype)
        new = torch.zeros_like(old, requires_grad=True)
        ratio = fipo.compute_policy_ratio(new - old)
        self.assertTrue(torch.isfinite(ratio.square()).all())
        adv = new.new_tensor([[-1.0, 1.0, 0.0]])
        ones = torch.ones_like(new)
        pg, _, _ = grpo_utils.compute_grpo_loss(new, ratio, adv, None, self.config, ones, old, ones)
        pg.sum().backward()
        self.assertEqual(pg[0, 0].item(), self.config.fipo_dual_clip)
        self.assertTrue(torch.isfinite(pg).all())
        self.assertTrue(torch.equal(new.grad, torch.zeros_like(new)))

    def test_two_epochs_packed_step(self):
        cfg = grpo_utils.GRPOExperimentConfig(loss_fn=grpo_utils.GRPOLossType.fipo, num_epochs=2, fipo_gamma=0.5)
        attention_masks = torch.tensor([[1, 1, 1, 2, 2, 0]])
        docs = attention_masks[:, 1:]
        masks = [torch.tensor([[True, True, False, True, False]]), torch.tensor([[True, False, False, False, False]])]
        counts = torch.stack([mask.sum() for mask in masks]).float()
        old_cache = [None, None]
        stats = grpo_utils.create_loss_stats(2, docs.device, include_fipo=True)
        shifts = torch.tensor([[0.0625, 0.125, 0.0, 0.5, 0.0], [1.5, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
        baseline = torch.full_like(shifts[:1], -2.0)
        for epoch in range(cfg.num_epochs):
            for i, mask in enumerate(masks):
                # Simulate an update without modifying the first epoch's cached policy in place.
                new = grpo_utils.mask_logprobs(baseline + epoch * shifts[i : i + 1], mask).requires_grad_()
                ref = grpo_utils.mask_logprobs(baseline, mask)
                vllm = grpo_utils.mask_logprobs(baseline - math.log(1.5), mask)
                old = grpo_utils.resolve_old_logprob(
                    old_cache, i, epoch, cfg.num_mini_batches, cfg.use_vllm_logprobs, vllm, new
                )
                self.assertFalse(old.requires_grad)
                self.assertTrue(torch.equal(old, ref))
                adv = torch.full_like(new, 1.0 if i == 0 else -1.0)
                ratio = fipo.compute_policy_ratio(new - old)
                self.assertTrue(torch.equal(ratio, (new - old).exp()))
                rho = grpo_utils.compute_rho_correction(old, vllm, mask, adv, cfg)
                metrics = {}
                pg, clip, kl = grpo_utils.compute_grpo_loss(
                    new, ratio, adv, ref, cfg, rho.weights, old, mask, docs, metrics
                )
                loss = masked_mean(pg + cfg.beta * kl, mask, denominator=counts.sum().item())
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(new.grad).all())
                self.assertEqual(new.grad[~mask].count_nonzero().item(), 0)
                if i == 0:
                    # The second document's 0.5 shift must never reach the first two tokens.
                    expected = epoch * new.new_tensor([[0.125, 0.125, 0.0, 0.5, 0.0]])
                    self.assertTrue(torch.equal(metrics["fipo/future_kl_avg"], expected))
                    self.assertAlmostEqual(pg[0, 0].item(), -1.5 * math.exp(epoch * (0.0625 + 0.125)))
                grpo_utils.populate_sample_loss_stats(
                    stats,
                    i,
                    pg,
                    clip,
                    ratio,
                    loss,
                    mask,
                    new,
                    ref,
                    None,
                    cfg,
                    rho_metrics=rho.metrics,
                    fipo_metrics=metrics,
                )
            result = grpo_utils.compute_metrics_from_loss_stats(stats, counts)
            # Both trainers reuse the same sample slots, reporting the most recent epoch.
            expected_metrics = {
                "fipo/future_kl_avg": epoch * 0.1875,
                "fipo/influence_weight_avg": (2 * math.exp(epoch * 0.125) + 2 + 0.2 * epoch) / 4,
                "fipo/clipfrac_avg": epoch / 4,
                "fipo/safety_keep_ratio": 1 - epoch / 4,
                "fipo/participating_frac": 1 - epoch / 4,
                "fipo/dual_clipfrac_avg": epoch / 4,
            }
            self.assertEqual({k for k in result if k.startswith("fipo/")}, set(expected_metrics))
            for key, value in expected_metrics.items():
                self.assertAlmostEqual(result[key], value, delta=1e-7, msg=key)
            self.assertEqual(result["val/rho_weight"], 1.5)

    @parameterized.expand([(None,), (0,), (1,), (2,), (3,)])
    def test_inactive_nonfinite_gradients(self, estimator):
        self.mask[0, 3:] = False
        self.ratio[0, 3:] = torch.tensor([math.nan, math.inf, -math.inf])
        ratio = self.ratio.requires_grad_()
        new = torch.where(self.mask, self.new, ratio.detach()).requires_grad_()
        old = torch.where(self.mask, self.old, ratio.detach())
        adv = torch.where(self.mask, self.adv, ratio.detach())
        rho = torch.where(self.mask, self.ones, ratio.detach())
        ref = old if estimator is not None else None
        if estimator is not None:
            self.config.kl_estimator = estimator
        pg, clip, kl = grpo_utils.compute_grpo_loss(
            new, ratio, adv, ref, self.config, rho, old_logprobs=old, response_mask=self.mask
        )
        (pg + self.config.beta * kl).sum().backward()
        checked = [pg, clip, kl, ratio.grad]
        if ref is not None:
            checked.append(new.grad)
        for x in checked:
            self.assertTrue(torch.isfinite(x).all())
            self.assertEqual(x[~self.mask].count_nonzero(), 0)
        stats = grpo_utils.create_loss_stats(1, new.device, include_fipo=True)
        grpo_utils.populate_sample_loss_stats(
            stats, 0, pg, clip, ratio, pg.sum(), self.mask, new, ref, None, self.config
        )
        for value in stats.values():
            self.assertTrue(torch.isfinite(value).all())

    @parameterized.expand([("fipo", 0), ("fipo", 2), ("dapo", 2), ("cispo", 2)])
    def test_core_rank_metrics(self, loss_fn, tokens):
        # Run the real training loop on CPU, simulating a second rank in the two SUM collectives.
        module = MagicMock()
        module.device = torch.device("cpu")
        module.grpo_config = grpo_utils.GRPOExperimentConfig(loss_fn=loss_fn, load_ref_policy=False, beta=0.0)
        module.scheduler = None
        module._grad_norms = []
        docs = torch.tensor([[1, 1, 1, 2, 2, 0]])
        mask = torch.tensor([[False, True, False, False, True, False]]) & (tokens > 0)
        batch = data_types.CollatedBatchData(
            query_responses=[docs],
            attention_masks=[docs],
            position_ids=[docs],
            advantages=[docs.float()],
            response_masks=[mask],
            vllm_logprobs=[torch.zeros_like(docs, dtype=torch.float32)],
        )
        new = torch.zeros(1, 5, requires_grad=True)
        stats = grpo_utils.create_loss_stats(1, new.device, include_fipo=loss_fn == "fipo")
        keys = sorted([*stats, "val/ratio_var"])
        remote_tokens = tokens * 3

        def reduce_sum(tensor, op, group):
            self.assertIs(group, module.trainer.dp_process_group)
            self.assertEqual(op, torch.distributed.ReduceOp.SUM)
            self.assertEqual(tensor[0].item(), tokens)
            tensor[0] += remote_tokens
            if tensor.numel() > 1:
                self.assertEqual(tensor.numel(), 1 + len(keys))
                for i, key in enumerate(keys, start=1):
                    if key.startswith("fipo/"):
                        tensor[i] += remote_tokens * 0.5

        with (
            patch.object(grpo_utils, "forward_for_logprobs", return_value=(new, None)),
            patch.object(torch.distributed, "get_world_size", return_value=2),
            patch.object(torch.distributed, "all_reduce", side_effect=reduce_sum) as reduce,
        ):
            olmo_core_train_modules.GRPOTrainModule.train_batch(module, {"batch": batch})
        self.assertEqual(reduce.call_count, 2)
        self.assertTrue(torch.isfinite(new.grad).all())
        logged = {call.args[0]: call.args[1] for call in module.record_metric.call_args_list}
        actual = {k: v for k, v in logged.items() if k.startswith("fipo/")}
        expected = {}
        if loss_fn == "fipo":
            for key in fipo.FIPO_LOSS_STAT_KEYS:
                local = float(
                    key in {"fipo/influence_weight_avg", "fipo/safety_keep_ratio", "fipo/participating_frac"}
                )
                expected[key] = 0.25 * local + 0.75 * 0.5 if tokens else 0.0
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
