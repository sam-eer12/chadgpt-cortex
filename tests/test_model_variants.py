
import unittest
import torch
from model.config import MODEL_CONFIGS
from model.build_model import build_model
from model.adaptive_cortex_model import AdaptiveCortexModel
from model.mixture_of_experts import MixtureOfExperts


class TestModelVariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.randint(36, (2, 8))
        self.small = {"emb_dim": 16, "n_heads": 4, "n_kv_heads": 2, "context_length": 24}

    def test_all_variants_exact_cache(self):
        for model_id, cfg in MODEL_CONFIGS.items():
            cfg = dict(cfg, **self.small)
            if model_id in ("M7", "M8"):
                cfg.update(T=2, depth_options=(1, 2))
            model = build_model(model_id, cfg).eval()
            with self.subTest(model=model_id), torch.no_grad():
                kwargs = {"plan_ids": [0, 1]} if isinstance(model, AdaptiveCortexModel) else {}
                expected, _ = model(self.x, **kwargs)
                first, cache = model(self.x[:, :5], **kwargs)
                last, _ = model(self.x[:, 5:], past_key_values=cache, start_pos=5)
                torch.testing.assert_close(torch.cat([first, last], dim=1), expected, atol=1e-5, rtol=1e-4)

    def test_M2_sparse_experts(self):
        moe = MixtureOfExperts(dict(MODEL_CONFIGS["M2"], **self.small))
        x = torch.randn(2, 8, self.small["emb_dim"])
        processed = []
        hooks = [expert.register_forward_hook(lambda m, inputs, out: processed.append(len(inputs[0])))
                 for expert in moe.experts]
        out = moe(x)
        self.assertEqual(sum(processed), 2 * 8 * moe.top_k)
        self.assertEqual(out.shape, x.shape)
        out.square().mean().backward()
        self.assertGreater(moe.router.weight.grad.abs().sum().item(), 0.0)
        for hook in hooks:
            hook.remove()

    def test_M3_independent_rings(self):
        model = build_model("M3", dict(MODEL_CONFIGS["M3"], **self.small)).eval()
        with torch.no_grad():
            x = model.tok_emb(self.x)
            before = model.run_grid(x, model.T, model.active_rings(), None, None, 0)
            model.rings[0][0].trf_blocks[0].ff.layers[2].bias.add_(torch.arange(self.small["emb_dim"]))
            after = model.run_grid(x, model.T, model.active_rings(), None, None, 0)
            torch.testing.assert_close(after[0, 1], before[0, 1], rtol=0, atol=0)
            self.assertGreater((after[0, 0] - before[0, 0]).abs().max().item(), 0.1)

    def test_M6_workspace_feedback_and_causality(self):
        cfg = dict(MODEL_CONFIGS["M6"], **self.small, B=3)
        model = build_model("M6", cfg).eval()
        with torch.no_grad():
            x = model.tok_emb(self.x)
            outputs = model.run_grid(x, model.T, model.active_rings(), None, None, 0)
            slots, feedback = model.workspace(outputs)
            self.assertEqual(slots.shape, (2, 8, 3, self.small["emb_dim"]))
            self.assertEqual(set(feedback), set(outputs))
            before, before_cache = model(self.x)
            changed = self.x.clone()
            changed[:, 4:] = (changed[:, 4:] + 1) % 36
            after, _ = model(changed)
            torch.testing.assert_close(after[:, :4], before[:, :4], atol=1e-5, rtol=1e-4)

            model.workspace.out_proj.weight.add_(0.5)
            after, after_cache = model(self.x)
            for key, (k, v) in before_cache.items():
                if key[0] == 0:
                    torch.testing.assert_close(k, after_cache[key][0], atol=0, rtol=0)
                    torch.testing.assert_close(v, after_cache[key][1], atol=0, rtol=0)
            self.assertGreater((after - before).abs().max().item(), 1e-6)

    def test_M7_policy_and_depth_ceiling(self):
        cfg = dict(MODEL_CONFIGS["M7"], **self.small, T=2, depth_options=(1, 2))
        model = build_model("M7", cfg)
        positions = torch.tensor([5, 6])
        changed = self.x.clone()
        for i, pos in enumerate(positions):
            changed[i, pos + 1:] = (changed[i, pos + 1:] + 1) % 36
        torch.testing.assert_close(model.routing_logits(self.x, positions), model.routing_logits(changed, positions))
        loss = model.training_objective(self.x, positions, torch.tensor([2, 3]), 32)
        loss.backward()
        self.assertGreater(model.decision_model.layers[-1].weight.grad.abs().sum().item(), 0.0)
        with torch.no_grad():
            model.decision_model.layers[-1].bias.copy_(torch.tensor([-100., 100.]))
            _, cache = model.eval()(self.x)
            self.assertEqual(cache.plan_ids, (1, 1))
            self.assertEqual(max(k[2] for k in cache.states[0] if len(k) == 4), 1)
            with self.assertRaisesRegex(ValueError, "switch"):
                model(self.x[:, :1], past_key_values=cache, start_pos=8, plan_ids=[0, 0])

    def test_M8_disabled_rings_and_zero_adapter_parity(self):
        cfg = dict(MODEL_CONFIGS["M8"], **self.small, T=1, depth_options=(1,), M=2)
        parent = build_model("M7", cfg).eval()
        model = build_model("M8", cfg).eval()
        model.load_parent_weights(parent)
        with torch.no_grad():
            expected, _ = parent(self.x, plan_ids=[0, 0])
            actual, _ = model(self.x, plan_ids=[0, 0])
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
            before, cache = model(self.x, plan_ids=[1, 1])
            self.assertTrue(all(key[1] == model.R - 1 for key in cache.states[0]))
            model.rings[0][0].trf_blocks[0].ff.layers[2].bias.add_(torch.arange(self.small["emb_dim"]))
            after, _ = model(self.x, plan_ids=[1, 1])
            torch.testing.assert_close(before, after, atol=0, rtol=0)
            positive, _ = model(self.x, plan_ids=[0, 0])
            self.assertGreater((expected - positive).abs().max().item(), 1e-6)
        model.freeze_backbone()
        self.assertTrue(all(p.requires_grad == name.startswith("adapters.") for name, p in model.named_parameters()))
