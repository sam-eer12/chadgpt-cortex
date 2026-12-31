
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from model.config import GPT_CONFIG, CORTEX_CONFIG
from model.gpt_model import GPTModel
from model.cortex_model import CortexModel
from model.transformer_block import TransformerBlock
from model.spine import Spine
from model.radial_connection import RadialConnection
from dataset.config import N_NODES, DEBUG_CONFIG, ANSWER_TOKEN
from dataset.generate_example import generate_example
from dataset.matrix_solver import matrix_solver
from dataset.create_dataset import create_dataset
from training.load_split import load_split


class TestCortex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(17)
        self.cfg = dict(GPT_CONFIG, emb_dim=32, n_heads=4, n_kv_heads=2, context_length=24)
        self.cortex_cfg = dict(CORTEX_CONFIG, **self.cfg, K=2, M=2, R=2, T=2)
        self.x = torch.randint(0, self.cfg["vocab_size"], (2, 13))

    def test_T01_serial_parity(self):
        # load the original ChadGPT class so that both implementations run with the same weights
        path = Path(__file__).resolve().parents[2] / "projectSLM" / "SLM" / "chadgpt.py"
        if not path.exists():
            self.skipTest("Original Project SLM checkout is unavailable")

        spec = importlib.util.spec_from_file_location("original_chadgpt", path)
        original = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(original)
        except ModuleNotFoundError as e:
            self.skipTest(f"Reference dependency unavailable: {e.name}")

        reference = original.GPTModel(self.cfg).eval()
        decoder = GPTModel(self.cfg).eval()
        decoder.load_state_dict(reference.state_dict())

        cortex = CortexModel(dict(self.cortex_cfg, R=1, T=1, spine="identity")).eval()
        cortex.load_serial_weights(reference)

        with torch.no_grad():
            for x in (self.x[:, :7], self.x):
                expected, _ = reference(x)
                actual, _ = decoder(x)
                connected, _ = cortex(x)
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
                torch.testing.assert_close(connected, expected, atol=1e-5, rtol=1e-4)

    def test_T02_revolutions(self):
        cortex = CortexModel(dict(self.cortex_cfg, M=1, R=1)).eval()
        ring = cortex.rings[0][0]
        with torch.no_grad():
            x = cortex.tok_emb(self.x)
            for revolutions in (1, 2, 4):
                expected = x
                for _ in range(revolutions):
                    for block in ring.trf_blocks:
                        expected, _ = block(expected)

                actual = ring(x, 0, 0, revolutions, None, None, 0)
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    def test_T03_T06_gradient_and_maximum_depth(self):
        model = CortexModel(dict(self.cortex_cfg, T=8))
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        hooks = []

        # check activations in all worker blocks and communication paths during the forward pass
        for module in model.modules():
            if isinstance(module, (TransformerBlock, Spine, RadialConnection)):
                hooks.append(module.register_forward_hook(self.check_activation))

        logits, _ = model(self.x, return_cache=False)
        target = torch.tensor([3, 23])
        loss = nn.functional.cross_entropy(logits[:, -1, :N_NODES], target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)

        for stack in (model.rings, model.spines, model.radial_connections):
            for modules in stack:
                for module in modules:
                    self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()), 0.0)

        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        for name, p in model.named_parameters():
            self.assertTrue(torch.isfinite(p).all(), name)

        for hook in hooks:
            hook.remove()

    def check_activation(self, module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        self.assertTrue(torch.isfinite(hidden).all())

    def test_T11_T14_cached_forward(self):
        models = [GPTModel(self.cfg)]
        models.extend(CortexModel(dict(self.cortex_cfg, T=t)) for t in (1, 2, 4))
        with torch.no_grad():
            for model in models:
                model.eval()
                expected, _ = model(self.x)
                for chunks in ([1] * 13, [5, 3, 5]):
                    start_pos = 0
                    cache = None
                    logits = []
                    for length in chunks:
                        x = self.x[:, start_pos:start_pos + length]
                        out, cache = model(x, past_key_values=cache, start_pos=start_pos)
                        logits.append(out)
                        start_pos += length

                    torch.testing.assert_close(torch.cat(logits, dim=1), expected, atol=1e-5, rtol=1e-4)
                    slices = cache.values() if isinstance(cache, dict) else cache
                    for k, v in slices:
                        self.assertEqual(k.shape[-2], 13)
                        self.assertEqual(v.shape[-2], 13)

                if isinstance(model, CortexModel):
                    expected_slices = model.K * model.M * model.R * model.T + model.R * (model.M - 1)
                    self.assertEqual(len(cache), expected_slices)

    def test_T17_context_length(self):
        model = CortexModel(self.cortex_cfg).eval()
        x = torch.randint(0, self.cfg["vocab_size"], (2, self.cfg["context_length"] + 1))
        with torch.no_grad():
            model(x[:, :-2])
            _, cache = model(x[:, :-1])
            with self.assertRaisesRegex(ValueError, "context_length"):
                model(x)
            with self.assertRaisesRegex(ValueError, "context_length"):
                model(x[:, -1:], past_key_values=cache, start_pos=self.cfg["context_length"])

    def test_T18_interleaved_requests(self):
        model = CortexModel(self.cortex_cfg).eval()
        with torch.no_grad():
            x1, x2 = self.x[:1], self.x[1:]
            expected1, _ = model(x1)
            expected2, _ = model(x2)

            _, cache1 = model(x1[:, :5])
            _, cache2 = model(x2[:, :5])
            actual1, _ = model(x1[:, 5:], past_key_values=cache1, start_pos=5)
            actual2, _ = model(x2[:, 5:], past_key_values=cache2, start_pos=5)

            torch.testing.assert_close(actual1, expected1[:, 5:], atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(actual2, expected2[:, 5:], atol=1e-5, rtol=1e-4)

    def test_T21_causal_communication(self):
        model = CortexModel(self.cortex_cfg).eval()
        with torch.no_grad():
            expected, original_cache = model(self.x)
            for cut in (1, 5, 9):
                x = self.x.clone()
                x[:, cut:] = (x[:, cut:] + 1) % self.cfg["vocab_size"]
                actual, cache = model(x)
                torch.testing.assert_close(actual[:, :cut], expected[:, :cut], atol=1e-5, rtol=1e-4)
                for cache_id, (k, v) in cache.items():
                    expected_k, expected_v = original_cache[cache_id]
                    torch.testing.assert_close(k[:, :, :cut], expected_k[:, :, :cut], atol=1e-5, rtol=1e-4)
                    torch.testing.assert_close(v[:, :, :cut], expected_v[:, :, :cut], atol=1e-5, rtol=1e-4)

    def test_A04_disconnected_radial_branch(self):
        # without radial edges the innermost stack cannot influence the outside stack
        disabled = CortexModel(dict(self.cortex_cfg, radial=False)).eval()
        enabled = CortexModel(self.cortex_cfg).eval()

        with torch.no_grad():
            before, _ = disabled(self.x)
            disabled.rings[0][0].trf_blocks[0].ff.layers[2].bias.add_(torch.arange(self.cfg["emb_dim"]))
            after, _ = disabled(self.x)
            torch.testing.assert_close(after, before, atol=0, rtol=0)

            before, _ = enabled(self.x)
            enabled.rings[0][0].trf_blocks[0].ff.layers[2].bias.add_(torch.arange(self.cfg["emb_dim"]))
            after, _ = enabled(self.x)
            self.assertGreater((after - before).abs().max().item(), 1e-5)

    def test_graph_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            create_dataset(DEBUG_CONFIG, directory, 42)
            graph_seeds, graphs = set(), set()

            for split, (count, min_hops, max_hops) in DEBUG_CONFIG.items():
                data = load_split(directory, split)
                self.assertEqual(len(data), count)
                hop_counts = np.bincount(data.hops.numpy(), minlength=max_hops + 1)
                self.assertEqual(hop_counts[min_hops:max_hops + 1].max(), hop_counts[min_hops:max_hops + 1].min())

                for x, pos, answer, hops, graph_seed in data:
                    prompt, path, edges = generate_example(graph_seed.item(), hops.item())
                    self.assertEqual(x[:pos + 1].tolist(), prompt)
                    self.assertEqual(x[pos], ANSWER_TOKEN)
                    self.assertEqual(answer, matrix_solver(edges, path[0], hops.item()))
                    self.assertEqual(len(set(source for source, _ in edges)), N_NODES)
                    self.assertEqual(len(set(destination for _, destination in edges)), N_NODES)

                    graph = tuple(destination for _, destination in sorted(edges))
                    self.assertNotIn(graph, graphs)
                    self.assertNotIn(graph_seed.item(), graph_seeds)
                    graphs.add(graph)
                    graph_seeds.add(graph_seed.item())


if __name__ == "__main__":
    unittest.main()
