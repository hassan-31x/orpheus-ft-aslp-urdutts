"""candidates.py: batched sampling equals single-prompt sampling, vocabulary resize, and no undefined names (a deleted helper once broke a Kaggle run)."""
import ast, builtins, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from safetensors.torch import save_file
    HAVE = True
except Exception:  # CPU-only CI without torch
    HAVE = False


def tiny(vocab=300):
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                        num_key_value_heads=2, max_position_embeddings=256)).eval()


class CandidatesTests(unittest.TestCase):
    def test_every_called_module_function_is_defined(self):
        tree = ast.parse((ROOT / "candidates.py").read_text())
        defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        imported = {a.asname or a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        assigned = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        builtin = set(dir(builtins))
        local_names = {a.arg for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) for a in n.args.args} | {t.id for n in ast.walk(tree) for t in ([n.target] if isinstance(n, (ast.For, ast.comprehension)) and isinstance(n.target, ast.Name) else [])}
        missing = sorted(c for c in called if c not in defined | imported | assigned | builtin | local_names)
        self.assertEqual(missing, [], f"called but never defined or imported: {missing}")

    @unittest.skipUnless(HAVE, "needs torch + transformers")
    def test_batched_equals_single(self):
        import candidates as C
        m = tiny()
        P = [[5, 6, 7, 8, 9], [5, 6, 7, 11, 9, 10, 12, 13], [20, 21]]
        N = [[5, 6, 7, 31, 9, 10], [5, 6, 7, 11, 9, 10, 12, 13, 14], [20, 21, 22, 23]]
        kw = dict(n=2, temperature=1.0, top_p=1e-9, repetition_penalty=1.0, budget=18, stop_id=2, pad_id=3)
        with torch.inference_mode():
            for scale in (1.0, 2.0):
                batch = C.sample_tokens(m, P, N, scale=scale, seed=1, **kw)
                single = [C.sample_tokens(m, [p], [q], scale=scale, seed=1, **kw)[0] for p, q in zip(P, N)]
                self.assertEqual(batch, single)
            diff, ok = C.selfcheck(m, P, 2, 3)
            self.assertTrue(ok, diff)

    @unittest.skipUnless(HAVE, "needs torch + transformers")
    def test_resize_for_adapter(self):
        import candidates as C
        m = tiny(300); d = Path(tempfile.mkdtemp())
        save_file({"base_model.model.model.embed_tokens.weight": torch.zeros(301, 64), "base_model.model.lm_head.weight": torch.zeros(301, 64)}, str(d / "adapter_model.safetensors"))
        C.resize_for_adapter(m, d)
        self.assertEqual(m.get_input_embeddings().weight.shape[0], 301)


if __name__ == "__main__":
    unittest.main()
