import json
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from softmax_icl.config import ExperimentConfig, Seeds, load_config
from softmax_icl.data import make_task_pool, sample_contexts, make_splits
from softmax_icl.evaluation import regression_metrics, evaluate
from softmax_icl.baselines import context_ridge


class FoundationTests(unittest.TestCase):
    def test_config_and_actual_ratios(self):
        c = load_config(ROOT / "configs/pilot.json")
        self.assertEqual((c.n, c.ell, c.k), (900, 30, 15))
        self.assertAlmostEqual(c.resolved()["gamma_actual"], 1.01)
        with self.assertRaises(ValueError):
            ExperimentConfig(tau=0)
        with self.assertRaises(ValueError):
            Seeds(icl=701)
        with self.assertRaises(ValueError):
            ExperimentConfig(batch_size=1000)

    def test_pool_and_split_reproducibility(self):
        c = ExperimentConfig(d=4, k=2, batch_size=4, eval_contexts=11)
        pool, splits = make_splits(c)
        pool2, splits2 = make_splits(c)
        np.testing.assert_array_equal(pool, pool2)
        for key in splits:
            self.assertEqual(splits[key].fingerprint(), splits2[key].fingerprint())
        self.assertEqual(splits['train'].pool_hash, splits['idg'].pool_hash)
        self.assertIsNone(splits['icl'].pool_hash)
        self.assertNotEqual(splits['validation'].fingerprint(), splits['idg'].fingerprint())
        np.testing.assert_array_equal(splits['idg'].tasks, pool[splits['idg'].task_indices])
        self.assertTrue(np.all(splits['icl'].task_indices == -1))
        self.assertFalse(splits['train'].tokens.flags.writeable)

    def test_noiseless_labels_and_singleton_shape(self):
        pool = make_task_pool(3, 2, 19)
        data = sample_contexts(n=1, ell=5, d=3, sigma=0, seed=20, pool=pool, distribution='train')
        self.assertEqual(data.targets.shape, (1,))
        self.assertEqual(data.tokens.shape, (1,6,4))
        self.assertEqual(data.tokens[0,-1,-1], 0)
        np.testing.assert_allclose(np.einsum('nld,nd->nl',data.tokens[:,:,:-1],data.tasks)[:,:-1],data.tokens[:,:-1,-1],rtol=1e-5,atol=1e-6)
        np.testing.assert_allclose(np.einsum('nd,nd->n',data.tokens[:,-1,:-1],data.tasks),data.targets,rtol=1e-5,atol=1e-6)

    def test_distribution_and_noise_baselines(self):
        data = sample_contexts(n=12000, ell=2, d=10, sigma=0.3, seed=71)
        x = data.tokens[:,:,:-1]
        self.assertAlmostEqual(float(x.var()), 0.1, delta=0.002)
        oracle = np.einsum('nd,nd->n',x[:,-1,:],data.tasks)
        self.assertAlmostEqual(regression_metrics(data.targets,oracle)['mse'],0.09,delta=0.005)
        self.assertAlmostEqual(regression_metrics(data.targets,np.zeros(len(x)))['mse'],1.09,delta=0.06)

    def test_ridge_baseline_noiseless_full_rank(self):
        data = sample_contexts(n=12, ell=15, d=4, sigma=0, seed=4)
        pred = context_ridge(data.tokens)
        self.assertLess(regression_metrics(data.targets,pred)['mse'],1e-10)

    def test_mse_and_broadcast_guard(self):
        result = regression_metrics([1,3],[0,1])
        self.assertEqual(result['mse'],2.5)
        self.assertAlmostEqual(result['mse_mc_se'],1.5)
        self.assertIsNone(regression_metrics([1],[0])['mse_mc_se'])
        with self.assertRaises(ValueError):
            regression_metrics(np.ones(3),np.ones((3,1)))
        with self.assertRaises(ValueError):
            regression_metrics([1],[float('nan')])

    def test_batch_invariance_and_tail(self):
        data = sample_contexts(n=11,ell=2,d=3,sigma=0.1,seed=55)
        predict = lambda x: x[:,-1,0]
        a,pa = evaluate(predict,data,4)
        b,pb = evaluate(predict,data,11)
        self.assertEqual(a,b)
        np.testing.assert_array_equal(pa,pb)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            sample_contexts(n=1,ell=2,d=3,sigma=0.1,seed=4,distribution='idg')
        with self.assertRaises(ValueError):
            sample_contexts(n=1,ell=2,d=3,sigma=0.1,seed=4,pool=np.ones((2,3)))

    def test_dry_run_without_training(self):
        r = subprocess.run([sys.executable,str(ROOT/'scripts/run_experiment.py')],capture_output=True,text=True,encoding='utf-8',check=True)
        self.assertEqual(json.loads(r.stdout)['status'],'dry_run_no_data_no_training')

    def test_metadata_roundtrip(self):
        import tempfile
        from softmax_icl.provenance import write_json
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)/'record.json'
            write_json(dest, {'seed': 9, 'mse': 0.25})
            self.assertEqual(json.loads(dest.read_text(encoding='utf-8')), {'seed': 9, 'mse': 0.25})

    def test_lazy_model_import(self):
        code = "import sys; sys.path.insert(0, 'src'); import softmax_icl.model, softmax_icl.training; assert 'jax' not in sys.modules; assert 'flax' not in sys.modules"
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)

    def test_upstream_hashes(self):
        subprocess.run([sys.executable,str(ROOT/'scripts/check_project.py')],check=True,capture_output=True)


if __name__ == '__main__':
    unittest.main()
