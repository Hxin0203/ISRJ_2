import unittest
import ast
from pathlib import Path
from types import SimpleNamespace
from tools.continuation_priority_policy import priority_blockers, process_roots


class PriorityTests(unittest.TestCase):
    def test_waiting_evaluation_releases_spare_capacity_until_training_finishes(self):
        jobs = [dict(id='train', gpu=True, deps=[]),
                dict(id='eval', gpu=True, deps=['train'])]
        states = {'train': {'state': 'RUNNING'}, 'eval': {'state': 'WAITING_DEPENDENCIES'}}
        self.assertEqual(priority_blockers(jobs, states), {})
        states['train']['state'] = 'COMPLETED_VERIFIED'
        self.assertEqual(priority_blockers(jobs, states), {'eval': 'WAITING_DEPENDENCIES'})

    def test_missing_failed_or_ready_task_blocks(self):
        jobs = [dict(id='eval', gpu=True, deps=[])]
        for state in ['MISSING', 'PENDING', 'FAILED', 'WAITING_RESOURCES']:
            self.assertTrue(priority_blockers(jobs, {'eval': {'state': state}}))

    def test_venv_process_chain_is_one_worker_but_independent_roots_are_two(self):
        rows = [dict(pid=11, ppid=1), dict(pid=12, ppid=11)]
        self.assertEqual(process_roots(rows), [rows[0]])
        rows.append(dict(pid=13, ppid=1))
        self.assertEqual(len(process_roots(rows)), 2)

    def test_actual_worker_matcher_recognizes_live_parent_child_pair(self):
        # Extract the pure matcher without importing the CUDA training stack.
        tree = ast.parse(Path('tools/run_recovp_hybrid_continue512_memory_aware.py').read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'matching_workers')
        worker = 'tools.run_recovp_hybrid_continue512_memory_worker'
        rows = [SimpleNamespace(info=dict(pid=p, ppid=parent, create_time=1,
                  name='python.exe', cmdline=['python.exe','-m',worker,'--seed','29']))
                for p,parent in [(11,1),(12,11)]]
        scope = {'psutil':SimpleNamespace(process_iter=lambda _:rows),
                 'WORKER_MODULE':worker, 'process_roots':process_roots}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<matcher>', 'exec'), scope)
        self.assertEqual([r['pid'] for r in scope['matching_workers'](29)], [11])
        self.assertEqual(scope['matching_workers'](17), [])


if __name__ == '__main__':
    unittest.main()
