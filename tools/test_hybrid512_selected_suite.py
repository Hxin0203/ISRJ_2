"""Selection, recovery device and dependency invariants; no model inference."""
import unittest
import numpy as np
from tools.hybrid512_selection_rule import select, DIRECTIONS
from tools.hybrid512_selected_suite import tasks
from tools.run_hybrid512_selected_suite import gpu_for_task
from tools.server_gpu_admission import NoGpuAvailable, GPU_UUIDS


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.seeds=(17,29,41,53,67,79,97,109)
        self.snr=np.array([-25.]*16+[-20.]*16)
        self.values=np.ones((8,32,3,6))

    def test_identical_seeds_tie_without_order_bias(self):
        result=select(self.values,self.snr,self.seeds,reps=30)
        self.assertEqual(result['selected_seed'],17)
        self.assertTrue(all(r['eligible'] for r in result['rows']))
        self.assertEqual(result['physical_parents_per_stratum'],[16,16])

    def test_uniformly_better_seed_selected_and_permutation_invariant(self):
        self.values[4]-=.1*DIRECTIONS
        first=select(self.values,self.snr,self.seeds,reps=30)
        order=[6,2,7,1,4,3,0,5]
        second=select(self.values[order],self.snr,[self.seeds[i] for i in order],reps=30)
        self.assertEqual(first['selected_seed'],67)
        self.assertEqual(second['selected_seed'],67)

    def test_missing_seed_or_nonfinite_cannot_trigger_selection(self):
        with self.assertRaises(ValueError):select(self.values[:7],self.snr,self.seeds[:7],reps=5)
        self.values[0,0,0,0]=np.nan
        with self.assertRaises(ValueError):select(self.values,self.snr,self.seeds,reps=5)

    def test_empty_native_stratum_is_rejected(self):
        self.snr[:]=5
        with self.assertRaises(ValueError):select(self.values,self.snr,self.seeds,reps=5)


class QueueTests(unittest.TestCase):
    def resources(self):
        return {'gpus':[{'physical_gpu_index':i,'gpu_uuid':uuid,'gpu_name':'test','utilization_percent':10.}
                        for i,uuid in GPU_UUIDS.items()], 'memory':{'utilization_percent':40.}}

    def test_frozen_device_is_not_migrated_to_idle_gpu(self):
        resources=self.resources();record={'gpu':resources['gpus'][0].copy()}
        resources['gpus'][0]['utilization_percent']=85.
        with self.assertRaises(NoGpuAvailable):gpu_for_task(resources,record)
        resources['gpus'][0]['utilization_percent']=84.9
        self.assertEqual(gpu_for_task(resources,record)['gpu_uuid'],record['gpu']['gpu_uuid'])
        resources['memory']['utilization_percent']=90.
        with self.assertRaises(NoGpuAvailable):gpu_for_task(resources,record)

    def test_all_eval_tasks_follow_selection_and_calibration(self):
        seen=set()
        for task in tasks():
            self.assertTrue(set(task['deps'])<=seen)
            if task.get('stage'):self.assertEqual(task['deps'],['calibrate'])
            seen.add(task['id'])
        self.assertEqual(len(seen),14)


if __name__=='__main__':unittest.main()
