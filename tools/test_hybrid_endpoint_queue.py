"""Regression test for resource-rejected worker recovery; no GPU execution."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tools import run_hybrid_endpoint_dev512 as queue
from tools.durable_io import atomic_json
from paper2.io import read


class EndCycle(Exception):
    pass


class QueueTests(unittest.TestCase):
    def test_resource_rejection_returns_to_retry_without_counting_a_failure(self):
        with tempfile.TemporaryDirectory(dir=queue.ROOT/'outputs') as tmp:
            folder=Path(tmp)
            log=folder/'attempt.log'
            log.write_text('selected GPU-0 utilization is at or above 85 percent')
            atomic_json(folder/'QUEUE_STATUS.json',{'tasks':{'29':{
                'state':'RUNNING','attempts':1,'failures':0,'log':str(log)}}})
            with patch.object(queue,'BASE',folder),patch.object(queue,'SEEDS',(29,)),\
                 patch.object(queue,'register',return_value={'sources':{}}),\
                 patch.object(queue,'sources',return_value={}),\
                 patch.object(queue,'primary_gpu_barrier',return_value={'ready':True}),\
                 patch.object(queue,'live',return_value=[]),\
                 patch.object(queue.time,'sleep',side_effect=EndCycle):
                with self.assertRaises(EndCycle):queue.run()
            result=read(folder/'QUEUE_STATUS.json')
            self.assertNotEqual(result['state'],'VALIDATION_ERROR',result.get('last_error'))
            self.assertEqual(result['tasks']['29']['state'],'RETRY_WAIT')
            self.assertEqual(result['tasks']['29']['failures'],0)


if __name__=='__main__':unittest.main()
