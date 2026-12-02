import unittest
import numpy as np
from schedule import ChunkSchedule, executed_targets


class ScheduleTests(unittest.TestCase):
    def chunk(self,start):
        return np.repeat(np.arange(start,start+10,dtype=np.float32)[:,None],8,axis=1)

    def test_async_observation_alignment(self):
        s=ChunkSchedule(10,3,2,"async")
        first=s.cycle(self.chunk(0),np.full(8,-1.))
        self.assertEqual([source for source,_ in first],["hold","hold","new"])
        self.assertEqual([a[0] for _,a in first],[-1,-1,2])
        second=s.cycle(self.chunk(10),np.full(8,-2.))
        # Observation at step 3: old predictions for steps 3/4, new for step 5.
        self.assertEqual([a[0] for _,a in second],[3,4,12])

    def test_sync_wait_counts_and_full_execution(self):
        actions=ChunkSchedule(10,3,2,"sync").cycle(self.chunk(0),np.zeros(8))
        self.assertEqual(len(actions),5)
        self.assertEqual([s for s,_ in actions],["wait","wait","new","new","new"])
        self.assertEqual([a[0] for _,a in actions[2:]],[0,1,2])

    def test_full_horizon_queue_underflow_is_explicit_hold(self):
        s=ChunkSchedule(10,10,2,"rtc")
        s.cycle(self.chunk(0),np.zeros(8))
        prefix,end=s.prefix(np.zeros(8))
        np.testing.assert_array_equal(prefix[:2],np.full((2,8),9))
        self.assertEqual(end,2)
        self.assertEqual([x for x,_ in s.cycle(self.chunk(10),np.zeros(8))][:2],["hold","hold"])

    def test_episode_reset_discards_old_chunk(self):
        s=ChunkSchedule(10,3,2,"async")
        s.cycle(self.chunk(100),np.zeros(8));s.reset()
        np.testing.assert_array_equal(s.prefix(np.zeros(8))[0],np.zeros((10,8)))

    def test_rtc_prefix_matches_executed_binary_gripper(self):
        raw = self.chunk(0)
        raw[:,7] = [-1, 0, .49, .5, .51, .6, 1, 2, .3, .8]
        original = raw.copy()
        canonical = executed_targets(raw)
        np.testing.assert_array_equal(canonical[:,7], [0,0,0,0,1,1,1,1,0,1])
        np.testing.assert_array_equal(canonical[:,:7], raw[:,:7])
        np.testing.assert_array_equal(raw, original)
        for execute in (3,10):
            scheduler = ChunkSchedule(10,execute,2,"rtc")
            scheduler.cycle(canonical,np.zeros(8))
            prefix,_ = scheduler.prefix(np.zeros(8))
            expected = canonical[execute:,7] if execute < 10 else canonical[-1:,7]
            np.testing.assert_array_equal(prefix[:len(expected),7],expected)

    def test_zero_delay_and_invalid_parameters(self):
        for mode in ("sync","async","rtc"):
            actions=ChunkSchedule(10,3,0,mode).cycle(self.chunk(0),np.zeros(8))
            self.assertEqual([a[0] for _,a in actions],[0,1,2])
        for h,e,d in ((10,11,2),(10,2,2),(10,3,-1)):
            with self.assertRaises(ValueError): ChunkSchedule(h,e,d,"async")

if __name__ == "__main__": unittest.main()
