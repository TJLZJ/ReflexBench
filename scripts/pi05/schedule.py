"""Simulator-independent controlled latency schedule. All times are control steps."""
import numpy as np


def executed_targets(chunk):
    """Match the evaluator's binary gripper command; preserve arm targets."""
    targets = np.asarray(chunk, dtype=np.float32)
    if targets.ndim != 2 or targets.shape[-1] != 8 or not np.isfinite(targets).all():
        raise ValueError("Invalid absolute action chunk")
    targets = targets.copy()
    targets[:, 7] = (targets[:, 7] > 0.5).astype(np.float32)
    return targets


class ChunkSchedule:
    def __init__(self,horizon,execute,delay,mode):
        if mode not in ("sync","async","rtc") or not 0 <= delay < execute <= horizon:
            raise ValueError((horizon,execute,delay,mode))
        self.horizon,self.execute,self.delay,self.mode = horizon,execute,delay,mode
        self.previous = None

    def reset(self):
        self.previous = None

    def prefix(self,hold):
        hold = np.asarray(hold,dtype=np.float32)
        prefix = np.repeat(hold[None],self.horizon,axis=0)
        valid = 0
        if self.previous is not None:
            tail = self.previous[self.execute:]
            valid = len(tail)
            if valid:
                prefix[:valid] = tail
                prefix[valid:] = tail[-1]
            else:
                prefix[:] = self.previous[-1]
        # Empty/short queues explicitly commit a hold target during delay.
        return prefix,max(self.delay,valid)

    def cycle(self,chunk,hold):
        chunk = np.asarray(chunk,dtype=np.float32)
        if chunk.shape != (self.horizon,8) or not np.isfinite(chunk).all():
            raise ValueError("Invalid policy chunk")
        prefix,end = self.prefix(hold)
        if self.mode == "sync":
            actions = [("wait",None)]*self.delay + [("new",x) for x in chunk[:self.execute]]
        else:
            actions = [("old" if self.previous is not None and i < self.horizon-self.execute else "hold",x)
                       for i,x in enumerate(prefix[:self.delay])]
            actions += [("new",x) for x in chunk[self.delay:self.execute]]
        self.previous = chunk.copy()
        return actions
