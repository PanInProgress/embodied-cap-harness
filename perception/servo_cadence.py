"""Bounded fusion cadence; proprioceptive control remains per tick."""
from contextlib import contextmanager
import os


class ServoCadence:
    def __init__(self,ctx,kind,default,guard=None):
        self.ctx=ctx;self.kind=kind;self.guard=guard
        self.period=max(1,min(default,int(os.environ.get('HARNESS_'+kind.upper()+'_SEGMENT_STEPS',default))))
        self.published=ctx.step_count;self.checked=-1;self.evidence={};self.flushes=0
    def check(self,obs):
        if self.checked!=self.ctx.step_count:
            self.evidence=self.guard(obs) if self.guard else {'state':'clear','source':'actuator_proprioception'}
            self.checked=self.ctx.step_count
        return self.evidence
    def reason(self,obs):
        evidence=self.check(obs)
        return evidence.get('reason','configuration_path_occluded') if evidence.get('state')=='blocked' else ''
    def publish(self,obs,force=False):
        gate=self.check(obs)
        if force or gate.get('state')!='clear' or self.ctx.step_count-self.published>=self.period:
            self.ctx.flush_world(obs);self.published=self.ctx.step_count;self.flushes+=1
            self.checked=-1  # Recheck against the newly fused world as well.


@contextmanager
def servo_cadence(ctx,kind,default,guard=None):
    if getattr(ctx,'_servo_cadence',None) is not None:raise RuntimeError('nested servo cadence')
    cadence=ServoCadence(ctx,kind,default,guard)
    ctx._servo_cadence=cadence
    try:yield cadence
    finally:
        try:
            if ctx.step_count!=cadence.published:
                ctx.flush_world(ctx.env._get_observations());cadence.flushes+=1
        finally:ctx._servo_cadence=None
