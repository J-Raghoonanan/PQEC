"""The exact branching derangement simulator (core.derangement_branching) and
--task phase_optn (each implementation at its own cheapest N).

The branching simulator must reproduce the dense joint-state derangement arm
(run_derangement plus readout.read_out) wherever the dense one runs: moments,
the aggregated outcome table and the whole ledger. Above 1+MN=9 it is the only
simulator phase_optn uses, so it is also checked against the ideal identities
there.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pytest
from core import Hardware,noisy_input,derangement_branching,moments_metrics
from readout import target_readout
from run_simulations import (arm_eval,reference,uniform_rule,optn_eval,optn_sets,phase_optn_study,
                             phase_uniform_study)

TARGET={1:'tilted',2:'bell_tilted'}
METRIC_KEYS=('normalization','bias','variance_coeff','ratio_bias_coeff','ordinary_expect')


def _aggregate(table):
    """Merge identical (sign, value) outcomes and sort them."""
    sg,vals,probs=table;agg={}
    for s,v,p in zip(sg,np.round(vals,12),probs):agg[(s,v)]=agg.get((s,v),0.)+p
    keys=sorted(agg)
    return (np.array([k[0] for k in keys]),np.array([k[1] for k in keys]),np.array([agg[k] for k in keys]))


CASES=([(2,N,t,c) for N in (2,3,4) for t in ('mid','end') for c in (True,False)]
       +[(2,5,'mid',True),(2,5,'end',False)]
       +[(1,N,t,c) for N in (2,3,6,8) for t in ('mid','end') for c in (True,False)])


@pytest.mark.parametrize('M,N,timing,correct',CASES)
def test_branching_equals_dense(M,N,timing,correct):
    hw=uniform_rule(reference('slow',.01,readout_q=.03,idle_gamma=2e-3,idle_phi=1e-3),timing,correct)
    rho,O=noisy_input(M,TARGET[M],.22);ro=target_readout(TARGET[M],M,O)
    met_d,led_d,tab_d=arm_eval(rho,N,'derangement',hw,O,1.,ro=ro)
    mom,led_b,tab_b=derangement_branching(rho,N,hw,ro)
    met_b=moments_metrics(mom,1.)
    for k in METRIC_KEYS:
        assert abs(met_d[k]-met_b[k])<=1e-12*max(1.,abs(met_d[k])),k
    A=_aggregate(tab_d);B=_aggregate(tab_b)
    assert len(A[1])==len(B[1]) and np.allclose(A[1],B[1],rtol=0,atol=1e-12)
    assert np.abs(A[0]-B[0]).max()==0 and np.abs(A[2]-B[2]).max()<1e-12
    assert led_d.record()==led_b.record()


@pytest.mark.parametrize('N',(6,8))
def test_branching_ideal_identities_beyond_dense(N):
    """Ideal apparatus at 1+MN>11, where the dense arm refuses: t=Tr rho^N,
    num=Tr(O rho^N), m1=Tr(O rho); the ledger is the wide cyclic circuit's."""
    M=2;rho,O=noisy_input(M,'bell_tilted',.14);ro=target_readout('bell_tilted',M,O)
    mom,led,(sg,vals,probs)=derangement_branching(rho,N,Hardware(),ro)
    P=np.linalg.matrix_power(rho,N)
    assert abs(mom['t']-np.trace(P).real)<1e-12
    assert abs(mom['num']-np.trace(O@P).real)<1e-12
    assert abs(mom['m1']-np.trace(O@rho).real)<1e-12
    assert abs(mom['trR']-1)<1e-12 and abs(probs.sum()-1)<1e-12
    assert abs(float(sg@(probs*vals))/float(sg@probs)-mom['num']/mom['t'])<1e-12
    assert (led.peak_qubits,led.preparations,led.measurements)==(M*N+1,N,N)
    assert (led.cnot,led.ccx,led.gates1)==(2*M*(N-1),M*(N-1),1)
    assert led.duration==Hardware().t_prep+(N-1)*(M+2)+Hardware().t_meas


def test_optn_eval_routes_derangement_by_width():
    M=2;rho,O=noisy_input(M,'bell_tilted',.14);ro=target_readout('bell_tilted',M,O)
    hw=uniform_rule(reference('fast',.005),'mid')
    for N in (4,5):   # dense at 1+MN=9, branching at 11
        met,led,_=optn_eval(rho,N,'derangement',hw,O,1.,ro)
        mom,led_b,_=derangement_branching(rho,N,hw,ro)
        if N==5:assert met==moments_metrics(mom,1.) and led.record()==led_b.record()
        else:assert met==arm_eval(rho,N,'derangement',hw,O,1.,ro=ro)[0]
    sets=optn_sets('full')
    assert sets['tree_parallel']==sets['tree_recycled']==(2,4,8,16)
    assert sets['wide_cyclic']==tuple(range(2,17)) and sets['derangement']==tuple(range(2,9))


def test_phase_optn_quick_matches_phase_uniform_at_N4():
    """The N=4 rows of phase_optn are phase_uniform's rows (uniform rule, O bits
    corrected): every deterministic column is equal."""
    grid,end,mc=phase_optn_study('quick',31)
    g=pd.DataFrame(grid);e=pd.DataFrame(end);m=pd.DataFrame(mc)
    nper=sum(len(v) for v in optn_sets('quick').values())
    assert len(g)==4*nper and len(e)==4*len(optn_sets('quick')['derangement'])
    assert set(e.architecture)=={'derangement'} and set(e.derangement_readout)=={'end'}
    assert len(m)==int(g.feasible.sum()+e.feasible.sum())
    assert np.allclose(m.ratio,m.rmse/.03)
    u=pd.DataFrame(phase_uniform_study('quick',31))
    cols=[c for c in g.columns if c in u.columns]
    for timing,opt in (('mid',g[g.N==4]),('end',e[e.N==4])):
        ref=u[u.derangement_readout==timing]
        if timing=='end':ref=ref[ref.architecture=='derangement']
        a=opt[cols].reset_index(drop=True);b=ref[cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b,check_exact=True,check_dtype=False)   # infeasible rows elsewhere make shots float
