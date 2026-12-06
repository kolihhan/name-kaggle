"""Diagnostic-only source-robust categorical evidence guard.

Given a proposed replacement from a style rule, require the lower likelihood
ratio across declared source/length strata to overcome the incumbent's score
margin. No fitting to scorer outcomes, threshold search or hard exclusions.
Missing class/source evidence abstains. The supplied score is not assumed
calibrated; adding correlated evidence can double-count style information.
"""
import math
from collections import defaultdict
import numpy as np

BINS=(0,200,400,800,1600,1000000)
Z95=1.959963984540054

def length_bin(text):
    n=len(text)
    for i,(lo,hi) in enumerate(zip(BINS,BINS[1:])):
        if lo<=n<hi:return i
    raise ValueError("text length outside declared strata")

def wilson(k,n):
    if not 0<=k<=n:raise ValueError("invalid marker counts")
    if n==0:return (0.,1.)
    p=k/n;z=Z95;d=1+z*z/n
    c=(p+z*z/(2*n))/d;a=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (max(0.,c-a),min(1.,c+a))

def marker_envelopes(sources,marker="—"):
    """Sources maps explicit source names to (class,text) iterables.
    Each source is required for an admissible class/stratum bound.
    These are descriptive pointwise Wilson intervals, not simultaneous
    population confidence guarantees or verified deployment envelopes.
    """
    if len(sources)<2:raise ValueError("need at least two named sources")
    counts={}
    keys=set()
    for name,rows in sources.items():
        tab=defaultdict(lambda:[0,0])
        for label,text in rows:
            if not isinstance(label,str) or not isinstance(text,str):raise ValueError("invalid row")
            key=(label,length_bin(text))
            v=tab[key];v[0]+=int(marker in text);v[1]+=1;keys.add(key)
        counts[name]=tab
    bounds={}
    for key in keys:
        if any(key not in tab for tab in counts.values()):continue
        intervals=[wilson(*tab[key]) for tab in counts.values()]
        bounds[key]=(min(a for a,b in intervals),max(b for a,b in intervals))
    return bounds

def robust_replace(scores,labels,text,incumbent,challenger,bounds):
    """One proposed replacement; return class and reason. No output mutation."""
    z=np.asarray(scores,dtype=float)
    labs=list(labels)
    if len(labs)!=18 or len(set(labs))!=18 or z.shape!=(18,) or not np.isfinite(z).all():
        raise ValueError("bad class score contract")
    if incumbent not in labs or challenger not in labs:raise ValueError("unknown class")
    if incumbent==challenger:return incumbent,"same"
    if "—" not in text:return incumbent,"no_marker"
    i,j=labs.index(incumbent),labs.index(challenger)
    if int(z.argmax())!=i:return incumbent,"score_decision_disagreement"
    b=length_bin(text)
    a=bounds.get((incumbent,b));c=bounds.get((challenger,b))
    if a is None or c is None:return incumbent,"missing_source_support"
    upper=a[1];lower=c[0]
    if not 0<=lower<=1 or not 0<=upper<=1:raise ValueError("invalid bound")
    if lower<=upper or upper<=0:return incumbent,"nonrobust_marker_evidence"
    # No global coefficient: require even the least favorable source ratio
    # to overcome the score gap. Rejection is not proof of correctness.
    if z[j]-z[i]+math.log(lower/upper)>0:
        return challenger,"robust_ratio_overcomes_margin"
    return incumbent,"insufficient_robust_evidence"
