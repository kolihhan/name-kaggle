"""Token-window evidence representation, not a trained classifier.

Retain the existing length-weighted document logits, and expose per-window
pairwise contrast and leave-one-window-out sensitivity. Window overlap or
shared topic means these are NOT independent likelihood observations.
"""
import numpy as np

def summarize_windows(logits,owners,weights,n_docs):
    x=np.asarray(logits,dtype=np.float64);o=np.asarray(owners);w=np.asarray(weights,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=18 or o.shape!=(len(x),) or w.shape!=o.shape:
        raise ValueError("invalid window axes")
    if not np.issubdtype(o.dtype,np.integer) or np.any(o<0) or np.any(o>=n_docs):
        raise ValueError("invalid document owner")
    if not np.isfinite(x).all() or not np.isfinite(w).all() or np.any(w<=0):
        raise ValueError("invalid evidence")
    numerator=np.zeros((n_docs,18));den=np.zeros(n_docs)
    np.add.at(numerator,o,x*w[:,None]);np.add.at(den,o,w)
    if np.any(den<=0):raise ValueError("missing document windows")
    means=numerator/den[:,None]
    rank=np.argsort(-means,axis=1,kind="stable")[:,:2]
    contrasts=x[np.arange(len(x)),rank[o,0]]-x[np.arange(len(x)),rank[o,1]]
    margins=means[np.arange(n_docs),rank[:,0]]-means[np.arange(n_docs),rank[:,1]]
    count=np.bincount(o,minlength=n_docs)
    leave_den=den[o]-w
    has_other=leave_den>1e-12
    leave_margin=np.full(len(x),np.nan)
    leave_margin[has_other]=(den[o[has_other]]*margins[o[has_other]]-w[has_other]*contrasts[has_other])/leave_den[has_other]
    # Zero is a tie, not a vote. A single window cannot measure robustness.
    worst=np.full(n_docs,np.inf)
    np.minimum.at(worst,o[has_other],leave_margin[has_other])
    worst[count==1]=np.nan
    opp=np.zeros(n_docs)
    np.add.at(opp,o,w*(contrasts<0))
    return {"mean_logits":means,"top2":rank,"window_count":count,"margin":margins,
            "opposing_weight_fraction":opp/den,"leave_one_out_min_margin":worst}

def selftest():
    x=np.zeros((5,18));x[:,0]=[4,4,-6,2,1];x[:,1]=[0,0,0,0,0]
    o=np.array([0,0,0,1,2]);w=np.array([1.,1.,1.,2.,3.])
    r=summarize_windows(x,o,w,3)
    assert np.allclose(r["mean_logits"][0,0],2/3)
    assert np.allclose(r["opposing_weight_fraction"][0],1/3)
    assert r["leave_one_out_min_margin"][0]==-1
    assert np.isnan(r["leave_one_out_min_margin"][1:]).all()
    # Adding a class-independent window constant cannot change contrasts.
    z=summarize_windows(x+np.arange(5)[:,None],o,w,3)
    assert np.array_equal(r["top2"],z["top2"])
    assert np.allclose(r["margin"],z["margin"])
    assert np.allclose(r["leave_one_out_min_margin"],z["leave_one_out_min_margin"],equal_nan=True)
    print("WINDOW_EVIDENCE_SELFTEST=PASS")
if __name__=="__main__":selftest()
