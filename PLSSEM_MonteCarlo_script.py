"""
Monte Carlo check of a minimal PLS-SEM implementation (path weighting scheme, Mode A).
Model: 9 reflective constructs x 3 items, 11 structural paths (H1-H11).
Usage: python plssem_mc.py
"""
import numpy as np, json, sys, time
rng = np.random.default_rng(20261125)

C = ['ATR','HCD','IPS','DEA','PU','ERAI','TAI','BIA','ETEO']
ix = {c:i for i,c in enumerate(C)}
PATHS = [('ATR','PU'),('HCD','ERAI'),('HCD','TAI'),('DEA','ETEO'),('IPS','ERAI'),
         ('IPS','DEA'),('PU','BIA'),('TAI','BIA'),('ERAI','TAI'),('ERAI','BIA'),('BIA','ETEO')]
TRUE = {('ATR','PU'):.40,('HCD','ERAI'):.25,('HCD','TAI'):.20,('DEA','ETEO'):.20,('IPS','ERAI'):.40,
        ('IPS','DEA'):.45,('PU','BIA'):.20,('TAI','BIA'):.25,('ERAI','TAI'):.45,('ERAI','BIA'):.30,('BIA','ETEO'):.35}
LOAD = np.array([.78,.84,.88])
# structural adjacency B[target, source]
def Bmat(coefs):
    B = np.zeros((9,9))
    for (s,t),v in coefs.items(): B[ix[t],ix[s]] = v
    return B
ORDER = ['ATR','HCD','IPS','DEA','PU','ERAI','TAI','BIA','ETEO']  # topological

def gen_latent(n, coefs, r_hcd_ips=.25):
    B = Bmat(coefs); L = np.zeros((n,9))
    z = rng.standard_normal((n,3))
    z[:,2] = r_hcd_ips*z[:,1] + np.sqrt(1-r_hcd_ips**2)*z[:,2]   # HCD-IPS correlation
    L[:,0:3] = z
    # exogenous cov for variance bookkeeping
    var = np.ones(9); cov = np.eye(9); cov[1,2]=cov[2,1]=r_hcd_ips
    for t in ORDER[3:]:
        j = ix[t]; b = B[j]
        # variance explained = b' Cov b  (Cov of already-built latents)
        Cm = np.cov(L[:,:j].T) if False else None
        L[:,j] = L @ b
        # scale disturbance so population var = 1 : use analytical covariance of preceding latents
    return L, B

def pop_cov(coefs, r=.25):
    B = Bmat(coefs); S = np.zeros((9,9)); S[:3,:3] = np.eye(3); S[1,2]=S[2,1]=r
    for t in ORDER[3:]:
        j = ix[t]; b = B[j]
        # cov with earlier constructs
        for k in range(j): S[j,k] = S[k,j] = b[:j] @ S[:j,k]
        v = b[:j] @ S[:j,:j] @ b[:j]
        S[j,j] = 1.0
        S[j,j] = 1.0
    return B, S

def simulate(n, coefs, r=.25):
    B = Bmat(coefs); L = np.zeros((n,9))
    z = rng.standard_normal((n,3)); z[:,2] = r*z[:,1]+np.sqrt(1-r**2)*z[:,2]
    L[:,:3] = z
    # build recursively, rescaling disturbance so that Var(latent)=1 in the population
    # population covariance of predecessors tracked analytically
    S = np.zeros((9,9)); S[:3,:3]=np.eye(3); S[1,2]=S[2,1]=r
    for t in ORDER[3:]:
        j = ix[t]; b = B[j,:j]
        sig2 = b @ S[:j,:j] @ b
        d = np.sqrt(max(1-sig2, 1e-6))
        L[:,j] = L[:,:j] @ b + d*rng.standard_normal(n)
        S[j,:j] = S[:j,:j] @ b; S[:j,j] = S[j,:j]; S[j,j] = sig2 + d*d
    X = np.empty((n,27))
    for k in range(9):
        for m in range(3):
            e = rng.standard_normal(n)
            cont = LOAD[m]*L[:,k] + np.sqrt(1-LOAD[m]**2)*e
            X[:,3*k+m] = np.clip(np.rint(4.7 + 1.25*cont),1,7)   # 7-point Likert
    return X, L

PRED = {t:[ix[s] for (s,tt) in PATHS if tt==t] for t in C}
def pls(X, tol=1e-7, maxit=300):
    n = X.shape[0]
    sd = X.std(axis=0, ddof=1)
    if np.any(sd==0): return None
    Z = (X-X.mean(0))/sd
    W = np.ones((27,)); 
    blocks = [slice(3*k,3*k+3) for k in range(9)]
    def scores(W):
        Y = np.column_stack([Z[:,b]@W[b] for b in blocks])
        return (Y-Y.mean(0))/Y.std(0,ddof=1)
    for b in blocks: W[b] /= np.sqrt(np.var(Z[:,b]@W[b],ddof=1))
    Y = scores(W)
    # adjacency: predecessors and followers
    for it in range(maxit):
        R = np.corrcoef(Y.T)
        E = np.zeros((9,9))   # inner weights
        for t in C:
            j = ix[t]; p = PRED[t]
            if p:
                beta = np.linalg.solve(R[np.ix_(p,p)], R[p,j])
                for a,bb in zip(p,beta): E[j,a] = bb; 
            # followers: correlation
        for (s,t) in PATHS:
            E[ix[s],ix[t]] = R[ix[s],ix[t]]
        Inner = Y @ E.T
        Inner = (Inner-Inner.mean(0))/Inner.std(0,ddof=1)
        Wn = W.copy()
        for k,b in enumerate(blocks):
            w = Z[:,b].T @ Inner[:,k] / (n-1)      # Mode A
            Wn[b] = w
        Yn = np.column_stack([Z[:,b]@Wn[b] for b in blocks])
        Wn = np.concatenate([Wn[b]/Yn[:,k].std(ddof=1) for k,b in enumerate(blocks)])
        if np.max(np.abs(Wn-W)) < tol: W = Wn; break
        W = Wn
    Y = scores(W)
    R = np.corrcoef(Y.T)
    beta = {}
    for t in C:
        p = PRED[t]
        if p:
            bt = np.linalg.solve(R[np.ix_(p,p)], R[p,ix[t]])
            for a,v in zip(p,bt): beta[(C[a],t)] = v
    return beta

def indirect(beta):
    g = lambda a,b: beta[(a,b)]
    return {
     'H12 HCD>ERAI>TAI': g('HCD','ERAI')*g('ERAI','TAI'),
     'H13 ERAI>TAI>BIA': g('ERAI','TAI')*g('TAI','BIA'),
     'H14 HCD>ERAI>TAI>BIA': g('HCD','ERAI')*g('ERAI','TAI')*g('TAI','BIA'),
     'H15 IPS>DEA>ETEO': g('IPS','DEA')*g('DEA','ETEO'),
     'H16 PU>BIA>ETEO': g('PU','BIA')*g('BIA','ETEO')}

def true_indirect(co):
    g=lambda a,b: co.get((a,b),0)
    return {'H12 HCD>ERAI>TAI': g('HCD','ERAI')*g('ERAI','TAI'),
            'H13 ERAI>TAI>BIA': g('ERAI','TAI')*g('TAI','BIA'),
            'H14 HCD>ERAI>TAI>BIA': g('HCD','ERAI')*g('ERAI','TAI')*g('TAI','BIA'),
            'H15 IPS>DEA>ETEO': g('IPS','DEA')*g('DEA','ETEO'),
            'H16 PU>BIA>ETEO': g('PU','BIA')*g('BIA','ETEO')}

def run(n, coefs, reps, B_boot, label):
    names = [f'{s}>{t}' for s,t in PATHS]; ind_names = list(true_indirect(coefs))
    est = np.zeros((reps,11)); cover = np.zeros((reps,11)); sig = np.zeros((reps,11))
    iest = np.zeros((reps,5)); icov = np.zeros((reps,5)); isig = np.zeros((reps,5))
    tp = np.array([coefs.get(p,0) for p in PATHS]); ti = np.array(list(true_indirect(coefs).values()))
    t0=time.time()
    for r in range(reps):
        X,_ = simulate(n, coefs)
        b = pls(X); bv = np.array([b[p] for p in PATHS]); iv = np.array(list(indirect(b).values()))
        est[r]=bv; iest[r]=iv
        bs = np.empty((B_boot,11)); bi = np.empty((B_boot,5)); k=0
        while k<B_boot:
            idx = rng.integers(0,n,n); bb = pls(X[idx])
            if bb is None: continue
            bs[k]=[bb[p] for p in PATHS]; bi[k]=list(indirect(bb).values()); k+=1
        lo,hi = np.percentile(bs,[2.5,97.5],axis=0); cover[r]=(lo<=tp)&(tp<=hi); sig[r]=(lo>0)|(hi<0)
        lo,hi = np.percentile(bi,[2.5,97.5],axis=0); icov[r]=(lo<=ti)&(ti<=hi); isig[r]=(lo>0)|(hi<0)
        if r%20==0: print(label,r,round(time.time()-t0),'s',flush=True)
    out = {'label':label,'n':n,'reps':reps,'boot':B_boot,
      'paths':{nm:{'true':float(tp[i]),'mean':float(est[:,i].mean()),'bias':float((est[:,i]-tp[i]).mean()),
                  'rmse':float(np.sqrt(((est[:,i]-tp[i])**2).mean())),'cover':float(cover[:,i].mean()),'sig':float(sig[:,i].mean())} for i,nm in enumerate(names)},
      'indirect':{nm:{'true':float(ti[i]),'mean':float(iest[:,i].mean()),'bias':float((iest[:,i]-ti[i]).mean()),
                  'cover':float(icov[:,i].mean()),'sig':float(isig[:,i].mean())} for i,nm in enumerate(ind_names)}}
    return out

if __name__=='__main__':
    reps=int(sys.argv[1]); boot=int(sys.argv[2]); which=sys.argv[3]
    cfg={'A':(250,TRUE),'B':(100,TRUE),'C':(250,{})}
    n,co=cfg[which]
    res=run(n,co,reps,boot,which)
    json.dump(res,open(f'mc_{which}.json','w'),indent=1)
