"""Benchmark constants of Sec. VII: ||F||_2, the state bound, eigenvalues and gap of C*, mu_A (exact,
by degree-four moment closure), the TD matrix A (used by analyze_slope_gap.py), theta* and its constant term."""
import numpy as np, sympy as sp, itertools
from scipy import stats, linalg
F=np.array([[.78,.10,0,0],[-.08,.72,.12,0],[0,-.10,.68,.10],[0,0,-.08,.62]])
Q=np.diag([1,.7,.45,.25]); z=.05; g=.95
Sr=.25*np.eye(4); Se=.0625*np.eye(4)
print("||F||2",np.linalg.norm(F,2))
nF=np.linalg.norm(F,2); print("bound",np.sqrt(4)*np.sqrt(3)*.5+np.sqrt(4)*np.sqrt(3)*.25/(1-nF))
Sx=linalg.solve_discrete_lyapunov(np.sqrt(1-z)*F, z*Sr+(1-z)*Se)
PQ=linalg.solve_discrete_lyapunov(np.sqrt(g*(1-z))*F.T, Q)
C=4*PQ@Sx@PQ; ev=np.sort(np.linalg.eigvalsh(C))[::-1]; print("eig",ev,"gap",ev[1]-ev[2],"2b*gap",6*(ev[1]-ev[2]))
lam=ev
for I in itertools.combinations(range(4),2):
    J=[j for j in range(4) if j not in I]; print(I, max(lam[j]-lam[i] for i in I for j in J))
# exact mu_A via moment closure
x=sp.symbols('x0:4'); e=sp.symbols('e0:4')
mons=[m for d in range(5) for m in itertools.combinations_with_replacement(range(4),d)]
def mono(c): 
    r=sp.Integer(1)
    for i in c: r*=x[i]
    return r
key={sp.Poly(mono(c),*x).monoms()[0]:i for i,c in enumerate(mons)}
cr=np.sqrt(3)*.5; ce=np.sqrt(3)*.25
def umom(c,p): return 0 if p%2 else c**p/(p+1)
Fs=sp.Matrix(F.tolist()).applyfunc(lambda v: sp.Rational(str(v)))
y=[sum(Fs[i,j]*x[j] for j in range(4))+e[i] for i in range(4)]
n=len(mons); M=np.zeros((n,n)); rhs=np.zeros(n)
for i,c in enumerate(mons):
    M[i,i]+=1
    # reset part
    r=1.0
    for k in range(4): r*=umom(cr,c.count(k))
    rhs[i]+=z*r
    p=sp.Poly(sp.expand(sp.prod([y[k] for k in c]) if c else sp.Integer(1)),*x,*e)
    for mon,coef in p.terms():
        w=float(coef)
        for k in range(4): w*=umom(ce,mon[4+k])
        if w==0: continue
        M[i,key[mon[:4]]]-=(1-z)*w
m=np.linalg.solve(M,rhs)
def E(poly):
    p=sp.Poly(sp.expand(poly),*x); return sum(float(cf)*m[key[mo]] for mo,cf in p.terms())
phi=[sp.Integer(1)]+list(x)+[xi**2 for xi in x]+[x[i]*x[j] for i in range(4) for j in range(i+1,4)]
def condE_next(f):  # E[f(Fx+e)|x], no reset
    p=sp.Poly(sp.expand(f.subs({x[i]:y[i] for i in range(4)},simultaneous=True)),*x,*e)
    out=0
    for mon,cf in p.terms():
        w=float(cf)
        for k in range(4): w*=umom(ce,mon[4+k])
        out+=w*sp.prod([x[k]**mon[k] for k in range(4)])
    return out
Ephi=[E(f) for f in phi]
def EY(f):
    p=sp.Poly(sp.expand(f),*x); s=0
    for mo,cf in p.terms():
        w=float(cf)
        for k in range(4): w*=umom(cr,mo[k])
        s+=w
    return s
EphiY=[EY(f) for f in phi]
nxt=[condE_next(f) for f in phi]
A=np.zeros((15,15))
for i in range(15):
    for j in range(15):
        Epp=E(phi[i]*phi[j]); Epn=z*Ephi[i]*EphiY[j]+(1-z)*E(phi[i]*nxt[j])
        A[i,j]=Epp-g*Epn
muA=np.linalg.eigvalsh((A+A.T)/2).min(); print("muA",muA,"a*",1/(2*muA),"r(a=20)",40*muA)
# Bellman residual check: theta* from A theta = b
Er=[E(-(sum(Q[i,i]*x[i]**2 for i in range(4)))*f) for f in phi]
th=np.linalg.solve(A,np.array(Er)); print("||theta*||",np.linalg.norm(th))
c0=-g/(1-g)*((1-z)*np.trace(PQ@Se)+z*np.trace(PQ@Sr)); print("c0",c0,"theta0",th[0])
