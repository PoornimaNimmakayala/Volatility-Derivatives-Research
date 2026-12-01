"""Synthetic example only; not a reproduction of dissertation market results."""
import numpy as np
from scipy.stats import norm
from solver import solve_entropic

def main():
    z=np.linspace(-6,6,1201)
    weights=norm.pdf(z); weights/=weights.sum()
    vix=np.exp(np.log(16)+0.25*z)
    strikes=np.array([12,16,20,24])
    payoffs=np.maximum(vix[None,:]-strikes[:,None],0)
    mid=payoffs@weights
    ask=mid+0.15; bid=np.maximum(mid-0.15,0)
    size=np.full(len(strikes),100.)
    args=(20.,weights,payoffs,ask,bid,size,size)
    base=solve_entropic(*args)
    print('Synthetic option quotes; no historical market data used.')
    for k in [12,16,20,24]:
        payoff=1000*(vix>k)
        sell=solve_entropic(*args,liab=payoff)
        buy=solve_entropic(*args,liab=-payoff)
        ps=1e5*(sell['obj']-base['obj']); pb=1e5*(base['obj']-buy['obj'])
        assert ps>=pb-0.03
        print(f'K={k:2d} buy={pb:.4f} sell={ps:.4f} gap={max(sell["gap"],buy["gap"]):.2e}')
if __name__=='__main__': main()
