"""Fold-local empirical magnitude distribution with bounded ordinal tilting."""
import numpy as np


class EmpiricalLaw:
    def __init__(self, values, weights):
        values, weights = np.asarray(values, float), np.asarray(weights, float)
        if values.ndim != 1 or values.shape != weights.shape or not len(values):
            raise ValueError('Invalid empirical support')
        if not np.isfinite(values).all() or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError('Invalid values or weights')
        order = np.argsort(values)
        self.x = values[order]
        self.w = weights[order] / weights.sum()
        self.mass = np.r_[0., np.cumsum(self.w)]
        self.moment = np.r_[0., np.cumsum(self.w * self.x)]
        self.half_pair_distance = np.sum(self.w * (self.x * self.mass[:-1] - self.moment[:-1]))

    def quantile(self, q):
        return self.x[min(np.searchsorted(self.mass[1:], q), len(self.x)-1)]

    def median(self):
        # A median interval occurs when cumulative mass reaches exactly one half.
        index = min(np.searchsorted(self.mass[1:], .5-1e-13), len(self.x)-1)
        if index+1 < len(self.x) and abs(self.mass[index+1]-.5) < 1e-13:
            return (self.x[index]+self.x[index+1])/2
        return self.x[index]

    def crps(self, y):
        y = np.asarray(y, float)
        idx = np.searchsorted(self.x, y, side='right')
        absolute = y*(2*self.mass[idx]-1) + self.moment[-1] - 2*self.moment[idx]
        return absolute - self.half_pair_distance

    def tilted(self, direction, strength):
        if direction not in (-1, 0, 1) or not 0 <= strength < 1:
            raise ValueError('Invalid ordinal tilt')
        return EmpiricalLaw(self.x, self.w*(1+strength*direction*np.sign(self.x)))


class OrdinalTransport:
    """Symmetric empirical pair-difference law; no learned test-side calibration."""
    def fit(self, blocks):
        blocks = [np.asarray(b, float) for b in blocks if len(b)]
        if not blocks:
            raise ValueError('No training pairs')
        vals = np.concatenate(blocks)
        weights = np.concatenate([np.full(len(b), 1/(len(blocks)*len(b))) for b in blocks])
        self.oriented = EmpiricalLaw(vals, weights)
        self.symmetric = EmpiricalLaw(np.r_[vals,-vals], np.r_[weights,weights]/2)
        return self

    def evaluate(self, actual, score_difference, strength):
        actual, score_difference = np.asarray(actual), np.asarray(score_difference)
        if actual.shape != score_difference.shape or not np.isfinite(actual).all() or not np.isfinite(score_difference).all():
            raise ValueError('Invalid held-out pairs')
        result = {k: np.empty(len(actual)) for k in ('crps', 'mae', 'coverage', 'width', 'brier')}
        for direction in (-1,0,1):
            keep = np.sign(score_difference)==direction
            if not keep.any():
                continue
            law = self.symmetric.tilted(direction,strength)
            y = actual[keep]; lo,hi=law.quantile(.05),law.quantile(.95)
            result['crps'][keep] = law.crps(y)
            result['mae'][keep] = np.abs(y-(0. if direction==0 or strength==0 else law.median()))
            result['coverage'][keep] = (y>=lo)&(y<=hi)
            result['width'][keep] = hi-lo
            # Three outcome categories, including ties.
            p = np.array([law.w[law.x<0].sum(),law.w[law.x==0].sum(),law.w[law.x>0].sum()])
            result['brier'][keep] = ((np.eye(3)[np.sign(y).astype(int)+1]-p)**2).sum(1)
        return {key:float(value.mean()) for key,value in result.items()}
