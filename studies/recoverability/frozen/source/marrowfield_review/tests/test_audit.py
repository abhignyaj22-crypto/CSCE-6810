import unittest
import numpy as np
from audit import oracle_shrink, concordance

class DiagnosticTests(unittest.TestCase):
    def test_known_slope(self):
        dp=np.array([-2.,1.,3.]);dy=.4*dp
        self.assertAlmostEqual(oracle_shrink(dy,dp),.4)

    def test_clipped_slope(self):
        dp=np.array([1.,2.,3.]);self.assertEqual(oracle_shrink(-dp,dp),0.)
        self.assertEqual(oracle_shrink(3*dp,dp),1.)
        self.assertEqual(oracle_shrink(dp,np.zeros(3)),0.)

    def test_weighted_median_against_grid(self):
        rng=np.random.default_rng(7)
        for _ in range(20):
            dy,dp=rng.normal(size=(2,30)); a=oracle_shrink(dy,dp)
            loss=lambda x:np.abs(dy-x*dp).mean()
            self.assertLessEqual(loss(a),min(loss(x) for x in np.linspace(0,1,1001))+1e-12)

    def test_ties(self):
        self.assertEqual(concordance(np.array([1.,-1.,0.]),np.array([0.,-2.,3.])),.75)

if __name__=='__main__':unittest.main()
