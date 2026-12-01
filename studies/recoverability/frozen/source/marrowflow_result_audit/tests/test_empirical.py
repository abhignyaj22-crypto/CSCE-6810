import unittest
import numpy as np
import pandas as pd
from audit import EmpiricalLaw

class EmpiricalTests(unittest.TestCase):
    def test_exact_crps(self):
        f=pd.DataFrame({'patient':['a','b','b'],'actual':[0.,1.,3.]})
        law=EmpiricalLaw(f)
        y=np.array([0.,1.,3.]); w=np.array([.5,.25,.25]); a=np.array([-1.,0.,2.,4.])
        expected=np.abs(y[None,:]-a[:,None])@w-.5*np.sum(w[:,None]*w[None,:]*np.abs(y[:,None]-y[None,:]))
        np.testing.assert_allclose(law.crps(a),expected)
        self.assertEqual(law.quantile(.5),0.)
    def test_constant(self):
        law=EmpiricalLaw(pd.DataFrame({'patient':['a','b'],'actual':[2.,2.]}))
        np.testing.assert_allclose(law.crps(np.array([0.,2.,3.])),[2.,0.,1.])

if __name__=='__main__': unittest.main()
