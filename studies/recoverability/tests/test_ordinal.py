import unittest
import numpy as np
from marrow.ordinal import EmpiricalLaw, OrdinalTransport
from marrow.study import differences
import pandas as pd


class TestOrdinal(unittest.TestCase):
    def test_exact_crps(self):
        x=np.array([-2.,0.,1.,4.]);w=np.array([.1,.2,.4,.3]);y=np.array([-3.,0.,.4,6.])
        law=EmpiricalLaw(x,w)
        direct=np.abs(y[:,None]-x)@w-.5*np.sum(w[:,None]*w[None,:]*np.abs(x[:,None]-x))
        np.testing.assert_allclose(law.crps(y),direct,atol=1e-13)

    def test_tilt(self):
        law=OrdinalTransport().fit([[-2.,0.,1.],[3.] ]).symmetric
        positive=law.tilted(1,.2);negative=law.tilted(-1,.2)
        self.assertAlmostEqual(positive.w[positive.x==0].sum(),law.w[law.x==0].sum())
        self.assertAlmostEqual(positive.w[positive.x>0].sum()/positive.w[positive.x!=0].sum(),.6)
        np.testing.assert_allclose(positive.crps([1.,2.]),negative.crps([-1.,-2.]))
        np.testing.assert_allclose(law.crps([1.,2.]),law.tilted(0,.2).crps([1.,2.]))

    def test_patient_balance(self):
        law=OrdinalTransport().fit([[1.]*100,[2.]]).symmetric
        self.assertAlmostEqual(law.w[np.abs(law.x)==1].sum(),.5)

    def test_pair_support(self):
        frame=pd.DataFrame({'x':[0,1,0,1],'y':[0,0,1,1],'actual':[1.,2.,3.,np.nan],'m':[1,2,3,4]})
        pairs=differences(frame,1,['m']);self.assertEqual(len(pairs),2)
        self.assertEqual(sorted(pairs.actual),[-2.,-1.])

    def test_baseline(self):
        m=OrdinalTransport().fit([[1.,-1.],[0.,2.]])
        a=m.evaluate(np.array([1.,-2.,0.]),np.array([1.,-1.,0.]),0)
        b=m.evaluate(np.array([1.,-2.,0.]),np.zeros(3),.2)
        self.assertEqual(a,b)

if __name__=='__main__':unittest.main()
