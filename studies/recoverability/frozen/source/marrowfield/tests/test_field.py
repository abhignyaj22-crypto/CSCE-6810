import unittest
import numpy as np
from marrowfield.features import FieldSlide,TextureEncoder
from marrowfield.study import RelativeField,abundance,pair_metrics

class FieldTests(unittest.TestCase):
    def test_pairs_ignore_offset(self):
        grid=np.array([[0,0],[1,0],[2,0]])
        a=np.array([1.,2.,3.]);b=a+10
        m=list(pair_metrics(grid,a,b,[1]))[0]
        self.assertEqual(m['pairs'],2);self.assertEqual(m['difference_mae'],0);self.assertEqual(m['concordance'],1)
    def test_constant_ties(self):
        m=list(pair_metrics(np.array([[0,0],[1,0]]),np.array([1.,2.]),np.ones(2),[1]))[0]
        self.assertEqual(m['concordance'],.5)
    def test_missing(self):
        self.assertTrue(np.isnan(abundance(np.array([[0,0],[1,2]]))[0,0]))
    def test_native_shape(self):
        a,b=TextureEncoder([1,2,4,8]).pair(np.random.default_rng(1).random((96,96)),.5,48)
        self.assertEqual(a.shape,b.shape);self.assertTrue(np.isfinite(a).all())
    def test_centering(self):
        g=np.array([[0,0],[1,0],[2,0]]);x=np.arange(3.)[:,None];c=np.array([[1,10],[2,10],[4,10]])
        s=[FieldSlide(str(i),str(i),g,c,x,x) for i in range(3)]
        m=RelativeField(1).fit(s,'native_local',0)
        self.assertAlmostEqual(m.predict(s[0],'native_local').mean(),0.,places=10)

if __name__=='__main__':unittest.main()
