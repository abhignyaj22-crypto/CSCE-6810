import unittest
import numpy as np
import torch
from marrowflow.geometry import TissueGraph
from marrowflow.model import MeanVelocity,MarrowModel,alr,probabilities,count_loss
from marrowflow.study import Study,target
from marrowflow.data import Slide,SyntheticSource


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7);torch.set_num_threads(2)
        self.grid=np.array([[0,0],[1,0],[0,1],[1,1],[3,3]])
        self.graph=TissueGraph(self.grid)
        self.counts=torch.tensor([[2.,3,15],[1,2,20],[0,0,0],[3,2,8],[1,1,5]])
        self.patches=torch.rand(5,4,1,16,16)

    def test_graph_constant_and_mass(self):
        g=self.graph;x=torch.ones(5,3)
        self.assertTrue(torch.equal(g.diffuse(x),x))
        self.assertTrue(torch.equal(g.pool(self.counts).sum(0),self.counts.sum(0)))
        self.assertEqual(g.degree[-1].item(),0)

    def test_probabilities_and_missing(self):
        p=probabilities(alr(self.counts));self.assertTrue(torch.allclose(p.sum(1),torch.ones(5)))
        self.assertTrue(np.isnan(target(self.counts.numpy())[2]).all())
        self.assertTrue(torch.isfinite(count_loss(p,self.counts)))

    def test_coarse_incomplete(self):
        s=Slide('a','b',self.grid,self.patches.numpy(),self.counts.numpy().astype(int))
        c,_,ok=Study.coarse(s);self.assertEqual(ok.tolist(),[False,True]);self.assertEqual(c.sum(),self.counts.sum())

    def test_all_variants_backward_and_inference(self):
        for options in [{},{'view':'geometry'},{'view':'shifted'},{'alignment':.05,'flow':.1},{'gaussian':.1},{'flow':.1,'instantaneous':True}]:
            with self.subTest(options=options):
                m=MarrowModel(16,2,**options);loss,_=m.loss(self.patches,self.graph,self.counts);loss.backward()
                self.assertTrue(torch.isfinite(loss));self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
                p,q=m.predict(self.patches,self.graph,3,torch.Generator().manual_seed(1));self.assertTrue(torch.allclose(p.sum(-1),torch.ones_like(p[:,:,0]),atol=1e-6));self.assertTrue(torch.allclose(q.sum(-1),torch.ones_like(q[:,:,0]),atol=1e-6))

    def test_meanflow_jvp(self):
        class LinearVelocity(MeanVelocity):
            def forward(self,z,r,t,context,graph):return 2*z+3*t+4*r
        m=LinearVelocity(8,2);z=torch.randn(5,2);v=torch.randn_like(z);r,t=torch.tensor(.2),torch.tensor(.7)
        _,d=torch.func.jvp(lambda z,r,t:m(z,r,t,None,self.graph),(z,r,t),(v,torch.zeros_like(r),torch.ones_like(t)))
        self.assertTrue(torch.allclose(d,2*v+3))

    def test_permutation_equivariance(self):
        idx=np.array([4,2,0,3,1]);m=MarrowModel(16,2);m.eval()
        with torch.no_grad():
            h,_,_=m.encode(self.patches,self.graph);v,_,_=m.encode(self.patches[idx],TissueGraph(self.grid[idx]))
        self.assertTrue(torch.allclose(v,h[idx],atol=1e-5))

if __name__=='__main__':unittest.main()
