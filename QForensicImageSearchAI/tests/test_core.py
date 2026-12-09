import unittest,torch,numpy as np
from model import Quantum,Model
from main import metrics
class Core(unittest.TestCase):
 def test_quantum(self):
  q=Quantum(16,4); self.assertEqual(sum(p.numel() for p in q.parameters()),160); q=Quantum(4,2); x=torch.randn(2,8,requires_grad=True); y=q(x); self.assertEqual(y.shape,(2,12)); y.sum().backward(); self.assertTrue(torch.isfinite(x.grad).all()); self.assertTrue((y.abs()<=1.0001).all())
 def test_zero(self):
  q=Quantum(4,2); q.theta.data.zero_(); self.assertTrue(torch.allclose(q(torch.zeros(1,8)),torch.ones(1,12)))
 def test_metrics(self):
  r=[dict(id='a',label='1')]; g=[dict(id='b',label='1'),dict(id='c',label='2')]; m=metrics(np.array([[1.,0.]]),np.eye(2),r,g); self.assertEqual(m['mean']['AP'],1); self.assertEqual(m['mean']['P@5'],.2)
if __name__=='__main__':unittest.main()
