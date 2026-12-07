import unittest
import numpy as np
from experiment import item,render,get_view,hsv,hog,metrics,unit,fuse,evaluate
class Tests(unittest.TestCase):
    def test_render(self):
        a=render(item(1,566,'test'),10,'high','q');b=render(item(1,566,'test'),10,'high','q');self.assertTrue(np.array_equal(a.image,b.image));self.assertTrue(np.any(a.mask));self.assertEqual(get_view(a,'crop').shape,(128,128,3));self.assertEqual(get_view(a,'mask').shape,(128,128,3))
    def test_features(self):
        a=render(item(1,566,'test'),10,'low','q');self.assertAlmostEqual(float(np.linalg.norm(hsv(a.image))),1,places=5);self.assertAlmostEqual(float(np.linalg.norm(hog(a.image))),1,places=5)
    def test_metrics(self):
        m=metrics([1,2,6,1]);self.assertEqual(m['top1'],.5);self.assertEqual(m['top5'],.75);self.assertAlmostEqual(m['mrr'],(1+.5+1/6+1)/4)
    def test_ranking(self):
        a=render(item(0,0,'test'),10,'catalog','g0');b=render(item(1,0,'test'),10,'catalog','g1');q=render(item(0,0,'test'),11,'low','q');r,rank=evaluate([('full','mock',np.array([[1.,0.]]),np.eye(2))],[q],[a,b]);self.assertEqual(r[0]['top1'],1);self.assertTrue(rank['mock/full'][0]['matches'][0]['correct'])
    def test_fuse(self):
        a=unit([[1,2],[3,4]]);b=unit([[5,1],[4,1]]);f=fuse([a,b],[.3,.7]);np.testing.assert_allclose(f@f.T,.3*(a@a.T)+.7*(b@b.T),atol=1e-6)
if __name__=='__main__':unittest.main()
