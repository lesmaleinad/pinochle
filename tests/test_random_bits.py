import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
class RandomBits(unittest.TestCase):
    def test_sign_blocks(self):
        from tools.random_bits import binary
        x=np.zeros((64,2),'e')
        x[:16,0]=-1
        x[16:32,0]=3
        x[32:,1]=-7
        y=binary(x)
        self.assertEqual(y.dtype,x.dtype)
        np.testing.assert_array_equal(y[:16,0],-2)
        np.testing.assert_array_equal(y[16:32,0],2)
        np.testing.assert_array_equal(y[32:],x[32:])
        np.testing.assert_array_equal(x[16:32,0],3)

    def test_phase_specific_quartiles(self):
        from tools.random_bits import margins
        close,clear=margins(np.repeat([0,4],4),np.array([1,3,4,2,100,300,200,400]))
        np.testing.assert_array_equal(np.flatnonzero(close),[0,4])
        np.testing.assert_array_equal(np.flatnonzero(clear),[2,7])

    def test_matched_masks_and_energy(self):
        from tools.random_bits import cp, roster, MATRICES, HAND_FEATURES
        if not cp.cuda.runtime.getDeviceCount():
            self.skipTest('CUDA device required')
        rng=np.random.default_rng(5)
        x=[rng.normal(size=(512,64) if i in MATRICES else (64,)).astype('e')
           for i in range(9)]
        it=roster(x)
        for label in ('base','q2_10_A','noise2_10_A','column2_10_A'):
            name,w=next(it)
            self.assertEqual(name,label)
            if label=='base':
                base=w
                continue
            for i in (1,3,5,7):
                self.assertIs(base[i],w[i])
            delta=[w[i].get().astype('f')-x[i] for i in MATRICES]
            if label=='q2_10_A':
                reference=delta
                continue
            for i,d,r in zip(MATRICES,delta,reference):
                self.assertTrue((d[r!=0]!=0).mean()>.99)
                self.assertTrue((d!=0).mean()<.12)
                if label.startswith('column'):
                    shape=(-1,HAND_FEATURES if i==8 else len(d),64)
                    d,r=d.reshape(shape),r.reshape(shape)
                    np.testing.assert_allclose((d*d).sum(1),(r*r).sum(1),rtol=.005)
                else:
                    np.testing.assert_allclose((d*d).sum(),(r*r).sum(),rtol=.001)
            for i in MATRICES:
                np.testing.assert_array_equal(base[i].get(),x[i])
