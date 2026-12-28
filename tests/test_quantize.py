import importlib.util
from io import BytesIO
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
class Quantization(unittest.TestCase):
    def test_browser_weights_including_output_layer(self):
        from tools.quantize import roundtrip
        w=np.random.default_rng(21).normal(size=(96,144)).astype('e')
        for bits in (3,4,8,16):
            f=BytesIO()
            expected,size=roundtrip(w,bits,sink=f)
            raw=f.getvalue()
            self.assertEqual(len(raw),size)
            if bits==16:
                self.assertEqual(raw,w.tobytes())
                continue
            groups=w.size//32
            low,step=np.frombuffer(raw,'<f2',2*groups).reshape(2,-1,1,144).astype('f')
            planes=np.unpackbits(np.frombuffer(raw,'B',offset=4*groups)).reshape(bits,-1,32,144)
            code=sum(p<<i for i,p in enumerate(planes))
            restored=(low+step*code).reshape(w.shape).astype('e')
            np.testing.assert_array_equal(restored,expected)

    def test_input_blocks_and_storage(self):
        from tools.quantize import BITS, roundtrip
        w = np.arange(64*5,dtype='e').reshape(64,5)
        w[:32,1] = -2
        w[32:,1] = 4
        w[:,2] *= -1
        before = w.copy()
        for bits in BITS:
            decoded, size = roundtrip(w,bits)
            self.assertEqual(size, w.size*(bits+1)//8)
            self.assertEqual(decoded.dtype,w.dtype)
            np.testing.assert_array_equal(decoded[:,1],w[:,1])
            # Separate extrema in every 32-element block of each output.
            for start in (0,32):
                block = w[start:start+32].astype('f')
                step = (np.ptp(block,axis=0)/(2**bits-1)).astype('e').astype('f')
                error = abs(block-decoded[start:start+32])
                self.assertTrue(np.all(error <= step/2+.25))
        np.testing.assert_array_equal(before,w)
        bias = w[0]
        self.assertIs(roundtrip(bias,2)[0],bias)

    def test_swapped_partnerships_and_timeout(self):
        from tools.quantize import stats
        games = np.zeros((8,9),'i')
        games[:,8] = [0,1, 1,0, 0,0, -1,1]
        result = stats(games)
        self.assertEqual((result['wins'],result['timeouts']),(4,1))
        self.assertEqual((result['both'],result['neither']),(1,1))
        shares = np.array([1.,0.,.5,.75])
        self.assertEqual(result['share'],shares.mean())
        self.assertAlmostEqual(result['ci95'],1.96*shares.std(ddof=1)/2)
