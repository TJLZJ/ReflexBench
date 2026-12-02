import unittest
import jax
import jax.numpy as jnp
import numpy as np
from rtc import guided_velocity,prefix_weights


class RTCTests(unittest.TestCase):
    def test_time_reversal_matches_forward_time_reference(self):
        x=jnp.arange(16,dtype=jnp.float32).reshape(1,2,8)/10
        y=jnp.ones_like(x)*2
        weights=jnp.ones_like(x)
        for t in (1.,.7,.2):
            def backward_velocity(z): return z*.3+.2
            forward=1-t
            def denoiser(z):
                v=-backward_velocity(z)
                return z+v*(1-forward),v
            clean,vjp,v=jax.vjp(denoiser,x,has_aux=True)
            correction=vjp((y-clean)*weights)[0]
            weight=min(t/max(forward,1e-12)*((forward**2+t**2)/t**2),5.)
            expected=-(v+weight*correction)
            np.testing.assert_allclose(guided_velocity(backward_velocity,x,t,y,weights),expected,rtol=1e-6)

    def test_no_prefix_has_no_guidance(self):
        x=jnp.ones((1,10,32))
        velocity=lambda z:z*.2
        np.testing.assert_allclose(guided_velocity(velocity,x,.5,x*8,jnp.zeros_like(x)),velocity(x))
        np.testing.assert_array_equal(prefix_weights(0,0,10),np.zeros(10))

    def test_committed_prefix_and_soft_tail(self):
        w=np.asarray(prefix_weights(2,7,10))
        np.testing.assert_allclose(w[:2],1)
        self.assertTrue(np.all(np.diff(w[2:7])<0))
        np.testing.assert_array_equal(w[7:],0)

if __name__ == "__main__": unittest.main()
