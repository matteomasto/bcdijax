import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax_finufft import nufft1, nufft2, nufft3

print(jax.devices())

N = 64
M = 10_000
key = jax.random.PRNGKey(0)
k1, k2, k3 = jax.random.split(key, 3)

# nonuniform points in [-pi, pi)
x = jax.random.uniform(k1, (M,), minval=-jnp.pi, maxval=jnp.pi)
y = jax.random.uniform(k2, (M,), minval=-jnp.pi, maxval=jnp.pi)
c = (jax.random.normal(k3, (M,)) + 1j * jax.random.normal(k3, (M,))).astype(jnp.complex128)

# type 1: nonuniform -> uniform
f1 = nufft1((N, N), c, x, y, eps=1e-9)
print("type1", f1.shape, f1.dtype, f1.devices())

# type 2: uniform -> nonuniform
c2 = nufft2(f1, x, y, eps=1e-9)
print("type2", c2.shape, c2.dtype, c2.devices())

# type 3: nonuniform -> nonuniform
s = jax.random.uniform(k1, (M,), minval=-10, maxval=10)
t = jax.random.uniform(k2, (M,), minval=-10, maxval=10)
f3 = nufft3(c, x, y, s, t, eps=1e-9)
print("type3", f3.shape, f3.dtype, f3.devices())