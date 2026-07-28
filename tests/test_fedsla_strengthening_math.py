#!/usr/bin/env python3
import math, numpy as np
# parameter counts
assert 2*1*(5+64)==138 and 2*2*(5+64)==276 and 2*4*(5+64)==552
# transient drift bound recurrence reaches the closed form
eta=.01;mu=10.;G=3.;E=5;d=0.
for _ in range(E):d=(1-eta*mu)*d+eta*G
closed=G/mu*(1-(1-eta*mu)**E)
assert abs(d-closed)<1e-12
# Eckart–Young tail energy sanity check
s=np.array([5.,2.,1.]); assert math.isclose(np.sqrt((s[1:]**2).sum()),math.sqrt(5.))
print('[FEDSLA STRENGTHENING MATH PASS]')
