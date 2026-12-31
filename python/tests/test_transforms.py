import math

import lsst.gauss2d.fit as g2f
import pytest

limits = g2f.LimitsD(min=0.49, max=6.01)


@pytest.mark.parametrize(
    "transform",
    [
        g2f.InverseTransformD(),
        g2f.LogTransformD(),
        g2f.Log10TransformD(),
        g2f.LogitTransformD(),
        g2f.JanskyToABMagTransformD(),
        g2f.NanojanskyToABMagTransformD(),
        g2f.LogitLimitedTransformD(limits=limits),
        g2f.LogitLimitedTransformD(limits=limits, factor=2.0),
        g2f.LogitLimitedTransformD(limits=limits, factor=0.3),
    ],
    ids=str,
)
@pytest.mark.parametrize("x", [0.55, 0.7, 0.95])
def test_transform(transform, x):
    step = 1e-6 * x
    derivative = (transform.forward(x + step) - transform.forward(x - step)) / (2 * step)
    assert transform.derivative(x) == pytest.approx(derivative, rel=1e-5)
    assert transform.reverse(transform.forward(x)) == pytest.approx(x, rel=1e-10)


def test_logit_limited_derivative_at_limits():
    transform = g2f.LogitLimitedTransformD(limits=limits)
    assert transform.derivative(limits.min) == math.inf
    assert transform.derivative(limits.max) == math.inf
