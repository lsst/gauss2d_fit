"""Test the derivatives of small models against finite differences."""

import lsst.gauss2d as g2d
import lsst.gauss2d.fit as g2f
import numpy as np
import pytest

SHAPE = (31, 33)


@pytest.fixture(scope="module")
def channel():
    return g2f.Channel.get("i")


def make_psf_model():
    model = g2f.PsfModel(
        [
            g2f.GaussianComponent(
                ellipse=g2f.GaussianParametricEllipse(1.5, 1.4, 0.1),
                centroid=None,
                integral=g2f.LinearIntegralModel([(g2f.Channel.NONE, g2f.IntegralParameterD(1.0))]),
            )
        ]
    )
    for param in model.parameters():
        param.fixed = True
    return model


def make_model(channel, components, priors=(), sigma_inv=None, mask_inv=None):
    """Make a model of one source, with data that are equal to the model."""
    data = g2f.DataD(
        [
            g2f.ObservationD(
                channel=channel,
                image=g2d.ImageD(np.zeros(SHAPE)),
                sigma_inv=g2d.ImageD(np.ones(SHAPE) if sigma_inv is None else sigma_inv),
                mask_inv=g2d.ImageB(np.ones(SHAPE, dtype=bool) if mask_inv is None else mask_inv),
            )
        ]
    )
    model = g2f.ModelD(data, [make_psf_model()], [g2f.Source(components)], list(priors))
    model.setup_evaluators(g2f.EvaluatorMode.image)
    model.evaluate()
    data[0].image.data.flat = model.outputs[0].data.flat
    return model


def make_sersic(channel, sersicindex=1.0, flux=100.0):
    """Make a Sersic component, and return it with its parameters."""
    log10 = g2f.Log10TransformD()
    params = {
        "size_x": g2f.ReffXParameterD(2.5, transform=log10),
        "size_y": g2f.ReffYParameterD(2.0, transform=log10),
        "rho": g2f.RhoParameterD(
            0.4, transform=g2f.LogitLimitedTransformD(limits=g2f.LimitsD(min=-0.999, max=0.999))
        ),
        "flux": g2f.IntegralParameterD(flux, transform=log10),
        "sersicindex": g2f.SersicMixComponentIndexParameterD(
            sersicindex, transform=g2f.LogitLimitedTransformD(limits=g2f.LimitsD(min=0.49, max=6.01))
        ),
    }
    params["ellipse"] = g2f.SersicParametricEllipse(params["size_x"], params["size_y"], params["rho"])
    component = g2f.SersicMixComponent(
        ellipse=params["ellipse"],
        centroid=g2f.CentroidParameters(
            g2f.CentroidXParameterD(16.2, fixed=True), g2f.CentroidYParameterD(15.6, fixed=True)
        ),
        integral=g2f.LinearIntegralModel([(channel, params["flux"])]),
        sersicindex=params["sersicindex"],
    )
    return component, params


def get_index(model, param):
    """Return the row of the Hessian that belongs to a parameter."""
    params = []
    for free in model.parameters(paramfilter=g2f.ParamFilter(fixed=False)):
        if free not in params:
            params.append(free)
    return params.index(param)


def test_loglike_grad_prior(channel):
    component, params = make_sersic(channel)
    param = params["sersicindex"]
    prior = g2f.GaussianPrior(param, param.transform.forward(2.0), 0.3, True)
    model = make_model(channel, [component], [prior])
    idx = get_index(model, param)
    values, step, value = [], 1e-5, param.value_transformed
    model.setup_evaluators(g2f.EvaluatorMode.loglike)
    for sign in (1, -1):
        param.value_transformed = value + sign * step
        values.append(sum(model.evaluate()))
    param.value_transformed = value
    expected = (values[0] - values[1]) / (2 * step)
    assert abs(expected) > 1
    # The log likelihood of evaluate() has the priors, and so has its gradient
    assert model.compute_loglike_grad()[idx] == pytest.approx(expected, rel=1e-4)
