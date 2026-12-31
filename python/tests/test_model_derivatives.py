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


@pytest.mark.parametrize("options", [None, g2f.HessianOptions(return_negative=False)])
@pytest.mark.parametrize("sersicindex", [0.7, 1.0, 3.0, 5.5])
def test_hessian_gaussian_prior(channel, sersicindex, options):
    component, params = make_sersic(channel, sersicindex=sersicindex)
    param, stddev = params["sersicindex"], 0.3
    prior = g2f.GaussianPrior(param, param.transform.forward(1.0), stddev, True)
    model = make_model(channel, [component], [prior])
    idx = get_index(model, param)
    # The prior is Gaussian in the transformed parameter
    derivative = param.transform.derivative(param.value)
    for transformed, expected in ((True, 1 / stddev**2), (False, (derivative / stddev) ** 2)):
        hessians = [
            model.compute_hessian(transformed=transformed, include_prior=include, options=options).data.copy()
            for include in (False, True)
        ]
        difference = hessians[1] - hessians[0]
        assert difference[idx, idx] == pytest.approx(-expected, rel=1e-3)
        difference[idx, idx] = 0
        np.testing.assert_allclose(difference, 0, atol=1e-3 * expected)


def test_hessian_shape_prior(channel):
    component, params = make_sersic(channel)
    log10 = g2f.Log10TransformD()
    prior = g2f.ShapePrior(
        params["ellipse"],
        g2f.ParametricGaussian1D(
            g2f.MeanParameterD(1.0, transform=log10, fixed=True), g2f.StdDevParameterD(0.3, fixed=True)
        ),
        g2f.ParametricGaussian1D(
            g2f.MeanParameterD(0.5, transform=log10, fixed=True), g2f.StdDevParameterD(0.2, fixed=True)
        ),
    )
    model = make_model(channel, [component], [prior])
    names = ("size_x", "size_y", "rho")
    order = [get_index(model, params[name]) for name in names]
    # Derivatives of the residuals by the values of the parameters
    jacobian = []
    for name in names:
        value, step, residuals = params[name].value, 1e-5, []
        for sign in (1, -1):
            params[name].value = value + sign * step
            residuals.append(np.array(prior.evaluate().residuals))
        params[name].value = value
        jacobian.append((residuals[0] - residuals[1]) / (2 * step))
    jacobian = np.array(jacobian)
    with_prior, without = (
        model.compute_hessian(transformed=False, include_prior=include).data.copy()
        for include in (True, False)
    )
    np.testing.assert_allclose(
        (with_prior - without)[np.ix_(order, order)], -jacobian @ jacobian.T, rtol=1e-3, atol=1e-3
    )


def test_hessian_return_negative(channel):
    # The covariances are large if only a part of the source is observed
    sigma_inv = np.ones(SHAPE)
    sigma_inv[:, :14] = 0
    component, params = make_sersic(channel, sersicindex=1.5, flux=1000.0)
    model = make_model(channel, [component], sigma_inv=sigma_inv)
    from_jacobian = model.compute_hessian(transformed=False).data.copy()
    options = g2f.HessianOptions(return_negative=True, findiff_frac=1e-6, findiff_add=1e-6)
    hessian = model.compute_hessian(transformed=False, options=options).data.copy()
    assert (np.diag(hessian) < 0).all()
    assert (from_jacobian > 0).any()
    norm = np.sqrt(np.outer(np.diag(from_jacobian), np.diag(from_jacobian)))
    np.testing.assert_allclose(hessian / norm, from_jacobian / norm, atol=1e-2)
    errors = [np.sqrt(np.diag(np.linalg.inv(-matrix))) for matrix in (hessian, from_jacobian)]
    np.testing.assert_allclose(errors[0], errors[1], rtol=0.1)


def test_total_flux(channel):
    flux = g2f.IntegralParameterD(50.0, transform=g2f.Log10TransformD())
    fractions = [g2f.ProperFractionParameterD(0.3), g2f.ProperFractionParameterD(1.0, fixed=True)]
    centroid = g2f.CentroidParameters(
        g2f.CentroidXParameterD(16.2, fixed=True), g2f.CentroidYParameterD(15.6, fixed=True)
    )
    integral = g2f.LinearIntegralModel([(channel, flux)])
    components = []
    for idx, (sigma, fraction) in enumerate(zip((1.5, 3.0), fractions)):
        integral = g2f.FractionalIntegralModel([(channel, fraction)], integral, idx == 1)
        components.append(
            g2f.GaussianComponent(
                centroid=centroid,
                ellipse=g2f.GaussianParametricEllipse(
                    g2f.SigmaXParameterD(sigma, fixed=True),
                    g2f.SigmaYParameterD(sigma, fixed=True),
                    g2f.RhoParameterD(0.0, fixed=True),
                ),
                integral=integral,
            )
        )
    model = make_model(channel, components)
    model.setup_evaluators(g2f.EvaluatorMode.jacobian, force=True)
    model.evaluate()
    assert model.verify_jacobian(findiff_frac=1e-6, findiff_add=1e-6, atol=1e-6, rtol=1e-4) == []
    hessians = [
        model.compute_hessian(transformed=False, options=options).data.copy()
        for options in (None, g2f.HessianOptions(False, 1e-6, 1e-6))
    ]
    np.testing.assert_allclose(hessians[0], hessians[1], rtol=1e-3)


def test_mask(channel):
    mask_inv = np.ones(SHAPE, dtype=bool)
    mask_inv[3, 4] = False
    component, params = make_sersic(channel)
    model = make_model(channel, [component], mask_inv=mask_inv)
    model.data[0].image.data[3, 4] = 1e3
    model.setup_evaluators(g2f.EvaluatorMode.loglike)
    assert sum(model.evaluate()) == pytest.approx(0, abs=1e-10)
    assert (model.data[0].sigma_inv.data == 1).all()
    np.testing.assert_allclose(model.compute_loglike_grad(include_prior=False), 0, atol=1e-10)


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


def test_fixed_parameter_with_prior(channel):
    component, params = make_sersic(channel)
    param = params["sersicindex"]
    prior = g2f.GaussianPrior(param, param.transform.forward(2.0), 0.3, True)
    model = make_model(channel, [component], [prior])
    n_free = len(model.compute_hessian().data)
    param.fixed = True
    for options in (None, g2f.HessianOptions(return_negative=False)):
        hessians = [
            model.compute_hessian(include_prior=include, options=options).data.copy()
            for include in (False, True)
        ]
        assert hessians[0].shape == (n_free - 1, n_free - 1)
        np.testing.assert_array_equal(hessians[0], hessians[1])
