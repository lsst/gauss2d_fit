import lsst.gauss2d.fit as g2f


def test_bindings():
    errors = []
    for name_class in dir(g2f):
        klass = getattr(g2f, name_class)

        if callable(klass):
            try:
                obj = klass()
            except ValueError:
                # Likely non-trivial __init__
                continue
            except TypeError as e:
                msg = str(e)
                if not (msg.endswith("No constructor defined!")
                        or msg.startswith("__init__(): incompatible constructor arguments.")):
                    errors.append(e)
            # str and repr should not raise
            try:
                repr(obj)
            except Exception as e:
                errors.append(e)
            try:
                str(obj)
            except Exception as e:
                errors.append(e)

    if errors:
        print('\n'.join((str(e) for e in errors)))
        assert not 'errors not empty; see stdout'


def test_hessian_options():
    options = g2f.HessianOptions(return_negative=True, findiff_frac=1e-3, findiff_add=1e-5)
    assert (options.return_negative, options.findiff_frac, options.findiff_add) == (True, 1e-3, 1e-5)
    options.findiff_frac = 1e-6
    options.findiff_add = 0
    assert (options.return_negative, options.findiff_frac, options.findiff_add) == (True, 1e-6, 0)


def test_shape_prior_options():
    options = g2f.ShapePriorOptions(delta_jacobian=1e-4, size_maj_floor=1e-3, axrat_floor=1e-2)
    assert (options.delta_jacobian, options.size_maj_floor, options.axrat_floor) == (1e-4, 1e-3, 1e-2)
    options.axrat_floor = 0.1
    assert (options.size_maj_floor, options.axrat_floor) == (1e-3, 0.1)


def test_sersic_index_ratios():
    interpolator = g2f.LinearSersicMixInterpolator(4)
    index = g2f.SersicMixComponentIndexParameterD(value=2.1, interpolator=interpolator)
    integralsizes = interpolator.integralsizes(2.1)
    assert index.order == len(integralsizes)
    for idx, integralsize in enumerate(integralsizes):
        assert index.get_integralratio(idx) == integralsize.integral
        assert index.get_sizeratio(idx) == integralsize.sigma
