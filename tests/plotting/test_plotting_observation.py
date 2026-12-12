"""Current expected/noisy Observation artists and expected source S/N units."""

import numpy as np
import pytest

from hwoslaps.plotting import plot_observation

pytestmark = pytest.mark.backend


def test_fine_plot_uses_true_detector_pointing_and_kernel_spacing(plt, minimal_mapping):
    from hwoslaps import simulate
    from hwoslaps.plotting import plot_kernel

    minimal_mapping["observation"]["rendering"] = {"kind": "fine", "factor": 2, "phase_yx": [1., -.5]}
    minimal_mapping["psf"]["truth"].update(kind="fine_kernel", stage="optical_power",
                                           centre="symmetric", pixel_scale_arcsec=.025)
    observation = simulate(minimal_mapping, subhalo=None, noise_seed=None)
    ax = plot_observation(observation, "expected")
    assert ax.images[0].get_extent() == pytest.approx((-1.05, 1., -.975, 1.075))
    ax = plot_kernel(observation.psfs.single, log=False)
    assert ax.images[0].get_extent() == pytest.approx((-.0875, .0875, -.0875, .0875))


def test_observation_plots_draw_current_arrays_and_expected_source_snr(plt, observation_product):
    observation = observation_product
    for current in (observation, observation.draw(71)):
        expected_snr = (current.light_rate_by_plane_e_per_s["source"] * 17. / 2.5) / current.noise_map_adu
        expected = {"data": current.data_adu, "expected": current.expected_adu,
                    "noise": current.noise_map_adu, "snr": expected_snr}
        for quantity, values in expected.items():
            _, ax = plt.subplots()
            assert plot_observation(current, quantity, ax=ax) is ax
            np.testing.assert_array_equal(ax.images[0].get_array(), values)
            assert ax.images[0].origin == "upper"
            assert ax.images[0].get_extent() == pytest.approx((-1.025, 1.025, -1.025, 1.025))
            if quantity == "snr":
                assert ax.get_title() == "Expected source S/N"
            elif quantity == "data":
                assert ax.get_title() == ("Expected data (ADU)" if current.kind == "expected" else "Observed data (ADU)")
        with pytest.raises(ValueError, match="quantity"):
            plot_observation(current, "absent")
