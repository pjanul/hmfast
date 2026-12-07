import os
from functools import partial

import jax
import jax.numpy as jnp
import mcfit
import numpy as np

from hmfast.halos.massdef import MassDefinition, mass_translator
from hmfast.halos.profiles import HaloProfile
from hmfast.utils import Const, hankel_transform


class PressureProfile(HaloProfile):
    """
    Parent electron pressure profile class from which pressure profile classes inherit.

    Child profile classes must implement :meth:`real` and :meth:`fourier`.
    """

class GNFWPressureProfile(PressureProfile):
    """
    Electron pressure profile from `Nagai, Kravtsov & Vikhlinin (2007) <https://ui.adsabs.harvard.edu/abs/2007ApJ...668....1N/abstract>`_.

    The defaults are the universal profile of `Arnaud et al. (2010) <https://ui.adsabs.harvard.edu/abs/2010A%26A...517A..92A/abstract>`_
    (their Eq. 12, with :math:`\\alpha_P = 0.12` and :math:`P_0 \\propto h_{70}^{-3/2}`), with hydrostatic mass bias :math:`B = 1.25`.

    The profile is evaluated as a function of the comoving radius :math:`r`,
    and its normalization and shape are defined using the native :math:`500c`
    calibration mass and radius.

    .. math::

        P_e(r, M, z) = P_{500c}\\, P_0
        \\left(c_{500} x\\right)^{-\\gamma}
        \\left[1 + \\left(c_{500} x\\right)^{\\alpha}\\right]^{(\\gamma-\\beta)/\\alpha}
        \\tag{1}

    Here we define the dimensionless radius :math:`x \\equiv \\frac{r}{\\tilde{r}_{500c}}`,
    where :math:`\\tilde{r}_{500c}` is the radius computed from the
    hydrostatically-biased mass :math:`\\tilde{M}_{500c}`. The
    pressure normalization is written as:

    .. math::

        P_{500c} = 1.65\\; h_{70}^{2}\\; E(z)^{8/3}\\; \\left(\\frac{\\tilde{M}_{500c}}{0.7\\times 3\\times 10^{14}\\,M_{\\odot}}\\right)^{2/3 + \\alpha_P}\\; h_{70}^{P0\\_hexp}
        \\tag{2}

    with :math:`E(z)=H(z)/H_0`. In this notation we introduce the shorthand
    :math:`h_{70} \\equiv h / 0.7`.

    The projected Fourier-space pressure profile is evaluated as

    .. math::

        u_\\ell(\\ell, M, z) =
        \\frac{4 \\pi (1+z) r_\\Delta}{\\ell_\\Delta^2}
        \\int dx \\, x^2 \\, P_e(x, M, z)
        \\, \\frac{\\sin\\!\\left[(\\ell / \\ell_\\Delta) x\\right]}
        {(\\ell / \\ell_\\Delta) x}
        \\tag{3}

    where :math:`\\ell_\\Delta(M, z) = d_A(z) / r_\\Delta(M, z)` and
    :math:`\\chi(z) = (1+z) d_A(z)`.

    Attributes
    ----------
    x_range : tuple
        ``(x_min, x_max)`` spanning the dimensionless radial grid :math:`x = r / r_\\Delta`, log-spaced internally to tabulate the profile and define the Hankel transform, with :math:`r_\\Delta` expressed in the same units as :math:`r`.
    n_x : int
        Number of log-spaced points in the transform grid.
    P0 : float
        Dimensionless gNFW normalization :math:`P_0`.
    c500 : float
        Concentration parameter :math:`c_{500}` of the :math:`500c` pressure profile.
    alpha : float
        Intermediate-slope parameter :math:`\\alpha` of the gNFW profile.
    beta : float
        Outer-slope parameter :math:`\\beta` of the gNFW profile.
    gamma : float
        Inner-slope parameter :math:`\\gamma` of the gNFW profile.
    B : float
        Hydrostatic mass bias factor :math:`B` used in the :math:`M_{500c}` normalization.
    alpha_P : float
        Additional mass-scaling exponent entering the pressure normalization.
    P0_hexp : float
        Exponent controlling the :math:`h_{70}` scaling of the normalization. Set to ``-1`` for SZ-calibrated profiles and ``-3/2`` for X-ray-calibrated profiles.
    """

    def __init__(
        self,
        *,
        x_range=(1e-5, 4.0),
        n_x=100,
        P0=8.403,
        c500=1.177,
        alpha=1.0510,
        beta=5.4905,
        gamma=0.3081,
        B=1.25,
        alpha_P=0.12,
        P0_hexp=-1.5,
        x_out=jnp.inf,
    ):

        self.P0 = P0
        self.c500 = c500
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.B = B
        self.alpha_P = alpha_P
        self.P0_hexp = P0_hexp
        self.x_out = x_out

        self.x_range, self.n_x = (float(x_range[0]), float(x_range[1])), int(n_x)

    def _tree_flatten(self):
        # The dynamic parameters JAX should track
        leaves = (
            self.P0,
            self.c500,
            self.alpha,
            self.beta,
            self.gamma,
            self.B,
            self.alpha_P,
            self.P0_hexp,
            self.x_out,
        )
        aux_data = (self.x_range, self.n_x)
        return (leaves, aux_data)

    @classmethod
    def _tree_unflatten(cls, aux_data, leaves):
        x_range, n_x = aux_data
        # Create object without calling __init__
        obj = cls.__new__(cls)
        (
            obj.P0,
            obj.c500,
            obj.alpha,
            obj.beta,
            obj.gamma,
            obj.B,
            obj.alpha_P,
            obj.P0_hexp,
            obj.x_out,
        ) = leaves
        obj.x_range, obj.n_x = x_range, n_x
        return obj

    def update(
        self,
        *,
        P0=None,
        c500=None,
        alpha=None,
        beta=None,
        gamma=None,
        B=None,
        alpha_P=None,
        P0_hexp=None,
        x_out=None,
        x_range=None,
        n_x=None,
    ):
        """
        Return a new profile instance with updated GNFW pressure profile parameters. Any argument left as ``None`` keeps its current value.

        Parameters
        ----------
        P0 : float, optional
        c500 : float, optional
        alpha : float, optional
        beta : float, optional
        gamma : float, optional
        B : float, optional
        alpha_P : float, optional
        P0_hexp : float, optional
        x_out : float, optional
        x_range : tuple, optional
            New ``(x_min, x_max)`` for the dimensionless radial grid. Rebuilds the Hankel transform on a fresh log-spaced grid.
        n_x : int, optional
            New number of log-spaced grid points. Rebuilds the Hankel transform.

        Returns
        -------
        GNFWPressureProfile
            New profile instance with updated parameters.
        """
        leaves, aux_data = self._tree_flatten()

        new_leaves = (
            P0 if P0 is not None else self.P0,
            c500 if c500 is not None else self.c500,
            alpha if alpha is not None else self.alpha,
            beta if beta is not None else self.beta,
            gamma if gamma is not None else self.gamma,
            B if B is not None else self.B,
            alpha_P if alpha_P is not None else self.alpha_P,
            P0_hexp if P0_hexp is not None else self.P0_hexp,
            x_out if x_out is not None else self.x_out,
        )

        if x_range is not None or n_x is not None:
            new_x_range = x_range if x_range is not None else self.x_range
            new_n_x = n_x if n_x is not None else self.n_x
            aux_data = ((float(new_x_range[0]), float(new_x_range[1])), int(new_n_x))

        return self._tree_unflatten(aux_data, new_leaves)

    @jax.jit
    def real(self, halo_model, r, m, z):
        """
        Compute the electron-pressure profile.

        Parameters
        ----------
        halo_model : HaloModel
            Halo model providing the cosmology, mass-definition conversion, and halo
            radius.
        r : float or jnp.ndarray
            Comoving radius or radii in :math:`\\mathrm{Mpc}`.
        m : float or jnp.ndarray
            Halo mass or masses in physical :math:`M_\\odot`.
        z : float or jnp.ndarray
            Redshift(s).

        Returns
        -------
        jnp.ndarray
            Electron pressure profile with shape :math:`(N_r, N_m, N_z)`,
            where singleton dimensions get squeezed before return.
        """
        r, m, z = jnp.atleast_1d(r), jnp.atleast_1d(m), jnp.atleast_1d(z)
        h = halo_model.cosmology.H0 / 100.0
        E = jnp.atleast_1d(halo_model.cosmology.hubble_parameter(z)) / halo_model.cosmology.H0
        m_tilde = jnp.broadcast_to((m / self.B)[:, None], (len(m), len(z)))
        r_tilde = jnp.reshape(halo_model.mass_def.r_delta(halo_model.cosmology, m_tilde, z), (len(m), len(z)))
        # Eq. (2), times P0, shape (N_m, N_z).
        P_tilde = self.P0 * 1.65 * (h / 0.7) ** 2 * E[None, :] ** (8 / 3) * (m_tilde * h / (0.7 * 3e14)) ** (2 / 3 + self.alpha_P) * (h / 0.7) ** self.P0_hexp

        x = r[:, None, None] / ((1.0 + z[None, None, :]) * r_tilde[None, :, :])
        Pe = P_tilde[None, :, :] * (self.c500 * x) ** (-self.gamma) * (1 + (self.c500 * x) ** self.alpha) ** ((self.gamma - self.beta) / self.alpha)
        # NaN-safe: a bare `x <= x_out` would silently zero out NaN instead of propagating it.
        return jnp.squeeze(jnp.where(jnp.isnan(x) | (x <= self.x_out), Pe, 0.0))

    @jax.jit
    def fourier(self, halo_model, k, m, z):
        """
        Compute the Fourier-space electron-pressure profile.

        The shape depends on :math:`x = r / [(1+z)\\, \\tilde{r}_{500c}]` alone, so a single transform of it serves
        every halo.

        Parameters
        ----------
        halo_model : HaloModel
            Halo model providing the cosmology, mass-definition conversion, and halo
            radius.
        k : float or jnp.ndarray
            Comoving wavenumber(s) in :math:`\\mathrm{Mpc}^{-1}`.
        m : float or jnp.ndarray
            Halo mass or masses in physical :math:`M_\\odot`.
        z : float or jnp.ndarray
            Redshift(s).

        Returns
        -------
        jnp.ndarray
            Fourier-space profile with shape :math:`(N_k, N_m, N_z)`, where
            singleton dimensions get squeezed before return.
        """
        k, m, z = jnp.atleast_1d(k), jnp.atleast_1d(m), jnp.atleast_1d(z)
        h = halo_model.cosmology.H0 / 100.0
        E = jnp.atleast_1d(halo_model.cosmology.hubble_parameter(z)) / halo_model.cosmology.H0
        m_tilde = jnp.broadcast_to((m / self.B)[:, None], (len(m), len(z)))
        r_tilde = jnp.reshape(halo_model.mass_def.r_delta(halo_model.cosmology, m_tilde, z), (len(m), len(z)))
        # Eq. (2), times P0, shape (N_m, N_z).
        P_tilde = self.P0 * 1.65 * (h / 0.7) ** 2 * E[None, :] ** (8 / 3) * (m_tilde * h / (0.7 * 3e14)) ** (2 / 3 + self.alpha_P) * (h / 0.7) ** self.P0_hexp

        # Grid in x / x_end ending at 1 (x_end = x_out, or x_range[1] without a cut), so any cut lies exactly on the last node
        x_end = jnp.minimum(self.x_out, self.x_range[1])
        y = np.logspace(np.log10(self.x_range[0] / self.x_range[1]), 0.0, self.n_x)
        x = x_end * y
        r_com = r_tilde * (1.0 + z)[None, :]  # comoving
        shape = (self.c500 * x) ** (-self.gamma) * (1 + (self.c500 * x) ** self.alpha) ** ((self.gamma - self.beta) / self.alpha)
        u = x_end**3 * hankel_transform(y, shape[:, None, None], k[:, None, None] * r_com[None] * x_end, 1.0)
        return jnp.squeeze(P_tilde * r_com**3 * u)


jax.tree_util.register_pytree_node(
    GNFWPressureProfile,
    lambda obj: obj._tree_flatten(),
    lambda aux_data, children: GNFWPressureProfile._tree_unflatten(aux_data, children),
)


class B12PressureProfile(PressureProfile):
    """
    Electron pressure profile from `Battaglia et al. (2012) <https://ui.adsabs.harvard.edu/abs/2012ApJ...758...74B/abstract>`_.

    The profile is evaluated as a function of the comoving radius
    :math:`r`, but its normalization and shape are defined using the native
    :math:`200c` calibration mass and radius:

    .. math::

        P_e(r, M, z)
        = P_{200c} \\, P_0
        \\left(\\frac{x_{200c}}{x_c}\\right)^\\gamma
        \\left[1 + \\left(\\frac{x_{200c}}{x_c}\\right)^\\alpha\\right]^{-\\beta}
        \\tag{1}

    where :math:`x_{200c} = r / r_{200c}` and :math:`r_{200c}` has the same
    units as :math:`r`.
    In this implementation, :math:`\\alpha = 1` and :math:`\\gamma = -0.3`,
    and the remaining profile parameters follow the Battaglia scaling

    .. math::

        X(M_{200c}, z) = A_X
        \\left(\\frac{M_{200c}}{10^{14} M_\\odot}\\right)^{\\alpha_m^X}
        (1 + z)^{\\alpha_z^X}
        \\tag{2}

    where :math:`X \\in \\{P_0, x_c, \\beta\\}`. In the implementation, the
    input halo mass is first converted from the halo model's mass definition to
    :math:`M_{200c}`. Note that the scaling parameters must be calibrated with respect to a :math:`200c` mass definition.

    The projected Fourier-space pressure profile is evaluated as

    .. math::

        u_\\ell(\\ell, M, z) =
        \\frac{4 \\pi (1+z) r_\\Delta}{\\ell_\\Delta^2}
        \\int dx \\, x^2 \\, P_e(x, M, z)
        \\, \\frac{\\sin\\!\\left[(\\ell / \\ell_\\Delta) x\\right]}
        {(\\ell / \\ell_\\Delta) x}
        \\tag{3}

    where :math:`\\ell_\\Delta(M, z) = d_A(z) / r_\\Delta(M, z)` and
    :math:`\\chi(z) = (1+z) d_A(z)`.

    Attributes
    ----------
    x_range : tuple
        ``(x_min, x_max)`` spanning the dimensionless radial grid :math:`x = r / r_\\Delta`, log-spaced internally to tabulate the profile and define the Hankel transform, with :math:`r_\\Delta` expressed in the same units as :math:`r`.
    n_x : int
        Number of log-spaced points in the transform grid.
    A_P0 : float
        Amplitude :math:`A_{P_0}` of the pressure normalization scaling.
    A_xc : float
        Amplitude :math:`A_{x_c}` of the core-radius scaling.
    A_beta : float
        Amplitude :math:`A_\\beta` of the outer-slope scaling.
    alpha_m_P0 : float
        Mass-scaling exponent :math:`\\alpha_m^{P_0}`.
    alpha_m_xc : float
        Mass-scaling exponent :math:`\\alpha_m^{x_c}`.
    alpha_m_beta : float
        Mass-scaling exponent :math:`\\alpha_m^\\beta`.
    alpha_z_P0 : float
        Redshift-scaling exponent :math:`\\alpha_z^{P_0}`.
    alpha_z_xc : float
        Redshift-scaling exponent :math:`\\alpha_z^{x_c}`.
    alpha_z_beta : float
        Redshift-scaling exponent :math:`\\alpha_z^\\beta`.
    """

    def __init__(
        self,
        *,
        x_range=(1e-4, 1e1),
        n_x=100,
        A_P0=18.1,
        A_xc=0.497,
        A_beta=4.35,
        alpha_m_P0=0.154,
        alpha_m_xc=-0.00865,
        alpha_m_beta=0.0393,
        alpha_z_P0=-0.758,
        alpha_z_xc=0.731,
        alpha_z_beta=0.415,
        x_out=jnp.inf,
    ):

        # Physics Parameters (The Leaves)
        self.A_P0, self.A_xc, self.A_beta = A_P0, A_xc, A_beta
        self.alpha_m_P0, self.alpha_m_xc, self.alpha_m_beta = (
            alpha_m_P0,
            alpha_m_xc,
            alpha_m_beta,
        )
        self.alpha_z_P0, self.alpha_z_xc, self.alpha_z_beta = (
            alpha_z_P0,
            alpha_z_xc,
            alpha_z_beta,
        )
        self.x_out = x_out

        self.x_range, self.n_x = (float(x_range[0]), float(x_range[1])), int(n_x)

    def _tree_flatten(self):
        leaves = (
            self.A_P0,
            self.A_xc,
            self.A_beta,
            self.alpha_m_P0,
            self.alpha_m_xc,
            self.alpha_m_beta,
            self.alpha_z_P0,
            self.alpha_z_xc,
            self.alpha_z_beta,
            self.x_out,
        )
        aux_data = (self.x_range, self.n_x)
        return (leaves, aux_data)

    @classmethod
    def _tree_unflatten(cls, aux_data, leaves):
        x_range, n_x = aux_data
        obj = cls.__new__(cls)

        (
            obj.A_P0,
            obj.A_xc,
            obj.A_beta,
            obj.alpha_m_P0,
            obj.alpha_m_xc,
            obj.alpha_m_beta,
            obj.alpha_z_P0,
            obj.alpha_z_xc,
            obj.alpha_z_beta,
            obj.x_out,
        ) = leaves

        obj.x_range, obj.n_x = x_range, n_x
        return obj

    def update(
        self,
        *,
        A_P0=None,
        A_xc=None,
        A_beta=None,
        alpha_m_P0=None,
        alpha_m_xc=None,
        alpha_m_beta=None,
        alpha_z_P0=None,
        alpha_z_xc=None,
        alpha_z_beta=None,
        x_out=None,
        x_range=None,
        n_x=None,
    ):
        """
        Return a new profile instance with updated B12 parameters.

        Parameters
        ----------
        A_P0, A_xc, A_beta, alpha_m_P0, alpha_m_xc, alpha_m_beta, alpha_z_P0, alpha_z_xc, alpha_z_beta, x_out : float, optional
            Replacement values for the corresponding class attributes. Any argument left as ``None`` keeps its current value.
        x_range : tuple, optional
            New ``(x_min, x_max)`` for the dimensionless radial grid. Rebuilds the Hankel transform on a fresh log-spaced grid.
        n_x : int, optional
            New number of log-spaced grid points. Rebuilds the Hankel transform.

        Returns
        -------
        B12PressureProfile
            New profile instance with updated parameters.
        """
        leaves, aux_data = self._tree_flatten()

        new_leaves = (
            A_P0 if A_P0 is not None else self.A_P0,
            A_xc if A_xc is not None else self.A_xc,
            A_beta if A_beta is not None else self.A_beta,
            alpha_m_P0 if alpha_m_P0 is not None else self.alpha_m_P0,
            alpha_m_xc if alpha_m_xc is not None else self.alpha_m_xc,
            alpha_m_beta if alpha_m_beta is not None else self.alpha_m_beta,
            alpha_z_P0 if alpha_z_P0 is not None else self.alpha_z_P0,
            alpha_z_xc if alpha_z_xc is not None else self.alpha_z_xc,
            alpha_z_beta if alpha_z_beta is not None else self.alpha_z_beta,
            x_out if x_out is not None else self.x_out,
        )

        if x_range is not None or n_x is not None:
            new_x_range = x_range if x_range is not None else self.x_range
            new_n_x = n_x if n_x is not None else self.n_x
            aux_data = ((float(new_x_range[0]), float(new_x_range[1])), int(new_n_x))

        return self._tree_unflatten(aux_data, new_leaves)

    _PRESETS = {
        "agn": dict(
            A_P0=18.1,
            A_xc=0.497,
            A_beta=4.35,
            alpha_m_P0=0.154,
            alpha_m_xc=-0.00865,
            alpha_m_beta=0.0393,
            alpha_z_P0=-0.758,
            alpha_z_xc=0.731,
            alpha_z_beta=0.415,
        ),
    }

    def calibrate(self, model_key):
        """
        Return a new profile with shape parameters set to a named Battaglia et al. (2012) calibration.
        This acts as a wrapper around :meth:`update` that allows setting all nine shape parameters at once based on the calibration name.

        Parameters
        ----------
        model_key : str
            Case-insensitive calibration name.  Supported values: ``'agn'``.

        Returns
        -------
        B12PressureProfile
            New profile instance with all nine shape parameters replaced. The radial
            grid (``x_range``/``n_x``) and truncation radius ``x_out`` are preserved unchanged.

        """
        key = model_key.lower()
        if key not in self._PRESETS:
            raise ValueError(
                f"Unknown calibration '{model_key}'. Choose from: {list(self._PRESETS)}."
            )
        return self.update(**self._PRESETS[key])

    @jax.jit
    def real(self, halo_model, r, m, z):
        """
        Compute the electron-pressure profile.

        Parameters
        ----------
        halo_model : HaloModel
            Halo model providing the cosmology, mass-definition conversion, and halo
            radius.
        r : float or jnp.ndarray
            Comoving radius or radii in :math:`\\mathrm{Mpc}`.
        m : float or jnp.ndarray
            Halo mass or masses in physical :math:`M_\\odot`.
        z : float or jnp.ndarray
            Redshift(s).

        Returns
        -------
        jnp.ndarray
            Electron pressure profile with shape :math:`(N_r, N_m, N_z)`,
            where singleton dimensions get squeezed before return.
        """
        alpha, gamma = 1.0, -0.3
        x_out = self.x_out
        r, m, z = jnp.atleast_1d(r), jnp.atleast_1d(m), jnp.atleast_1d(z)

        # Convert input mass to M200c for normalization
        mass_def_old = halo_model.mass_def
        mass_def_200c = MassDefinition(200, "critical")
        translate_to_200c = mass_translator(
            mass_def_old, mass_def_200c, halo_model.concentration
        )
        m200c = jnp.reshape(
            translate_to_200c(halo_model.cosmology, m, z), (len(m), len(z))
        )

        r_200c = jnp.reshape(
            mass_def_200c.r_delta(halo_model.cosmology, m200c, z), m200c.shape
        )  # (Nm, Nz)

        # Convert the comoving radius to the calibrated physical 200c coordinate.
        x_200c = r[:, None, None] / (
            (1.0 + z[None, None, :]) * r_200c[None, :, :]
        )  # (Nr, Nm, Nz)
        m200c_b = m200c[None, :, :]
        z_b = z[None, None, :]
        mass_ratio = m200c_b / 1e14

        # Compute shape parameters using M200c
        P0 = self.A_P0 * mass_ratio**self.alpha_m_P0 * (1 + z_b) ** self.alpha_z_P0
        xc = self.A_xc * mass_ratio**self.alpha_m_xc * (1 + z_b) ** self.alpha_z_xc
        beta = (
            self.A_beta * mass_ratio**self.alpha_m_beta * (1 + z_b) ** self.alpha_z_beta
        )

        # Normalized GNFW shape
        scaled_x = x_200c / xc
        p_x = (scaled_x) ** gamma * (1 + scaled_x**alpha) ** (-beta)

        # Electron-pressure P200c: the constant is G*100*3/(8*pi) in eV cm^-3 (Msun, Mpc, km/s/Mpc) times P_e/P_th = 0.5176
        H = jnp.atleast_1d(halo_model.cosmology.hubble_parameter(z))
        f_b = halo_model.cosmology.omega_b / (halo_model.cosmology.H0 / 100.0) ** 2 / halo_model.cosmology.omega_x(0.0, "matter")
        P_200c = (
            (m200c_b / r_200c[None, :, :]) * f_b * 2.61051e-18 * (H[None, None, :]) ** 2
        )

        Pe = P_200c * P0 * p_x
        # NaN-safe: a bare `x_200c <= x_out` would silently zero out NaN instead of propagating it.
        Pe = jnp.where(jnp.isnan(x_200c) | (x_200c <= x_out), Pe, 0.0)

        return jnp.squeeze(Pe)


    @jax.jit
    def fourier(self, halo_model, k, m, z):
        """
        Compute the Fourier-space electron-pressure profile, by a Hankel transform of :meth:`real`.

        Parameters
        ----------
        halo_model : HaloModel
            Halo model providing the cosmology, mass-definition conversion, and halo
            radius.
        k : float or jnp.ndarray
            Comoving wavenumber(s) in :math:`\\mathrm{Mpc}^{-1}`.
        m : float or jnp.ndarray
            Halo mass or masses in physical :math:`M_\\odot`.
        z : float or jnp.ndarray
            Redshift(s).

        Returns
        -------
        jnp.ndarray
            Fourier-space profile with shape :math:`(N_k, N_m, N_z)`, where
            singleton dimensions get squeezed before return.
        """
        k, m, z = jnp.atleast_1d(k), jnp.atleast_1d(m), jnp.atleast_1d(z)
        mass_def_200c = MassDefinition(200, "critical")
        m200c = jnp.reshape(mass_translator(halo_model.mass_def, mass_def_200c, halo_model.concentration)(halo_model.cosmology, m, z), (len(m), len(z)))
        r_com = jnp.reshape(mass_def_200c.r_delta(halo_model.cosmology, m200c, z), (len(m), len(z))) * (1.0 + z)[None, :]

        # Sampled a hair inside each node so a node sitting exactly on x_out is not lost to round-off in real().
        # Grid in x / x_end ending at 1 (x_end = x_out, or x_range[1] without a cut), so any cut lies exactly on the last node
        x_end = jnp.minimum(self.x_out, self.x_range[1])
        y = np.logspace(np.log10(self.x_range[0] / self.x_range[1]), 0.0, self.n_x)
        f = jnp.reshape(self.real(halo_model, (x_end * y)[:, None, None] * (1.0 - 1e-12) * r_com[None], m, z), (len(y), len(m), len(z)))
        return jnp.squeeze((x_end * r_com) ** 3 * hankel_transform(y, f, k[:, None, None] * r_com[None] * x_end, 1.0))


jax.tree_util.register_pytree_node(
    B12PressureProfile,
    lambda obj: obj._tree_flatten(),
    lambda aux_data, children: B12PressureProfile._tree_unflatten(aux_data, children),
)
