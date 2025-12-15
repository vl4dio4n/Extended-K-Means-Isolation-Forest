import numpy as np

from sklearn.datasets import make_blobs


class SyntheticDataGenerator:
    """
    Static class to generate synthetic 2D data matching different patterns.
    """

    @staticmethod
    def blobs(n_samples=500, centers=None, cluster_std=1.0, random_state=42):
        """
        Generates Gaussian blobs.

        Parameters
        ----------
        n_samples : int
            Total number of samples to generate.
        centers : int or array-like, optional (default=None)
            If None, defaults to 1 center at [0,0].
            If int, generates that many centers.
            If array-like, uses the provided coordinates as centers.
        cluster_std : float or sequence of floats, optional (default=1.0)
            The standard deviation of the clusters.
        random_state : int
            Random seed.
        """
        rng = np.random.RandomState(random_state)
        if centers is None:
            centers = [[0, 0]]
        X, _ = make_blobs(
            n_samples=n_samples,
            centers=centers,
            cluster_std=cluster_std,
            random_state=rng,
        )
        return X

    @staticmethod
    def sinusoidal(
        n_samples=500,
        x_min=0,
        x_max=25,
        amplitude=2.5,
        frequency=0.8,
        y_noise=0.5,
        random_state=42,
    ):
        """
        Generates a sinusoidal pattern with noise.

        Parameters
        ----------
        n_samples : int
            Total number of samples to generate.
        x_min : float
            Minimum x value.
        x_max : float
            Maximum x value.
        amplitude : float
            Amplitude of the sine wave.
        frequency : float
            Frequency of the sine wave.
        y_noise : float
            Standard deviation of Gaussian noise added to y.
        random_state : int
            Random seed.
        """
        rng = np.random.RandomState(random_state)
        x = rng.uniform(x_min, x_max, n_samples)
        y = amplitude * np.sin(frequency * x)
        y += rng.normal(0, y_noise, n_samples)
        return np.column_stack((x, y))

    @staticmethod
    def vertical_spiral(
        n_samples=500,
        min_y=0.0,
        max_y=15.0,
        base_amplitude=4.0,
        tapering_factor=16.0,
        frequency=1.2,
        x_noise=0.3,
        y_noise=0.3,
        random_state=42,
    ):
        """
        Generates a vertical spiral.
        Simulates the side view of a conical helix.

        Parameters
        ----------
        n_samples : int
            Total number of samples to generate.
        min_y : float
            Minimum vertical value (start of spiral).
        max_y : float
            Maximum vertical value (end of spiral).
        base_amplitude : float
            The amplitude at the base (y=0).
        tapering_factor : float
            Factor controlling how quickly the spiral tapers.
            Amplitude approaches 0 as y approaches tapering_factor.
        frequency : float
            Oscillation frequency of the spiral.
        x_noise : float
            Standard deviation of Gaussian noise added to x.
        y_noise : float
            Standard deviation of Gaussian noise added to y.
        random_state : int
            Random seed.
        """
        rng = np.random.RandomState(random_state)
        t = rng.uniform(min_y, max_y, n_samples)
        y = t
        amplitude = base_amplitude * (1 - (t / tapering_factor))
        x = amplitude * np.cos(frequency * t)
        x += rng.normal(0, x_noise, n_samples)
        y += rng.normal(0, y_noise, n_samples)
        return np.column_stack((x, y))

    @staticmethod
    def looped_spring(
        n_samples=500,
        min_t=0.0,
        max_t=20.0,
        radius=4.0,
        climb_speed=2.5,
        x_noise=0.2,
        y_noise=0.2,
        random_state=42,
    ):
        """
        Generates a looped spring (prolate cycloid).
        Simulates a spring projection where coils intersect.

        Parameters
        ----------
        n_samples : int
            Total number of samples to generate.
        min_t : float
            Start time parameter.
        max_t : float
            End time parameter.
        radius : float
            Radius of the coil.
        climb_speed : float
            Vertical climbing speed. If climb_speed < radius, loops will occur.
        x_noise : float
            Standard deviation of Gaussian noise added to x.
        y_noise : float
            Standard deviation of Gaussian noise added to y.
        random_state : int
            Random seed.
        """
        rng = np.random.RandomState(random_state)
        t = rng.uniform(min_t, max_t, n_samples)
        x = radius * np.cos(t)
        y = (climb_speed * t) + (radius * np.sin(t))
        x += rng.normal(0, x_noise, n_samples)
        y += rng.normal(0, y_noise, n_samples)
        return np.column_stack((x, y))
