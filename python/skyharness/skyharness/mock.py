"""Re-export of [`MockProvisioner`] for the test suite.

The mock lives in `provisioner.py` so the production and test paths
stay close enough to keep the `Provisioner` protocol contract honest;
this module exists so tests can `from skyharness.mock import
MockProvisioner` without learning about the production wrapper.
"""

from skyharness.provisioner import MockProvisioner

__all__ = ["MockProvisioner"]
