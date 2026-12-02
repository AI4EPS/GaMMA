from setuptools import setup

setup(
    name="GMMA",
    version="1.17.1.dev1",
    long_description="*GaMMA*: *Ga*ussian *M*ixture *M*odel *A*ssociation",
    long_description_content_type="text/markdown",
    packages=["gamma"],
    install_requires=["scikit-learn==1.7", "scipy", "numpy", "pandas", "pyproj", "tqdm", "numba"],
)
