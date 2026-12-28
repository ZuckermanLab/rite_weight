# setup.py
from setuptools import setup, find_packages

setup(
    name='rite_weight',
    version='0.2.1',  # kept in sync with rite_weight.__version__
    packages=find_packages(),  # auto-discovers submodules like riteweight_pkg
    install_requires=[
        'numpy',
        'scipy',
        'h5py',
        'scikit-learn',
    ],
)

   


