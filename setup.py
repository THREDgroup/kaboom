from setuptools import setup, find_packages

setup(
    name='kaboom',
    version='0.0.1',
    author='Sam Lapp',
    author_email='sam.m.lapp@gmail.com',
    packages=find_packages(),#exclude=('heuristic_bursts', 'tests', 'wec'))
    include_package_data = True,
    python_requires=">=3.10",
    install_requires=[
        "pandas>=2.2.3",
        "matplotlib>=3.10.8",
        "numpy>=1.26.4",
        "setuptools>=84.2.1",
        "scipy>=1.15.3",
    ],
)
