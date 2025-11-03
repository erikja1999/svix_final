from setuptools import setup

setup(
    name="svix_replication",
    version="0.1",
    package_dir={"": "src"},
    packages=["svix_replication"],
    python_requires=">=3.8",
    install_requires=[
        "pandas>=1.5",
        "numpy>=1.24",
        "scipy>=1.10",
        "holidays>=0.14.2",
        "pandas-market-calendars>=1.8.1",
        "matplotlib>=3.5",
        "seaborn>=0.12",
        "plotly>=5.0",
        "wrds>=3.4.0",
        "psutil>=5.9.6",
        "numba>=0.56.0",
        "pyreadr>=0.4.0",
        "scikit-learn>=1.4.0",
    ],
)
