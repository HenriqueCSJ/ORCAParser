from setuptools import find_packages, setup


HDF5_DEPS = [
    "numpy>=1.23",
    "h5py>=3.8",
]

TEST_DEPS = [
    "pytest>=7",
    *HDF5_DEPS,
]

FIELD_DEPS = [
    "numpy>=1.23",
    "numba>=0.60",
    "threadpoolctl>=3.5",
]

WORKBENCH_DEPS = [
    "msgpack>=1.0",
    "fastapi>=0.100",
    "pydantic>=2,<3",
    "rdkit>=2023.9",
    "uvicorn>=0.20",
    *FIELD_DEPS,
    "scipy>=1.10",
    "scikit-image>=0.22",
]

WORKBENCH_XYZRENDER_DEPS = [
    *WORKBENCH_DEPS,
    "xyzrender>=0.3.1",
]

DEV_DEPS = [
    *TEST_DEPS,
    *WORKBENCH_DEPS,
    "httpx>=0.24",
]

setup(
    name="orca_parser",
    version="1.0.0",
    description="Modular parser for ORCA quantum chemistry output files",
    author="Henrique Castro",
    packages=find_packages(),
    # Build the frontend before building a distributable wheel. Keep source
    # files and local/private outputs out of the installed web application.
    package_data={
        "orca_workbench": ["web/dist/index.html", "web/dist/*.svg", "web/dist/assets/*"],
    },
    python_requires=">=3.10",
    extras_require={
        "hdf5": HDF5_DEPS,
        "fields": FIELD_DEPS,
        "workbench": WORKBENCH_DEPS,
        "workbench-xyzrender": WORKBENCH_XYZRENDER_DEPS,
        "rmsd": ["numpy>=1.23"],
        "test": DEV_DEPS,
        "dev": DEV_DEPS,
    },
    entry_points={
        "console_scripts": [
            "orca_parser=orca_parser.__main__:main",
            "orca_workbench=orca_workbench.__main__:main",
            "orca_workbench_tk=orca_workbench.app:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Chemistry",
    ],
)
