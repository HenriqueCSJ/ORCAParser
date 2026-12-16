from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    """Package executable modules without synchronization/conflict copies."""

    def find_package_modules(self, package, package_dir):
        return [entry for entry in super().find_package_modules(package, package_dir)
                if entry[1].isidentifier()]

    def build_package_data(self):
        """Preserve the relative links of the offline manuals in built wheels."""
        super().build_package_data()
        manuals = Path(self.build_lib) / "orca_parser" / "_manuals"
        modules = Path("orca_workbench/web/src/workbenchModules")
        for source in (
            Path("README.md"), Path("LICENSE"), *sorted(Path("docs").glob("*.md")),
            Path("orca_workbench/PROPERTY_VISUALIZATION_STANDARD.md"),
            modules / "README.md", modules / "plugins" / "README.md",
        ):
            target = manuals / source
            self.mkpath(str(target.parent))
            self.copy_file(str(source), str(target))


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
    "psutil>=5.9",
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
    description="Read ORCA text outputs, binary wavefunctions, density matrices and companion files",
    long_description=Path("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="Henrique Castro",
    packages=find_packages(exclude=("tests", "tests.*", "build", "build.*")),
    cmdclass={"build_py": BuildPy},
    # Build the frontend before building a distributable wheel. Keep source
    # files and local/private outputs out of the installed web application.
    package_data={
        "orca_parser.binary": ["orca_native.c"],
        "orca_workbench": ["web/dist/index.html", "web/dist/*.svg", "web/dist/assets/*"],
    },
    python_requires=">=3.10",
    extras_require={
        "binary": ["numpy>=1.23"],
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
