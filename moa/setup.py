#!/usr/bin/env python

from setuptools import setup
import setuptools
from pathlib import Path

readme_path = Path(__file__).with_name("README.md")
long_description = (
    readme_path.read_text(encoding="utf-8")
    if readme_path.is_file() else "Mixture of Attention baseline implementation."
)

setup(
    name="MoA",
    version="0.1.1",
    packages=setuptools.find_packages(),
    license="Apache-2.0",
    long_description=long_description,
    # install_requires=["networkx"],
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
)
