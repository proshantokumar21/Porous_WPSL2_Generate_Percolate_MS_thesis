from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext_modules = [
    Extension(
        name="unionfind_wrapper",
        sources=["unionfind_wrapper.pyx", "unionfind.cpp"],
        language="c++",
        include_dirs=[np.get_include()],  # ✅ Add this
    )
]

setup(
    name="unionfind_wrapper",
    ext_modules=cythonize(ext_modules, compiler_directives={"language_level": "3"}),
)
