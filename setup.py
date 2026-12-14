from setuptools import setup
from setuptools import Extension
from Cython.Build import cythonize

extensions = [
    Extension("nmm_engine3_c", ["nmm_engine3_c.pyx"]),
    Extension("nmm_engine4_c", ["nmm_engine4_c.pyx"]),
]

setup(
    name="nmm_engine4_c",
    ext_modules=cythonize(extensions, annotate=False),
)
