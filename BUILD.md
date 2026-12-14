Build instructions for the Cython extension

1. Ensure you have a working Python virtualenv and build toolchain (MSVC on Windows).
2. Activate your virtualenv.
3. Install requirements:

```powershell
pip install cython setuptools wheel
```

4. Build the extension in-place:

```powershell
python setup.py build_ext --inplace
```

5. After successful build, `nmm_engine3.py` will try to import `generate_drop_moves_c` and
`generate_midgame_moves_c` from the compiled `nmm_engine3_c` module automatically.
6. After successful build, `nmm_engine4.py` will import the same helpers from the compiled
  `nmm_engine4_c` module and will raise immediately if that module is missing.

Notes:
- If build fails due to missing MSVC, install Visual Studio Build Tools.
- The Cython module currently implements only move generation; further functions can be
  ported similarly for more speedups.
