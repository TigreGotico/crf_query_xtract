"""The package version for pyproject.toml, from the block that releases write."""
import os
import runpy

_v = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "crf_query_xtract", "version.py"))
VERSION = "{VERSION_MAJOR}.{VERSION_MINOR}.{VERSION_BUILD}".format(**_v)
if _v["VERSION_ALPHA"]:
    VERSION += "a{VERSION_ALPHA}".format(**_v)
