"""Version of Single Dummy Solver: the only place it is set. build_exe.bat and the GitHub workflow pass it to the
installer (installer/get_version.py reads it), and the installed app compares it with the newest release on GitHub
(rdd/update.py). Raise it before every release, then push the matching tag: version 1.2.0 -> tag v1.2.0."""
__version__ = '1.4.0'
REPO = 'robertsben333-cmyk/single-dummy-solver'          # GitHub owner/name: where the releases are published
