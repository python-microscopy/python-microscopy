# Single-click / non expert installers
This folder contains the code to create installers for windows and mac.


## Commonalities
- A script (or potentiall similar bash/powershell/bat scritps) to construct a folder with PYME; the managed Python runtime is kept in uv's per-user data directory so the PYME folder can be moved on the same machine.
- the Linux/macOS installer (`install-python-microscopy.sh`) and the Windows installer (`install-python-microscopy.bat`) are generated from their `.in` templates by `build-install-python-microscopy.sh`; the build compiles a single universal, hash-locked requirements set that is embedded in both, so every platform installs the same package versions. The generated `.bat` is not tracked in git.
- the generated installers should use uv to create a relocatable environment and sync the embedded requirements, rather than resolving the latest package set on each install
- the script should accept a parameter for the output folder, defaulting to creating a `PYME` directory in the users home directory.
- download (curl) uv if not already installed.
- The script should idealy create executable top level aliases to PYMEAcquire, PYMEImage, PYMEVis and PYMEClusterOfOne (as defined in the pyproject.toml scripts section). The script should also create a alias activating venv for console use.
- Python version is defined by an easily editable TARGET_PYTHON, with an initial target of 3.13 - potentially in installer_defines.yaml or a an alternative readily (minimal external deps) cross-platform format. We ahould also put the list of entry points to expose in here (which are expected to be a subset of the entrypoints defined in pyproject.toml).
- this script acts as the default installer while we build the more native windows and mac options, and remains the installation script for linux.


## Windows
- Use InnoSetup to create an executable installer (`windows/pyme_setup.iss`). It ships the generated, hash-locked `install-python-microscopy.bat` and runs it on the target machine (`--dest {app} --yes`, output logged to `{app}\install.log`), so it needs internet access at install time.
  - A pre-built venv can't be shipped: `pyvenv.cfg` records the absolute path of the uv-managed interpreter, which would point at the build machine.
- Start menu group PYME, with shortcuts to the top level entry points as described above, and a `PYME Console` shortcut to create a shell with the venv active.
- File associations to be revisited after basics working.
- Per-user install only: the uv-managed Python lives in the installing user's profile, so an all-users install would not work for other accounts.
- Re-running the installer replaces the venv and launchers in place. Uninstall removes them, but leaves uv's managed Python (shared, per-user) in place.
- Built by `.github/workflows/make_installers.yaml`: an ubuntu job builds both install scripts from one lock, then a windows-latest job runs ISCC on the `.bat`.

## Mac
- Ultimate goal is an app package, derived from bundle, with appropriate entry points.
- Parked for now pending to a bit more research, but avoid things in script structure which will bite us on that later.
