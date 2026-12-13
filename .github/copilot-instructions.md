# Copilot Instructions for trends.earth-algorithms

## Repository Overview

**trends.earth-algorithms** is a Python package providing algorithms for analyzing remotely-sensed datasets to monitor land degradation. It serves as the core algorithmic library for the Trends.Earth ecosystem - an open-source tool used for restoration monitoring, urbanization tracking, and UN reporting on land degradation.

**Repository Stats:**
- Size: ~1.7MB, 35 Python files
- Python 3.12-3.14 support
- Modern packaging (pyproject.toml)
- MIT licensed

## Build & Development Setup

### Python Environment

For host-side development and tests in this checkout, use the shared venv at `../trends.earth/venv`. Run its interpreter by absolute path; don't use this repository's `.venv`, create another environment, or install Python packages system-wide. If a Python dependency or tool is missing, install it into the shared venv with `V -m pip install <package>`. The CI workflow's apt and pip commands describe its isolated runner and are not local setup instructions.

### Build Commands

From the repository root, run the relevant commands:

```bash
V=/home/azvoleff/Code/LandDegradation/trends.earth/venv/bin/python
SCHEMAS=/home/azvoleff/Code/LandDegradation/trends.earth-schemas

# Test this checkout against its local te_schemas dependency.
PYTHONPATH="$PWD:$SCHEMAS" "$V" -m pytest -q

# Run a focused test while iterating.
PYTHONPATH="$PWD:$SCHEMAS" "$V" -m pytest -q tests/test_ldn_optimization.py

# Lint (install ruff into the venv if it is missing).
"$V" -m ruff check --output-format=github .

# Build documentation when relevant (install Sphinx packages into the venv if missing).
cd docs
"$V" -m sphinx -b html source build
```

The full suite also needs `earthengine-api`, numpy, GDAL, and the other project dependencies. Install missing Python packages into the shared venv; do not install system packages or use system-wide pip. Use `PYTHONPATH` to select the local `te_schemas` checkout rather than replacing the venv's installed packages.

### Pre-commit Validation
```bash
# Install pre-commit hooks
V=/home/azvoleff/Code/LandDegradation/trends.earth/venv/bin/python
"$V" -m pip install pre-commit
"$(dirname "$V")/pre-commit" install

# Manual validation
"$(dirname "$V")/pre-commit" run --all-files
```

## Project Architecture

### Directory Structure
```
te_algorithms/
├── api/           # API utilities and interfaces
├── common/        # Common algorithms (soil organic carbon)
├── gdal/          # GDAL-based raster processing
│   └── land_deg/  # Land degradation algorithms
├── gee/           # Google Earth Engine algorithms
└── data/          # Static data files
```

### Key Configuration Files
- `pyproject.toml` - Modern Python packaging configuration
- `.pre-commit-config.yaml` - Code quality hooks (Ruff linting)
- `tasks.py` - Invoke task definitions (version management)
- `version.txt` - Current version number
- `.github/workflows/` - CI/CD pipelines

### Dependencies
- **Core:** marshmallow (serialization), backoff (retry logic), openpyxl (Excel)
- **Optional:** GDAL (raster processing), earthengine-api (GEE), boto3 (AWS), numba (performance)
- **External:** te_schemas (git dependency for data schemas)

## Continuous Integration

### GitHub Actions Workflows
1. **ruff.yaml** - Code linting on every push/PR
2. **test.yaml** - Test suite across Python 3.12-3.14 on Ubuntu

### Known CI Issues & Workarounds
- Tests require GDAL system packages (automatically installed in CI)
- Some tests depend on te_schemas git dependency
- Ruff currently reports ~10 linting issues (unused variables, bare except clauses)

## Common Development Tasks

### Making Code Changes
1. Use the shared `../trends.earth/venv`; install any missing Python dependencies there, never system-wide.
2. Run linting with `V -m ruff check .` and tests with `PYTHONPATH="$PWD:$SCHEMAS" "$V" -m pytest -q`.
3. Check imports with `PYTHONPATH="$PWD:$SCHEMAS" "$V" -c "import te_algorithms; print(te_algorithms.__version__)"`.

### Version Management
```bash
# Set new version
invoke set-version --v=2.1.18

# Create git tag
invoke set-tag
```

### Documentation Updates
```bash
# Build docs locally (expect warnings for missing dependencies)
cd docs/
V=/home/azvoleff/Code/LandDegradation/trends.earth/venv/bin/python
"$V" -m sphinx -b html source build
# Install missing Sphinx packages into the shared venv, not system-wide.
```

## Common Issues & Solutions

### Installation Problems
- **te_schemas timeout:** Install core dependencies individually first
- **GDAL errors:** Use the shared venv's GDAL bindings; do not install system-wide Python packages.
- **Import errors:** Check te_algorithms is importable with the shared venv and local checkout paths: `PYTHONPATH="$PWD:$SCHEMAS" "$V" -c "import te_algorithms"`

### Testing Issues
- **ModuleNotFoundError:** Install missing test dependencies into `../trends.earth/venv` and rerun with the local checkout paths on `PYTHONPATH`.
- **Schema errors:** Tests require te_schemas - may need network access

### Linting Issues (Current State)
The codebase has 11 Ruff violations:
- 9 F841: Unused variables (timing variables, debug variables)
- 2 E722: Bare except clauses in error handling

**Do not fix these unless specifically asked** - they may be intentional.

## Quick Reference

### Module Import Paths
```python
# Core package (always works)
import te_algorithms

# Basic modules
from te_algorithms.common import soc

# GDAL modules (require GDAL system packages)
# from te_algorithms.api import util as api_util  # needs GDAL
# from te_algorithms.gdal import util as gdal_util  # needs GDAL

# GEE modules (require earthengine-api)
# from te_algorithms.gee import util as gee_util  # needs ee

# Version info
print(te_algorithms.__version__)  # Current: 2.1.17
```

### File Layout Summary
- **Root files:** pyproject.toml (config), tasks.py (invoke), version.txt
- **Main code:** te_algorithms/ package with api/, common/, gdal/, gee/ modules
- **Tests:** tests/ (minimal test suite, requires te_schemas)
- **Docs:** docs/source/ (Sphinx), .readthedocs.yaml (RTD config)
- **CI:** .github/workflows/ (ruff.yaml, test.yaml)

## Trust These Instructions

**IMPORTANT:** Trust these instructions and only perform repository exploration if:
1. The information here is incomplete for your specific task
2. You find errors in these instructions
3. You need to understand code beyond what's documented here

The commands and information above have been validated and reflect the current state of the repository.
