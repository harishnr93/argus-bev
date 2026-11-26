# Source this file (do not execute it):   source scripts/activate_env.sh
# Activates the in-repo virtual env and clears PYTHONPATH, which ROS 2 (sourced from ~/.bashrc)
# fills with its own site-packages; those would otherwise shadow venv packages and inject
# launch_testing pytest plugins. Open a new shell to get ROS back.
_ARGUS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset PYTHONPATH
# shellcheck disable=SC1091
source "${_ARGUS_ROOT}/.venv/bin/activate"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
echo "argus-bev env active: $(python --version) @ ${VIRTUAL_ENV}"
