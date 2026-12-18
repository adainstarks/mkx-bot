#!/bin/bash
# One-time setup of the bot's Python env on Hamilton. Run it on the login node
# (it has internet; node c2 does not):
#   setsid nohup bash /projects/was4g/mkx/code/hamilton/setup_env.sh > /projects/was4g/mkx/logs/env_setup.log 2>&1 < /dev/null &
# Compute nodes have no /usr/bin/python3.11 (a venv made from the login node's
# python fails there with "No such file or directory", 12-03), so the env is
# built on a self-contained CPython (python-build-standalone) kept in
# /projects/was4g/mkx/tools/python. venv + pip only: conda and huggingface
# locks hang on /projects (NFS without locks).
main() {
    set -e
    M=/projects/was4g/mkx
    cd $M/tools
    if [ ! -x python/bin/python3.11 ]; then
        url=$(curl -sSL https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest \
              | grep -o 'https://[^"]*cpython-3.11.[0-9]*%2B[0-9]*-x86_64-unknown-linux-gnu-install_only\.tar\.gz' | head -1)
        echo "python: $url"
        curl -sSL -o python.tar.gz "$url"
        tar xzf python.tar.gz && rm python.tar.gz
    fi
    python/bin/python3.11 --version
    cd $M
    rm -rf env
    export PIP_CACHE_DIR=$M/tools/pip-cache
    tools/python/bin/python3.11 -m venv env
    env/bin/pip install -q --upgrade pip
    env/bin/pip install -q torch numpy
    env/bin/python -c "import torch, numpy; print(torch.__version__, numpy.__version__, 'cuda', torch.version.cuda)" > env.done
    cat env.done
}
main "$@"; exit
