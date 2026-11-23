import os, sys, subprocess
from importlib.resources import files
from importlib.util import find_spec

def main():
    # Check core runtime dependency for the packaged app
    if find_spec("streamlit") is None:
        print(
            "Streamlit is not installed.\n\n"
            "Install NLPsych and try again:\n"
            "  pip install nlpsych\n",
            file=sys.stderr,
        )
        sys.exit(1)

    # Respect user config if set; otherwise point to packaged config
    if "STREAMLIT_CONFIG_DIR" not in os.environ:
        cfg_dir = files("nlpsych_app") / ".streamlit"
        os.environ["STREAMLIT_CONFIG_DIR"] = str(cfg_dir)
    for env_key, env_value in {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }.items():
        os.environ.setdefault(env_key, env_value)

    app_path = files("nlpsych_app") / "entrypoint.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path), *sys.argv[1:]], check=True)
